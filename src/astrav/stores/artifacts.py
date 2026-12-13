"""ArtifactStore implementations for local ext4 and optional S3/fsspec backends."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse


def _resolve_local_root(root: str | Path) -> Path:
    if isinstance(root, Path):
        return root.resolve()
    if root.startswith("file://"):
        raw = root.removeprefix("file://")
        return Path(unquote(raw)).resolve()
    return Path(root).resolve()


def _uri_to_local_path(uri: str) -> Path:
    if uri.startswith("file://"):
        parsed = urlparse(uri)
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            raw = f"{parsed.netloc}{parsed.path}"
        else:
            raw = uri.removeprefix("file://")
        return Path(unquote(raw))
    return Path(uri)


class LocalArtifactStore:
    """Immutable local filesystem ArtifactStore with strict RFC 8259 JSON serialization."""

    def __init__(self, root: str | Path = "./runs") -> None:
        self.root = _resolve_local_root(root)

    def _target_path(self, run_id: str, rel_path: str) -> Path:
        clean_rel = Path(rel_path.lstrip("/"))
        target = (self.root / run_id / clean_rel).resolve()
        run_root = (self.root / run_id).resolve()
        if not target.is_relative_to(run_root):
            msg = f"Artifact path escapes run directory: {rel_path!r}"
            raise ValueError(msg)
        return target

    def resolve_uri(self, run_id: str, rel_path: str) -> str:
        """Return a ``file://`` URI for a run-relative artifact path."""
        return self._target_path(run_id, rel_path).as_uri()

    def write_bytes(self, run_id: str, rel_path: str, data: bytes) -> str:
        target = self._target_path(run_id, rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(f"{target.suffix}.tmp")
        tmp.write_bytes(data)
        tmp.replace(target)
        return target.as_uri()

    def read_bytes(self, uri: str) -> bytes:
        return _uri_to_local_path(uri).read_bytes()

    def write_json(self, run_id: str, rel_path: str, payload: dict[str, Any]) -> str:
        serialized = json.dumps(payload, allow_nan=False, sort_keys=True, indent=2) + "\n"
        return self.write_bytes(run_id, rel_path, serialized.encode("utf-8"))

    def read_json(self, uri: str) -> dict[str, Any]:
        loaded = json.loads(self.read_bytes(uri).decode("utf-8"))
        if not isinstance(loaded, dict):
            msg = f"Expected JSON object at {uri!r}"
            raise TypeError(msg)
        return dict(loaded)

    def exists(self, uri: str) -> bool:
        return _uri_to_local_path(uri).exists()

    def write_manifest(self, run_id: str, candidate_id: str) -> tuple[str, str]:
        """Write canonical ``manifest.json`` (``allow_nan=False``) and return ``(uri, sha256)``."""
        cand_dir = self._target_path(run_id, candidate_id)
        files: dict[str, str] = {}
        if cand_dir.is_dir():
            for path in sorted(cand_dir.rglob("*")):
                if (
                    path.is_file()
                    and path.name != "manifest.json"
                    and not path.name.endswith(".tmp")
                ):
                    rel = path.relative_to(cand_dir).as_posix()
                    files[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = {
            "schema_major": 1,
            "schema_version": "1.0",
            "run_id": run_id,
            "candidate_id": candidate_id,
            "files": files,
        }
        canonical = json.dumps(manifest, allow_nan=False, sort_keys=True)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        uri = self.write_json(run_id, f"{candidate_id}/manifest.json", manifest)
        return uri, digest

    def compute_manifest_sha256(self, run_id: str, candidate_id: str) -> str:
        _, digest = self.write_manifest(run_id, candidate_id)
        return digest


class FsspecS3ArtifactStore:
    """Thin fsspec-backed ArtifactStore for ``s3://`` / RustFS / HPC scratch URIs."""

    def __init__(self, base_uri: str, storage_options: dict[str, Any] | None = None) -> None:
        self.base_uri = base_uri.rstrip("/")
        self.storage_options = dict(storage_options or {})

    def _open(self, uri: str, mode: str) -> Any:
        import fsspec  # Lazy import so [cloud] / [lake] stays optional.

        return fsspec.open(uri, mode=mode, **self.storage_options)

    def _uri(self, run_id: str, rel_path: str) -> str:
        clean = rel_path.lstrip("/")
        return f"{self.base_uri}/{run_id}/{clean}"

    def resolve_uri(self, run_id: str, rel_path: str) -> str:
        """Return the ``s3://`` or fsspec URI for a run-relative artifact path."""
        return self._uri(run_id, rel_path)

    def write_bytes(self, run_id: str, rel_path: str, data: bytes) -> str:
        uri = self._uri(run_id, rel_path)
        with self._open(uri, "wb") as handle:
            handle.write(data)
        return uri

    def read_bytes(self, uri: str) -> bytes:
        with self._open(uri, "rb") as handle:
            return bytes(handle.read())

    def write_json(self, run_id: str, rel_path: str, payload: dict[str, Any]) -> str:
        serialized = json.dumps(payload, allow_nan=False, sort_keys=True, indent=2) + "\n"
        return self.write_bytes(run_id, rel_path, serialized.encode("utf-8"))

    def read_json(self, uri: str) -> dict[str, Any]:
        loaded = json.loads(self.read_bytes(uri).decode("utf-8"))
        if not isinstance(loaded, dict):
            msg = f"Expected JSON object at {uri!r}"
            raise TypeError(msg)
        return dict(loaded)

    def exists(self, uri: str) -> bool:
        import fsspec

        fs, path = fsspec.core.url_to_fs(uri, **self.storage_options)
        return bool(fs.exists(path))

    def compute_manifest_sha256(self, run_id: str, candidate_id: str) -> str:
        import fsspec

        prefix = self._uri(run_id, candidate_id)
        fs, path = fsspec.core.url_to_fs(prefix, **self.storage_options)
        files: dict[str, str] = {}
        if fs.exists(path):
            for entry in sorted(fs.find(path)):
                if entry.endswith("manifest.json"):
                    continue
                with fs.open(entry, "rb") as handle:
                    files[entry.removeprefix(path).lstrip("/")] = hashlib.sha256(
                        handle.read()
                    ).hexdigest()
        manifest = {
            "schema_major": 1,
            "schema_version": "1.0",
            "run_id": run_id,
            "candidate_id": candidate_id,
            "files": files,
        }
        canonical = json.dumps(manifest, allow_nan=False, sort_keys=True)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        self.write_json(run_id, f"{candidate_id}/manifest.json", manifest)
        return digest
