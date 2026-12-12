"""Deterministic canonical JSON, float rounding, and SHA-256 helpers for Plane B.

Every byte written by ``astrav-sandbox`` goes through these helpers so that local
WSL2, Docker, and Apptainer runs produce byte-identical ``metrics.json`` files.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from astrav.guardrails import SHA256SUMS_NAME

METRIC_SIG_DIGITS = 10
"""Significant digits kept for every persisted float metric (absorbs last-ulp BLAS noise)."""


def round_sig(value: float, digits: int = METRIC_SIG_DIGITS) -> float:
    """Round ``value`` to ``digits`` significant digits; reject NaN and infinity."""
    number = float(value)
    if not math.isfinite(number):
        msg = f"Non-finite metric value is not allowed: {number!r}"
        raise ValueError(msg)
    if number == 0.0:
        return 0.0
    rounded = float(f"{number:.{digits}g}")
    return rounded if math.isfinite(rounded) else number


def canonical_metrics(metrics: Mapping[str, float]) -> dict[str, float]:
    """Return a key-sorted copy of ``metrics`` with every value passed through ``round_sig``."""
    return {key: round_sig(metrics[key]) for key in sorted(metrics)}


def canonical_json(payload: Any) -> str:
    """Serialize ``payload`` as canonical RFC 8259 JSON (sorted keys, ``allow_nan=False``)."""
    return (
        json.dumps(
            payload,
            allow_nan=False,
            sort_keys=True,
            indent=2,
            separators=(",", ": "),
            ensure_ascii=True,
        )
        + "\n"
    )


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the lowercase hex SHA-256 digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_canonical_json(path: Path, payload: Any) -> str:
    """Write ``payload`` as canonical JSON (UTF-8, LF) and return the SHA-256 of the bytes."""
    data = canonical_json(payload).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha256_bytes(data)


def write_sha256sums(root: Path, name: str = SHA256SUMS_NAME) -> Path:
    """Write a ``sha256sum -c`` compatible checksum file for every file below ``root``.

    The checksum file itself is excluded. Paths are POSIX-relative and sorted.
    """
    target = root / name
    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and p != target),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    lines = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}\n" for p in files]
    target.write_bytes("".join(lines).encode("utf-8"))
    return target


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse ``sha256sum`` text into a ``{relative_path: hex_digest}`` mapping."""
    entries: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        digest, _, rel_path = line.partition("  ")
        if len(digest) != 64 or not rel_path:
            msg = f"Malformed SHA256SUMS line: {line!r}"
            raise ValueError(msg)
        entries[rel_path] = digest
    return entries
