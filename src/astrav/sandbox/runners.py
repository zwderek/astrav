"""Plane B SandboxRunner implementations (LocalVenv, DockerAirgap, ApptainerHpc)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

from astrav.core.schemas import SandboxBatchRequest, SandboxBatchResult

SANDBOX_OFFLINE_ENV: dict[str, str] = {
    "ASTROPY_ALLOW_INTERNET": "False",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
}


def _write_batch_request(request: SandboxBatchRequest, work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / "batch.json"
    manifest_path.write_text(request.to_strict_json() + "\n", encoding="utf-8")
    return manifest_path


def _read_batch_result(output_dir: Path) -> SandboxBatchResult:
    result_path = output_dir / "result.json"
    if not result_path.is_file():
        msg = f"Plane B sandbox did not emit result.json at {result_path}"
        raise RuntimeError(msg)
    return SandboxBatchResult.model_validate_json(result_path.read_text(encoding="utf-8"))


class LocalVenvSandboxRunner:
    """In-venv subprocess runner invoking ``astrav.guardrails.cli run-batch`` offline."""

    def __init__(
        self,
        *,
        python_executable: str | None = None,
        timeout_s: float = 300.0,
    ) -> None:
        self.python_executable = python_executable or sys.executable
        self.timeout_s = timeout_s

    def build_command(self, manifest_path: Path, output_dir: Path) -> list[str]:
        """Build the subprocess command line for local offline execution."""
        return [
            self.python_executable,
            "-m",
            "astrav.guardrails.cli",
            "run-batch",
            str(manifest_path),
            str(output_dir),
        ]

    def run_batch(self, request: SandboxBatchRequest) -> SandboxBatchResult:
        """Execute a Plane B ``astrav-sandbox`` batch inside the local offline venv."""
        output_dir = Path(request.output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = _write_batch_request(request, output_dir / "_request")
        env = dict(os.environ)
        env.update(SANDBOX_OFFLINE_ENV)
        cmd = self.build_command(manifest_path, output_dir)
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            msg = (
                f"LocalVenvSandboxRunner failed (rc={proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
            raise RuntimeError(msg)
        return _read_batch_result(output_dir)

    def container_digest(self) -> str:
        """Return the local Python venv provenance identifier."""
        return f"local-venv:{sys.version_info.major}.{sys.version_info.minor}"


class DockerAirgapSandboxRunner:
    """Air-gapped Docker container SandboxRunner (``--network none --read-only --cap-drop ALL``)."""

    def __init__(
        self,
        *,
        image: str = "astrav-sandbox:local",
        uid: int | None = None,
        gid: int | None = None,
        memory_limit: str = "1280m",
        timeout_s: float = 600.0,
    ) -> None:
        self.image = image
        self.uid = uid if uid is not None else (os.getuid() if hasattr(os, "getuid") else 1000)
        self.gid = gid if gid is not None else (os.getgid() if hasattr(os, "getgid") else 1000)
        self.memory_limit = memory_limit
        self.timeout_s = timeout_s

    def build_command(self, input_dir: Path, output_dir: Path) -> list[str]:
        """Build hardened air-gapped ``docker run`` invocation."""
        return [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--pids-limit",
            "128",
            "--memory",
            self.memory_limit,
            "--tmpfs",
            "/tmp:size=512m,noexec,nosuid,nodev,mode=1777",
            "-u",
            f"{self.uid}:{self.gid}",
            "-e",
            "OMP_NUM_THREADS=1",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
            "-e",
            "PYTHONHASHSEED=0",
            "-v",
            f"{input_dir.resolve()}:/inputs:ro",
            "-v",
            f"{output_dir.resolve()}:/outputs:rw",
            self.image,
            "run-batch",
            "/inputs/batch.json",
            "/outputs",
        ]

    def run_batch(self, request: SandboxBatchRequest) -> SandboxBatchResult:
        """Execute a Plane B batch inside an air-gapped read-only Docker container."""
        input_dir = Path(request.input_dir).resolve()
        output_dir = Path(request.output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        container_req = request.model_copy(
            update={"input_dir": "/inputs", "output_dir": "/outputs"}
        )
        _write_batch_request(container_req, input_dir)
        cmd = self.build_command(input_dir, output_dir)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            msg = (
                f"DockerAirgapSandboxRunner failed (rc={proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
            raise RuntimeError(msg)
        return _read_batch_result(output_dir)

    def container_digest(self) -> str:
        """Return the resolved Docker image digest or tag identifier."""
        proc = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", self.image],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
        return f"docker:{self.image}"


APPTAINER_SANDBOX_ENV = ",".join(
    (
        "OMP_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "PYTHONHASHSEED=0",
        "ASTROPY_ALLOW_INTERNET=False",
        "ASTROPY_CONFIG_DIR=/opt/astrav/config/astropy",
        "ASTROPY_CACHE_DIR=/tmp/astropy_cache",
        "MPLCONFIGDIR=/tmp/mpl",
        "HOME=/tmp",
    )
)


class ApptainerHpcSandboxRunner:
    """Air-gapped HPC Apptainer ``.sif`` SandboxRunner matching Docker SHA-256 parity."""

    def __init__(
        self,
        sif_path: str | Path,
        *,
        scratch_tmp: str | Path | None = None,
        timeout_s: float = 900.0,
    ) -> None:
        self.sif_path = Path(sif_path)
        self.scratch_tmp = (
            Path(scratch_tmp)
            if scratch_tmp is not None
            else Path(os.getenv("SLURM_TMPDIR", "/tmp")) / "astrav_tmp"
        )
        self.timeout_s = timeout_s

    def build_command(self, input_dir: Path, output_dir: Path) -> list[str]:
        """Build unprivileged air-gapped ``apptainer exec`` command."""
        return [
            "apptainer",
            "exec",
            "--containall",
            "--no-home",
            "--cleanenv",
            "--env",
            APPTAINER_SANDBOX_ENV,
            "-B",
            f"{self.scratch_tmp}:/tmp:rw",
            "-B",
            f"{input_dir.resolve()}:/inputs:ro",
            "-B",
            f"{output_dir.resolve()}:/outputs:rw",
            str(self.sif_path),
            "/usr/local/bin/sandbox-entrypoint.sh",
            "astrav-sandbox",
            "run-batch",
            "/inputs/batch.json",
            "/outputs",
        ]

    def run_batch(self, request: SandboxBatchRequest) -> SandboxBatchResult:
        """Execute a Plane B batch inside an unprivileged air-gapped Apptainer ``.sif`` image."""
        input_dir = Path(request.input_dir).resolve()
        output_dir = Path(request.output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        self.scratch_tmp.mkdir(parents=True, exist_ok=True)
        container_req = request.model_copy(
            update={"input_dir": "/inputs", "output_dir": "/outputs"}
        )
        _write_batch_request(container_req, input_dir)
        cmd = self.build_command(input_dir, output_dir)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            msg = (
                f"ApptainerHpcSandboxRunner failed (rc={proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
            raise RuntimeError(msg)
        return _read_batch_result(output_dir)

    def container_digest(self) -> str:
        """Return the SHA-256 digest of the Apptainer ``.sif`` image file."""
        if self.sif_path.is_file():
            h = hashlib.sha256()
            with self.sif_path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    h.update(chunk)
            return f"sha256:{h.hexdigest()}"
        return f"apptainer:{self.sif_path}"
