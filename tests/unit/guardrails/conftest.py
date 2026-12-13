"""Shared fixtures for Plane B guardrail tests (offline, deterministic, no RNG)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from guardrails_testkit import REPO_ROOT, SMOKE_DIR, PacketFactory

from astrav.core.schemas import CandidateRecord, EvidencePacket, FalsifierOutput


@pytest.fixture(scope="session")
def smoke_dir() -> Path:
    assert SMOKE_DIR.is_dir(), f"missing fixture directory {SMOKE_DIR}"
    return SMOKE_DIR


@pytest.fixture(scope="session")
def plane_b_subprocess_report(
    smoke_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """Run one clean Plane B subprocess to verify both air-gap imports and CLI parity."""
    out_dir = tmp_path_factory.mktemp("plane_b_subproc")
    code = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "import astrav.guardrails.cli as cli, astrav.guardrails.registry\n"
        "roots = sorted({m.split('.', 1)[0] for m in sys.modules})\n"
        "pyplot = 'matplotlib.pyplot' in sys.modules\n"
        "astrav_mods = sorted(m for m in sys.modules if m.startswith('astrav.'))\n"
        "buf = io.StringIO()\n"
        "with redirect_stdout(buf):\n"
        "    rc = cli.main(['run-batch', sys.argv[1], sys.argv[2], '--no-contact-sheets'])\n"
        "summary = json.loads(buf.getvalue().strip()) if rc == 0 else {}\n"
        "print(json.dumps({'roots': roots, 'pyplot': pyplot, 'astrav': astrav_mods,"
        " 'returncode': rc, 'summary': summary}))\n"
    )
    env = {**os.environ, "PYTHONHASHSEED": "12345"}
    proc = subprocess.run(
        [sys.executable, "-c", code, str(smoke_dir / "batch.json"), str(out_dir)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
        timeout=300,
    )
    report: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    report["out_dir"] = out_dir
    return report


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def candidate() -> CandidateRecord:
    return CandidateRecord(candidate_id="cand_001", ra_deg=10.0, dec_deg=-5.0)


@pytest.fixture
def make_packet(candidate: CandidateRecord) -> PacketFactory:
    """Return a factory for ``EvidencePacket`` objects with known metric values."""

    def _make(metrics: dict[str, float] | None = None, **updates: object) -> EvidencePacket:
        values = metrics or {
            "cutout_aperture_metrics.wise_w4.aperture_snr": 12.3456,
            "sed_grid_bic.delta_bic": 41.27,
            "sed_grid_bic.best_t_dust_k": 300.0,
            "hotdog_blend_prior.p_chance_blend": 0.000780230432,
        }
        result = FalsifierOutput(
            falsifier_name="sed_grid_bic",
            candidate_id=candidate.candidate_id,
            passed=True,
            metrics={"excess_luminosity_fraction": 0.0058747565},
        )
        payload: dict[str, object] = {
            "candidate": candidate,
            "run_id": "run_test",
            "metrics": values,
            "provenance_numbers": values,
            "falsifier_results": [result],
        }
        payload.update(updates)
        return EvidencePacket.model_validate(payload)

    return _make
