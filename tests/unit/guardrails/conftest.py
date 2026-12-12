"""Shared fixtures for Plane B guardrail tests (offline, deterministic, no RNG)."""

from __future__ import annotations

from pathlib import Path

import pytest
from guardrails_testkit import REPO_ROOT, SMOKE_DIR, PacketFactory

from astrav.core.schemas import CandidateRecord, EvidencePacket, FalsifierOutput


@pytest.fixture(scope="session")
def smoke_dir() -> Path:
    assert SMOKE_DIR.is_dir(), f"missing fixture directory {SMOKE_DIR}"
    return SMOKE_DIR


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
