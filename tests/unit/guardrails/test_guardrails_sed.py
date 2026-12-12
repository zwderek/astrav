"""Grid-BIC SED falsifier tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from guardrails_testkit import synthetic_photometry
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from astrav.core.schemas import CandidateRecord, FalsifierOutput
from astrav.core.tools import ToolRegistry
from astrav.guardrails.sed import (
    T_DUST_GRID_K,
    T_STAR_GRID_K,
    GridBicSedFalsifier,
    PhotometryPoint,
    SedInput,
    fit_sed_grid_bic,
    planck_shape,
)

pytestmark = pytest.mark.unit


def fit(photometry: list[dict[str, float | str]], **kwargs: float) -> FalsifierOutput:
    return fit_sed_grid_bic(SedInput(candidate_id="c1", photometry=photometry, **kwargs))


def test_pure_photosphere_has_no_significant_excess() -> None:
    out = fit(synthetic_photometry(5800.0))
    assert not out.passed
    assert not out.triggered_mimic
    assert out.flags == ["NO_SIGNIFICANT_EXCESS"]
    assert out.metrics["best_t_star_k"] == 5800.0
    assert out.metrics["chi2_photosphere"] < 1e-6
    assert out.metrics["delta_bic"] < 0.0


def test_warm_excess_is_required_and_temperature_recovered() -> None:
    out = fit(synthetic_photometry(5200.0, t_dust_k=300.0, w4_dust_mjy=5.0))
    assert out.passed
    assert not out.triggered_mimic
    assert "EXCESS_REQUIRED" in out.flags
    assert out.metrics["delta_bic"] > 100.0
    assert out.metrics["best_t_dust_k"] == 300.0
    assert out.metrics["best_t_star_excess_model_k"] == 5200.0
    assert 0.0 < out.metrics["excess_luminosity_fraction"] < 0.1


def test_hot_dust_excess_is_flagged_as_mimic() -> None:
    out = fit(synthetic_photometry(6000.0, t_dust_k=1200.0, w4_dust_mjy=40.0))
    assert not out.passed
    assert out.triggered_mimic
    assert "EXCESS_TEMPERATURE_OUTSIDE_WASTE_HEAT_WINDOW" in out.flags
    assert out.metrics["best_t_dust_k"] > 700.0


def test_too_few_bands_cannot_claim_an_excess() -> None:
    points = synthetic_photometry(5000.0, t_dust_k=300.0, w4_dust_mjy=5.0)[-4:]
    out = fit(points)
    assert not out.passed
    assert out.flags == ["INSUFFICIENT_BANDS"]
    assert out.metrics["n_bands"] == 4.0


def test_all_metrics_are_finite_and_json_safe() -> None:
    out = fit(synthetic_photometry(4000.0, t_dust_k=200.0, w4_dust_mjy=2.0))
    assert all(math.isfinite(v) for v in out.metrics.values())
    json.loads(out.to_strict_json())


def test_input_validation_rejects_bad_photometry() -> None:
    with pytest.raises(ValidationError):
        PhotometryPoint(band="W4", wavelength_um=22.0, flux_mjy=1.0, flux_err_mjy=0.0)
    with pytest.raises(ValidationError):
        PhotometryPoint(band="W4", wavelength_um=22.0, flux_mjy=math.nan, flux_err_mjy=0.1)
    with pytest.raises(ValidationError):
        SedInput(candidate_id="c1", photometry=synthetic_photometry(5000.0)[:2])
    with pytest.raises(ValidationError):
        SedInput(
            candidate_id="c1",
            photometry=synthetic_photometry(5000.0),
            waste_heat_t_min_k=800.0,
            waste_heat_t_max_k=700.0,
        )


def test_planck_shape_is_overflow_free() -> None:
    values = planck_shape(np.array([0.3, 1.0, 22.0]), np.array([50.0]))
    assert np.all(np.isfinite(values))
    assert values[0] >= 0.0
    assert planck_shape(22.0, 300.0) > planck_shape(22.0, 100.0)


def test_falsifier_reads_photometry_file_and_metadata(tmp_path: Path) -> None:
    plugin = GridBicSedFalsifier()
    cand = CandidateRecord(candidate_id="c1", ra_deg=1.0, dec_deg=2.0)
    assert plugin.run(cand, tmp_path).flags == ["NO_PHOTOMETRY"]
    photometry = synthetic_photometry(5200.0, t_dust_k=300.0, w4_dust_mjy=5.0)
    (tmp_path / "photometry.json").write_text(json.dumps({"photometry": photometry}))
    from_file = plugin.run(cand, tmp_path)
    assert from_file.passed
    assert from_file.artifact_paths == ["photometry.json"]
    meta = CandidateRecord(
        candidate_id="c1", ra_deg=1.0, dec_deg=2.0, metadata={"photometry": photometry}
    )
    from_meta = plugin.run(meta, tmp_path / "missing")
    assert from_meta.metrics == from_file.metrics
    (tmp_path / "photometry.json").write_text(json.dumps([{"band": "x"}]))
    assert plugin.run(cand, tmp_path).flags == ["INVALID_PHOTOMETRY"]


def test_tool_spec_round_trips_through_tool_registry() -> None:
    spec = GridBicSedFalsifier().to_tool_spec()
    assert spec.network_required is False
    assert spec.read_only is True
    registry = ToolRegistry([spec])
    raw = {"candidate_id": "c1", "photometry": synthetic_photometry(5800.0)}
    out = registry.validate_and_call("sed_grid_bic", raw)
    assert isinstance(out, FalsifierOutput)
    assert out.falsifier_name == "sed_grid_bic"


@settings(max_examples=25, deadline=None)
@given(t_star=st.sampled_from([float(t) for t in T_STAR_GRID_K if 3000.0 <= t <= 10000.0]))
def test_on_grid_photospheres_never_survive(t_star: float) -> None:
    out = fit(synthetic_photometry(t_star))
    assert not out.passed
    assert out.metrics["best_t_star_k"] == t_star
    assert out.metrics["delta_bic"] < 10.0


@settings(max_examples=25, deadline=None)
@given(
    t_star=st.sampled_from([4000.0, 5000.0, 6000.0, 7000.0]),
    t_dust=st.sampled_from([float(t) for t in T_DUST_GRID_K if 150.0 <= t <= 600.0]),
)
def test_strong_warm_excess_is_always_detected(t_star: float, t_dust: float) -> None:
    out = fit(synthetic_photometry(t_star, t_dust_k=t_dust, w4_dust_mjy=20.0))
    assert out.passed
    assert abs(out.metrics["best_t_dust_k"] - t_dust) <= 50.0


@settings(max_examples=25, deadline=None)
@given(scale=st.floats(min_value=0.01, max_value=1000.0))
def test_fit_is_flux_scale_invariant(scale: float) -> None:
    base = synthetic_photometry(5200.0, t_dust_k=300.0, w4_dust_mjy=5.0)
    scaled = [
        {
            **p,
            "flux_mjy": float(p["flux_mjy"]) * scale,
            "flux_err_mjy": float(p["flux_err_mjy"]) * scale,
        }
        for p in base
    ]
    a, b = fit(base), fit(scaled)
    assert a.passed == b.passed
    assert a.metrics["best_t_dust_k"] == b.metrics["best_t_dust_k"]
    assert a.metrics["delta_bic"] == pytest.approx(b.metrics["delta_bic"], rel=1e-6, abs=1e-6)
