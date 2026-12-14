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
    compare_sed_models,
    fit_sed_grid_bic,
    hotdog_shape,
    planck_shape,
)

pytestmark = pytest.mark.unit


def fit(photometry: list[dict[str, float | str]], **kwargs: object) -> FalsifierOutput:
    return fit_sed_grid_bic(
        SedInput.model_validate({"candidate_id": "c1", "photometry": photometry, **kwargs})
    )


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


def test_compare_sed_models_distinguishes_photosphere_disk_hotdog_and_binary() -> None:
    # 1. Pure photosphere.
    phot_comp = compare_sed_models(
        SedInput(candidate_id="phot", photometry=synthetic_photometry(5800.0))
    )
    assert phot_comp.best_model == "Photosphere"

    # 2. Star + 300 K disk.
    disk_pts = synthetic_photometry(5200.0, t_dust_k=300.0, w4_dust_mjy=6.0)
    disk_comp = compare_sed_models(SedInput(candidate_id="disk", photometry=disk_pts))
    assert disk_comp.best_model == "Star+Disk"
    assert disk_comp.delta_bic_disk_vs_photosphere > 50.0
    assert disk_comp.delta_bic_disk_vs_hotdog > 0.0
    assert disk_comp.delta_bic_disk_vs_binary > 0.0
    assert abs(disk_comp.star_disk.params["t_disk_k"] - 300.0) < 15.0

    # 3. Star + obscured Hot DOG (broad power-law MIR continuum across W2/W3/W4).
    base_star = synthetic_photometry(5800.0, ks_mjy=25.0, rel_err=0.02)
    lams = np.array([float(p["wavelength_um"]) for p in base_star], dtype=np.float64)
    hd_excess = 30.0 * hotdog_shape(lams, alpha=1.8, lambda_c_um=2.6)
    hd_pts = [
        {
            **p,
            "flux_mjy": float(p["flux_mjy"]) + float(hd_excess[idx]),
            "flux_err_mjy": 0.015 * (float(p["flux_mjy"]) + float(hd_excess[idx])) + 0.005,
        }
        for idx, p in enumerate(base_star)
    ]
    hd_comp = compare_sed_models(SedInput(candidate_id="hotdog", photometry=hd_pts))
    assert hd_comp.best_model == "Star+HotDOG"
    assert hd_comp.delta_bic_disk_vs_hotdog < -10.0

    # 4. Star + cool M-dwarf binary (6500 K primary + 2400 K companion).
    bin_base = synthetic_photometry(6500.0, ks_mjy=30.0, rel_err=0.015)
    comp_flux = 15.0 * planck_shape(lams, 2400.0) / float(planck_shape(2.159, 2400.0))
    bin_pts = [
        {
            **p,
            "flux_mjy": float(p["flux_mjy"]) + float(comp_flux[idx]),
            "flux_err_mjy": 0.015 * (float(p["flux_mjy"]) + float(comp_flux[idx])) + 0.005,
        }
        for idx, p in enumerate(bin_base)
    ]
    bin_comp = compare_sed_models(SedInput(candidate_id="binary", photometry=bin_pts))
    assert bin_comp.best_model == "Star+Binary"
    assert bin_comp.delta_bic_disk_vs_binary < 0.0
    assert 1800.0 <= bin_comp.star_binary.params["t_companion_k"] <= 3000.0

    # Opt-in compare_mimic_models flags Hot DOG / Binary mimics via GridBicSedFalsifier.
    hd_out = fit_sed_grid_bic(
        SedInput(candidate_id="hotdog", photometry=hd_pts, compare_mimic_models=True)
    )
    assert "BEST_SED_MODEL_STAR_HOTDOG" in hd_out.flags
    assert "SED_MIMIC_HOTDOG" in hd_out.flags
    assert hd_out.triggered_mimic is True
    assert hd_out.passed is False
    assert "bic_star_hotdog" in hd_out.metrics
    assert "bic_star_disk" in hd_out.metrics
    assert "bic_star_binary" in hd_out.metrics

    bin_out = fit_sed_grid_bic(
        SedInput(candidate_id="binary", photometry=bin_pts, compare_mimic_models=True)
    )
    assert "BEST_SED_MODEL_STAR_BINARY" in bin_out.flags
    assert "SED_MIMIC_BINARY" in bin_out.flags
    assert bin_out.triggered_mimic is True
    assert bin_out.passed is False


def test_photometry_point_accepts_ab_and_vega_magnitudes(tmp_path: Path) -> None:
    pt_ab = PhotometryPoint.model_validate(
        {
            "band": "DECAM_R",
            "wavelength_um": 0.64,
            "mag": 12.0,
            "mag_err": 0.05,
            "mag_system": "AB",
        }
    )
    pt_vega = PhotometryPoint.model_validate(
        {
            "band": "WISE_W4",
            "wavelength_um": 22.194,
            "mag": 8.0,
            "mag_err": 0.05,
            "mag_system": "Vega",
        }
    )
    assert pt_ab.flux_mjy == pytest.approx(3.631e6 * 10.0 ** (-0.4 * 12.0), rel=1e-9)
    assert pt_vega.flux_mjy == pytest.approx(3.631e6 * 10.0 ** (-0.4 * (8.0 + 6.620)), rel=1e-9)

    cand = CandidateRecord(candidate_id="mag_star", ra_deg=10.0, dec_deg=20.0)
    pts = synthetic_photometry(5200.0, t_dust_k=300.0, w4_dust_mjy=5.0)
    (tmp_path / "photometry.json").write_text(
        json.dumps({"compare_mimic_models": True, "photometry": pts}),
        encoding="utf-8",
    )
    out = GridBicSedFalsifier().run(cand, tmp_path)
    assert out.passed is True
    assert "BEST_SED_MODEL_STAR_DISK" in out.flags
    assert "bic_star_disk" in out.metrics


def test_calibrated_sed_floor_hot_disk_2bb_and_soft_mimic_gating(tmp_path: Path) -> None:
    from astrav.guardrails.photometry import convert_magnitude_point, interpolate_pecaut_mamajek

    # 1. 5% systematic floor widens chi2 on a slightly perturbed photosphere.
    base_phot = synthetic_photometry(5800.0, rel_err=0.005)
    perturbed = [
        {**p, "flux_mjy": float(p["flux_mjy"]) * (1.03 if idx % 2 == 0 else 0.97)}
        for idx, p in enumerate(base_phot)
    ]
    uncal = fit_sed_grid_bic(SedInput(candidate_id="p_uncal", photometry=perturbed))
    cal = fit_sed_grid_bic(
        SedInput(candidate_id="p_cal", photometry=perturbed, calibration_mode=True)
    )
    assert cal.metrics["chi2_photosphere"] < uncal.metrics["chi2_photosphere"]
    # Pure photosphere without EXCESS_REQUIRED must never emit SOFT_SED_MIMIC_* flags.
    assert "EXCESS_REQUIRED" not in cal.flags
    assert "SOFT_SED_MIMIC_BINARY" not in cal.flags
    assert "SOFT_SED_MIMIC_HOTDOG" not in cal.flags

    # 2. Calibrated Star+Disk raises upper temperature bound to 1800 K (1400 K warm EDD passes).
    hot_disk_pts = synthetic_photometry(5800.0, t_dust_k=1400.0, w4_dust_mjy=6.0, rel_err=0.02)
    hot_cal = fit_sed_grid_bic(
        SedInput(candidate_id="hot_edd", photometry=hot_disk_pts, calibration_mode=True)
    )
    assert hot_cal.passed is True
    assert hot_cal.triggered_mimic is False
    assert "EXCESS_REQUIRED" in hot_cal.flags
    assert hot_cal.metrics["best_t_disk_opt_k"] > 1100.0
    assert hot_cal.metrics["best_t_disk_opt_k"] <= 1800.0

    # 3. Two-temperature disk (Star+2BB, k=6) beats single Star+Disk and avoids HotDOG veto.
    star_only = synthetic_photometry(5800.0, ks_mjy=30.0, rel_err=0.02)
    lams = np.array([float(p["wavelength_um"]) for p in star_only], dtype=np.float64)
    cool_f = 8.0 * planck_shape(lams, 220.0) / float(planck_shape(22.194, 220.0))
    warm_f = 12.0 * planck_shape(lams, 1100.0) / float(planck_shape(4.618, 1100.0))
    two_bb_pts = [
        {
            **p,
            "flux_mjy": float(p["flux_mjy"]) + float(cool_f[i] + warm_f[i]),
            "flux_err_mjy": 0.015 * (float(p["flux_mjy"]) + float(cool_f[i] + warm_f[i])),
        }
        for i, p in enumerate(star_only)
    ]
    comp_2bb = compare_sed_models(
        SedInput(candidate_id="two_bb", photometry=two_bb_pts, calibration_mode=True)
    )
    assert comp_2bb.star_2bb.n_params == 6
    assert comp_2bb.star_2bb.chi2 < comp_2bb.star_disk.chi2
    out_2bb = fit_sed_grid_bic(
        SedInput(candidate_id="two_bb", photometry=two_bb_pts, calibration_mode=True)
    )
    assert out_2bb.passed is True
    assert out_2bb.triggered_mimic is False
    assert "SOFT_SED_MIMIC_HOTDOG" not in out_2bb.flags
    assert "bic_star_2bb" in out_2bb.metrics

    # 4. Binary SED mimic in calibrated mode emits SOFT_SED_MIMIC_BINARY, never hard veto.
    bin_base = synthetic_photometry(6500.0, ks_mjy=30.0, rel_err=0.015)
    comp_flux = 15.0 * planck_shape(lams, 2400.0) / float(planck_shape(2.159, 2400.0))
    bin_pts = [
        {
            **p,
            "flux_mjy": float(p["flux_mjy"]) + float(comp_flux[i]),
            "flux_err_mjy": 0.01 * (float(p["flux_mjy"]) + float(comp_flux[i])),
        }
        for i, p in enumerate(bin_base)
    ]
    bin_cal = fit_sed_grid_bic(
        SedInput(candidate_id="bin_cal", photometry=bin_pts, calibration_mode=True)
    )
    assert bin_cal.triggered_mimic is False
    assert "SED_MIMIC_BINARY" not in bin_cal.flags
    if "EXCESS_REQUIRED" in bin_cal.flags and bin_cal.metrics["soft_sed_mimic_binary"] == 1.0:
        assert "SOFT_SED_MIMIC_BINARY" in bin_cal.flags

    # 5. Canonical Gaia+2MASS+WISE bands use Pecaut-Mamajek bolometric L_IR / L_star.
    ref = interpolate_pecaut_mamajek(0.82)
    g_mag = 12.0
    ks_mag = g_mag - ref.g_minus_ks
    w1_mag = ks_mag - ref.ks_minus_w1
    w2_mag = ks_mag - ref.ks_minus_w2
    w3_mag = w1_mag - ref.w1_minus_w3
    w4_mag = w1_mag - ref.w1_minus_w4

    def _band_pt(
        band: str, wav: float, mag: float, extra_mjy: float = 0.0
    ) -> dict[str, float | str]:
        c = convert_magnitude_point(band, wav, mag, 0.02, "Vega")
        f = c.flux_mjy + extra_mjy
        return {"band": band, "wavelength_um": wav, "flux_mjy": f, "flux_err_mjy": 0.03 * f}

    dust_300 = 8.0 * planck_shape(np.array([3.368, 4.618, 12.082, 22.194]), 300.0)
    dust_300 /= float(planck_shape(22.194, 300.0))
    pm_pts = [
        _band_pt("GAIA_BP", 0.511, 12.41),
        _band_pt("GAIA_G", 0.622, g_mag),
        _band_pt("GAIA_RP", 0.777, 11.59),
        _band_pt("2MASS_KS", 2.159, ks_mag),
        _band_pt("WISE_W1", 3.368, w1_mag, float(dust_300[0])),
        _band_pt("WISE_W2", 4.618, w2_mag, float(dust_300[1])),
        _band_pt("WISE_W3", 12.082, w3_mag, float(dust_300[2])),
        _band_pt("WISE_W4", 22.194, w4_mag, float(dust_300[3])),
    ]
    cand = CandidateRecord(candidate_id="pm_edd", ra_deg=15.0, dec_deg=25.0)
    (tmp_path / "photometry.json").write_text(
        json.dumps({"calibration_mode": True, "photometry": pm_pts}),
        encoding="utf-8",
    )
    pm_out = GridBicSedFalsifier().run(cand, tmp_path)
    assert pm_out.passed is True
    assert pm_out.triggered_mimic is False
    assert pm_out.metrics["used_pecaut_mamajek_bolometric"] == 1.0
    assert 200.0 <= pm_out.metrics["excess_only_t_dust_k"] <= 400.0
    assert 1.0e-4 < pm_out.metrics["l_ir_over_l_star"] < 0.2
    assert "COLOR_LOCUS_EXCESS" in pm_out.flags


def test_calibrated_sed_physical_bounds_excess_gating_and_2bb_constraints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from astrav.guardrails import sed as sed_mod

    # 1. Pure photosphere (dBIC < 10) in calibration_mode does NOT call fit_excess_only_dust.
    called = False

    def spy_fit_excess(*_args: object, **_kwargs: object) -> object:
        nonlocal called
        called = True
        msg = "fit_excess_only_dust must not run when excess_required is False"
        raise AssertionError(msg)

    with monkeypatch.context() as mp:
        mp.setattr(sed_mod, "fit_excess_only_dust", spy_fit_excess)
        phot_out = fit_sed_grid_bic(
            SedInput(
                candidate_id="pure_phot_cal",
                photometry=synthetic_photometry(5800.0, rel_err=0.02),
                calibration_mode=True,
            )
        )
    assert called is False
    assert "EXCESS_REQUIRED" not in phot_out.flags
    assert "SED_UNPHYSICAL_COLD_COLLAPSE" not in phot_out.flags
    assert phot_out.metrics["excess_only_t_dust_k"] == 0.0
    assert phot_out.metrics["l_ir_over_l_star"] == 0.0
    assert phot_out.metrics["excess_only_l_ir_over_l_star"] == 0.0
    assert phot_out.metrics["sed_physical_dust_valid"] == 0.0

    # 2. Cold 50 K boundary collapse / L_IR/L* > 1.0 emits SED_UNPHYSICAL_COLD_COLLAPSE.
    cold_pts = synthetic_photometry(5500.0, t_dust_k=50.0, w4_dust_mjy=50.0, rel_err=0.02)
    cold_out = fit_sed_grid_bic(
        SedInput(candidate_id="ch24_22_like", photometry=cold_pts, calibration_mode=True)
    )
    assert "EXCESS_REQUIRED" in cold_out.flags
    assert "SED_UNPHYSICAL_COLD_COLLAPSE" in cold_out.flags
    assert cold_out.metrics["sed_physical_dust_valid"] == 0.0
    assert cold_out.passed is False

    # 3. Valid physical 300 K dust excess sets sed_physical_dust_valid = 1.0 and passes.
    valid_pts = synthetic_photometry(5200.0, t_dust_k=300.0, w4_dust_mjy=5.0, rel_err=0.02)
    valid_out = fit_sed_grid_bic(
        SedInput(candidate_id="valid_edd", photometry=valid_pts, calibration_mode=True)
    )
    assert valid_out.passed is True
    assert valid_out.metrics["sed_physical_dust_valid"] == 1.0
    assert "SED_UNPHYSICAL_COLD_COLLAPSE" not in valid_out.flags
    assert valid_out.metrics["excess_only_l_ir_over_l_star"] == pytest.approx(
        valid_out.metrics["l_ir_over_l_star"]
    )

    # 4. Star+2BB T_warm is capped at <= 1500 K and dummy warm component cannot mask HotDOG.
    hot_pts = synthetic_photometry(5800.0, t_dust_k=1700.0, w4_dust_mjy=6.0, rel_err=0.02)
    hot_comp = compare_sed_models(
        SedInput(candidate_id="hot_cap", photometry=hot_pts, calibration_mode=True)
    )
    assert hot_comp.star_2bb.params["t_dust_warm_k"] <= 1500.0

    # Single-temperature disk has one degenerate 2BB component (< 10% excess flux).
    single_comp = compare_sed_models(
        SedInput(candidate_id="single_disk", photometry=valid_pts, calibration_mode=True)
    )
    assert single_comp.star_2bb.params["t_dust_warm_k"] <= 1500.0
    assert single_comp.best_model == "Star+Disk"

    # HotDOG continuum where Star+2BB has a dummy warm component (< 10% excess flux)
    # cannot mask SOFT_SED_MIMIC_HOTDOG (CH24_09-like).
    base_star = synthetic_photometry(5800.0, ks_mjy=25.0, rel_err=0.02)
    lams = np.array([float(p["wavelength_um"]) for p in base_star], dtype=np.float64)
    hd_excess = 30.0 * hotdog_shape(lams, alpha=2.2, lambda_c_um=3.2)
    hd_pts = [
        {
            **p,
            "flux_mjy": float(p["flux_mjy"]) + float(hd_excess[idx]),
            "flux_err_mjy": 0.005 * (float(p["flux_mjy"]) + float(hd_excess[idx])) + 0.001,
        }
        for idx, p in enumerate(base_star)
    ]
    hd_out = fit_sed_grid_bic(
        SedInput(
            candidate_id="ch24_09_hotdog",
            photometry=hd_pts,
            calibration_mode=True,
            systematic_flux_floor=0.005,
        )
    )
    assert hd_out.metrics["best_t_2bb_warm_k"] <= 1500.0
    assert hd_out.metrics["star_2bb_valid_two_component"] == 0.0
    assert hd_out.metrics["star_2bb_warm_flux_fraction"] < 0.10
    assert "EXCESS_REQUIRED" in hd_out.flags
    assert "SOFT_SED_MIMIC_HOTDOG" in hd_out.flags
    assert hd_out.metrics["soft_sed_mimic_hotdog"] == 1.0
