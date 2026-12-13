"""Offline unit tests for proper-motion epoch propagation and Bailer-Jones distance priors."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from astrav.core.schemas import CandidateRecord
from astrav.guardrails.astrometry import (
    ASTROMETRY_FILE,
    DEFAULT_BAILER_JONES_LENGTH_SCALE_PC,
    AstrometryPayload,
    BailerJonesInput,
    EpochPropagationInput,
    estimate_distance_bailer_jones,
    load_astrometry,
    propagate_candidate_epoch,
    propagate_epoch,
)

pytestmark = pytest.mark.unit


def test_propagate_epoch_zero_proper_motion_is_identity() -> None:
    out = propagate_epoch(
        EpochPropagationInput(
            ra_deg=150.1,
            dec_deg=2.2,
            epoch_jyear=2016.0,
            target_epoch_jyear=2026.0,
            pmra_mas_yr=0.0,
            pmdec_mas_yr=0.0,
        )
    )
    assert out.ra_deg == pytest.approx(150.1, abs=1e-9)
    assert out.dec_deg == pytest.approx(2.2, abs=1e-9)
    assert out.delta_epoch_yr == pytest.approx(10.0)
    assert out.separation_arcsec == pytest.approx(0.0, abs=1e-9)


def test_propagate_epoch_matches_linear_displacement_and_cos_dec() -> None:
    dec = 60.0
    out = propagate_epoch(
        EpochPropagationInput(
            ra_deg=120.0,
            dec_deg=dec,
            epoch_jyear=2016.0,
            target_epoch_jyear=2026.0,
            pmra_mas_yr=100.0,
            pmdec_mas_yr=-50.0,
        )
    )
    expected_dra_deg = (100.0 * 10.0 / 3_600_000.0) / math.cos(math.radians(dec))
    expected_ddec_deg = -50.0 * 10.0 / 3_600_000.0
    assert out.ra_deg - 120.0 == pytest.approx(expected_dra_deg, rel=1e-4)
    assert out.dec_deg - dec == pytest.approx(expected_ddec_deg, rel=1e-4)
    assert out.separation_arcsec == pytest.approx(math.hypot(1.0, 0.5), rel=1e-4)


def test_propagate_epoch_backward_and_ra_wrap() -> None:
    out = propagate_epoch(
        EpochPropagationInput(
            ra_deg=359.9999,
            dec_deg=0.0,
            epoch_jyear=2016.0,
            target_epoch_jyear=2026.0,
            pmra_mas_yr=500.0,
            pmdec_mas_yr=0.0,
        )
    )
    assert 0.0 <= out.ra_deg < 1.0
    back = propagate_epoch(
        EpochPropagationInput(
            ra_deg=out.ra_deg,
            dec_deg=out.dec_deg,
            epoch_jyear=2026.0,
            target_epoch_jyear=2016.0,
            pmra_mas_yr=500.0,
            pmdec_mas_yr=0.0,
        )
    )
    assert back.ra_deg == pytest.approx(359.9999, abs=1e-6)


def test_propagate_epoch_with_distance_and_rv_and_candidate_wrapper() -> None:
    cand = CandidateRecord(
        candidate_id="star_pm",
        ra_deg=210.5,
        dec_deg=-12.3,
        epoch_jyear=2016.0,
        pmra_mas_yr=-80.0,
        pmdec_mas_yr=60.0,
    )
    out = propagate_candidate_epoch(cand, 2021.0, distance_pc=50.0, radial_velocity_km_s=25.0)
    assert out.delta_epoch_yr == pytest.approx(5.0)
    assert out.separation_arcsec == pytest.approx(0.5, rel=1e-3)
    json.loads(out.model_dump_json())

    static_cand = CandidateRecord(candidate_id="static", ra_deg=10.0, dec_deg=5.0)
    static_out = propagate_candidate_epoch(static_cand, 2020.0)
    assert static_out.separation_arcsec == pytest.approx(0.0, abs=1e-9)


def test_bailer_jones_uses_direct_inversion_for_high_snr() -> None:
    est = estimate_distance_bailer_jones(
        BailerJonesInput(parallax_mas=10.0, parallax_error_mas=0.5)
    )
    assert est.used_bailer_jones_prior is False
    assert est.method == "direct_inversion"
    assert est.parallax_snr == pytest.approx(20.0)
    assert est.distance_pc == pytest.approx(100.0)
    assert est.distance_lo_pc == pytest.approx(1000.0 / 10.5)
    assert est.distance_hi_pc == pytest.approx(1000.0 / 9.5)
    assert est.flags == []


def test_bailer_jones_switches_at_snr_5_boundary() -> None:
    at_5 = estimate_distance_bailer_jones(
        BailerJonesInput(parallax_mas=5.0, parallax_error_mas=1.0)
    )
    assert at_5.used_bailer_jones_prior is False
    assert at_5.method == "direct_inversion"

    below_5 = estimate_distance_bailer_jones(
        BailerJonesInput(parallax_mas=4.9, parallax_error_mas=1.0)
    )
    assert below_5.used_bailer_jones_prior is True
    assert below_5.method == "bailer_jones_edsd"
    assert "LOW_PARALLAX_SNR_BAILER_JONES_PRIOR" in below_5.flags
    assert below_5.distance_lo_pc < below_5.distance_pc < below_5.distance_hi_pc


def test_bailer_jones_handles_zero_and_negative_parallax_and_prior_limit() -> None:
    neg = estimate_distance_bailer_jones(
        BailerJonesInput(parallax_mas=-0.8, parallax_error_mas=0.5, length_scale_pc=1350.0)
    )
    assert neg.used_bailer_jones_prior is True
    assert neg.method == "bailer_jones_edsd"
    assert "NONPOSITIVE_PARALLAX" in neg.flags
    assert "LOW_PARALLAX_SNR_BAILER_JONES_PRIOR" in neg.flags
    assert 0.0 < neg.distance_lo_pc < neg.distance_pc < neg.distance_hi_pc
    json.loads(neg.model_dump_json())

    # Uninformative parallax should converge to Gamma(k=3, scale=L): mode=2L, median~2.674L.
    L = DEFAULT_BAILER_JONES_LENGTH_SCALE_PC
    uninf = estimate_distance_bailer_jones(
        BailerJonesInput(parallax_mas=0.0, parallax_error_mas=100.0, length_scale_pc=L)
    )
    assert uninf.distance_mode_pc == pytest.approx(2.0 * L, rel=1e-2)
    assert uninf.distance_pc == pytest.approx(2.67406 * L, rel=2e-2)


def test_bailer_jones_zero_point_and_catalog_overrides() -> None:
    zp_est = estimate_distance_bailer_jones(
        BailerJonesInput(parallax_mas=5.0, parallax_error_mas=1.0, parallax_zp_mas=0.2)
    )
    assert zp_est.parallax_corrected_mas == pytest.approx(4.8)
    assert zp_est.used_bailer_jones_prior is True

    geo = estimate_distance_bailer_jones(
        BailerJonesInput(
            parallax_mas=0.4,
            parallax_error_mas=0.2,
            r_med_geo_pc=2100.0,
            r_lo_geo_pc=1600.0,
            r_hi_geo_pc=2900.0,
        )
    )
    assert geo.method == "bailer_jones_catalog_geo"
    assert geo.distance_pc == 2100.0

    photogeo = estimate_distance_bailer_jones(
        BailerJonesInput(
            parallax_mas=0.4,
            parallax_error_mas=0.2,
            r_med_geo_pc=2100.0,
            r_med_photogeo_pc=1950.0,
            r_lo_photogeo_pc=1550.0,
            r_hi_photogeo_pc=2400.0,
        )
    )
    assert photogeo.method == "bailer_jones_catalog_photogeo"
    assert photogeo.distance_pc == 1950.0


def test_astrometry_validation_and_file_loading(tmp_path: Path) -> None:
    assert load_astrometry(tmp_path) is None
    payload = {
        "epoch_jyear": 2016.0,
        "target_epoch_jyear": 2024.5,
        "pmra_mas_yr": 12.3,
        "pmdec_mas_yr": -4.5,
        "parallax_mas": 1.2,
        "parallax_error_mas": 0.4,
        "bailer_jones_length_scale_pc": 1350.0,
    }
    (tmp_path / ASTROMETRY_FILE).write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_astrometry(tmp_path)
    assert isinstance(loaded, AstrometryPayload)
    assert loaded.parallax_mas == 1.2

    with pytest.raises(ValidationError):
        BailerJonesInput(
            parallax_mas=1.0,
            parallax_error_mas=0.5,
            r_lo_geo_pc=2000.0,
            r_med_geo_pc=1000.0,
        )
    with pytest.raises(ValidationError):
        EpochPropagationInput(ra_deg=math.nan, dec_deg=0.0, target_epoch_jyear=2020.0)
