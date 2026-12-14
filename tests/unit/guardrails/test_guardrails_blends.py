"""HotDOG / crowded-field blend prior tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from guardrails_testkit import gaussian_image, write_fits_fz
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from astrav.core.schemas import CandidateRecord
from astrav.guardrails.blends import (
    BlendInput,
    HotDogBlendFalsifier,
    ResidualDipoleGBin,
    evaluate_blend_prior,
    expected_contaminants,
    hotdog_psf_blend_probability,
)

pytestmark = pytest.mark.unit


def blend(**kwargs: float) -> BlendInput:
    params: dict[str, float | str] = {"candidate_id": "c1", "excess_flux_mjy": 5.0}
    params.update(kwargs)
    return BlendInput.model_validate(params)


def test_isolated_bright_excess_passes() -> None:
    out = evaluate_blend_prior(blend())
    assert out.passed
    assert not out.triggered_mimic
    assert out.flags == []
    assert out.metrics["p_chance_blend"] < 0.01


def test_expected_contaminants_matches_closed_form() -> None:
    inp = blend(excess_flux_mjy=4.0, beam_fwhm_arcsec=12.0, n_ref_per_deg2=1000.0)
    area_deg2 = math.pi * 6.0**2 / 3600.0**2
    assert expected_contaminants(inp) == pytest.approx(1000.0 * 4.0**-1.5 * area_deg2)


def test_faint_excess_in_large_beam_is_a_probable_blend() -> None:
    out = evaluate_blend_prior(blend(excess_flux_mjy=0.05, beam_fwhm_arcsec=30.0))
    assert not out.passed
    assert out.triggered_mimic
    assert "CHANCE_BLEND_PROBABLE" in out.flags


def test_offset_neighbour_and_secondary_peak_flags() -> None:
    out = evaluate_blend_prior(
        blend(
            centroid_offset_arcsec=4.0,
            astrometric_sigma_arcsec=1.0,
            n_gaia_neighbors=2,
            n_secondary_peaks=1,
        )
    )
    assert out.flags == ["CENTROID_OFFSET", "GAIA_NEIGHBOR_IN_BEAM", "SECONDARY_PEAK"]
    assert out.metrics["centroid_offset_sigma"] == 4.0
    assert out.triggered_mimic


def test_input_bounds_are_enforced() -> None:
    with pytest.raises(ValidationError):
        blend(beam_fwhm_arcsec=500.0)
    with pytest.raises(ValidationError):
        blend(excess_flux_mjy=0.0)
    with pytest.raises(ValidationError):
        blend(p_chance_threshold=1.0)


def test_falsifier_run_uses_blend_json_and_cutouts(tmp_path: Path) -> None:
    plugin = HotDogBlendFalsifier()
    cand = CandidateRecord(candidate_id="c9", ra_deg=3.0, dec_deg=4.0)
    assert plugin.run(cand, tmp_path).flags == ["NO_BLEND_INPUTS"]
    (tmp_path / "blend.json").write_text(json.dumps({"excess_flux_mjy": 5.0}))
    clean = plugin.run(cand, tmp_path)
    assert clean.passed
    assert clean.candidate_id == "c9"
    image = gaussian_image() + gaussian_image(25.0, 8.0, 400.0, background=0.0)
    write_fits_fz(tmp_path / "wise_w4.fits.fz", np.rint(image).astype(np.int32))
    blended = plugin.run(cand, tmp_path)
    assert blended.flags == ["SECONDARY_PEAK"]
    assert blended.artifact_paths == ["blend.json", "wise_w4.fits.fz"]
    (tmp_path / "blend.json").write_text(json.dumps({"excess_flux_mjy": -1.0}))
    assert plugin.run(cand, tmp_path).flags == ["INVALID_BLEND_INPUTS"]


def test_tool_spec_is_offline() -> None:
    spec = HotDogBlendFalsifier().to_tool_spec()
    assert spec.network_required is False
    assert spec.input_model is BlendInput


fluxes = st.floats(min_value=0.01, max_value=1000.0)
beams = st.floats(min_value=1.0, max_value=60.0)


@settings(max_examples=35, deadline=None)
@given(flux=fluxes, beam=beams, factor=st.floats(min_value=1.01, max_value=10.0))
def test_p_chance_is_monotonic(flux: float, beam: float, factor: float) -> None:
    base = evaluate_blend_prior(blend(excess_flux_mjy=flux, beam_fwhm_arcsec=beam))
    p = base.metrics["p_chance_blend"]
    assert 0.0 <= p <= 1.0
    brighter = evaluate_blend_prior(blend(excess_flux_mjy=flux * factor, beam_fwhm_arcsec=beam))
    assert brighter.metrics["p_chance_blend"] <= p
    if beam * factor <= 120.0:
        wider = evaluate_blend_prior(blend(excess_flux_mjy=flux, beam_fwhm_arcsec=beam * factor))
        assert wider.metrics["p_chance_blend"] >= p


@settings(max_examples=35, deadline=None)
@given(flux=fluxes, beam=beams)
def test_triggered_mimic_is_exactly_not_passed(flux: float, beam: float) -> None:
    out = evaluate_blend_prior(blend(excess_flux_mjy=flux, beam_fwhm_arcsec=beam))
    assert out.triggered_mimic is (not out.passed)
    assert out.passed is (out.flags == [])


def test_hotdog_psf_blend_prior_and_ceiling_flag() -> None:
    p_euclid = hotdog_psf_blend_probability(excess_flux_mjy=0.25, theta_psf_arcsec=0.16)
    p_coarse = hotdog_psf_blend_probability(excess_flux_mjy=0.25, theta_psf_arcsec=4.0)
    assert 0.0 < p_euclid < p_coarse < 1.0

    # High-res Euclid PSF passes below ceiling.
    euclid_out = evaluate_blend_prior(blend(excess_flux_mjy=5.0, deblending_resolution_arcsec=0.16))
    assert euclid_out.passed is True
    assert "PSF_BACKGROUND_BLEND_CEILING" not in euclid_out.flags
    assert euclid_out.metrics["deblending_resolution_arcsec"] == 0.16
    assert euclid_out.metrics["p_blend_psf"] < 0.01

    # Coarse seeing on faint excess exceeds PSF background blend ceiling.
    coarse_out = evaluate_blend_prior(
        blend(
            excess_flux_mjy=0.2,
            beam_fwhm_arcsec=6.0,
            deblending_resolution_arcsec=4.0,
            psf_blend_ceiling_threshold=0.01,
        )
    )
    assert not coarse_out.passed
    assert coarse_out.triggered_mimic
    assert "PSF_BACKGROUND_BLEND_CEILING" in coarse_out.flags
    assert coarse_out.metrics["p_blend_psf"] >= 0.01

    with pytest.raises(ValueError, match="excess_flux_mjy"):
        hotdog_psf_blend_probability(0.0, 1.0)
    with pytest.raises(ValueError, match="theta_psf_arcsec"):
        hotdog_psf_blend_probability(1.0, -0.5)


def test_auto_veto_flags_wise_optical_and_radio() -> None:
    # Clean optional fields do NOT trigger any auto-veto.
    clean = evaluate_blend_prior(
        BlendInput(
            candidate_id="clean",
            excess_flux_mjy=5.0,
            wise_cc_flags="0000",
            wise_ext_flg=0,
            wise_moon_lev="0000",
            wise_w4_cirrus_var=1.0,
            optical_residual_n_sources=0,
            optical_residual_peak_snr=1.5,
            gaia_ruwe=1.05,
            gaia_ipd_frac_multi_peak=0.0,
            gaia_neighbor_3arcsec_flux_ratio=0.0,
            gaia_neighbor_10arcsec_flux_ratio=0.0,
            radio_peak_snr=2.0,
        )
    )
    assert clean.passed is True
    assert clean.flags == []

    # WISE artifact auto-veto triggers.
    assert (
        "AUTO_MIMIC_WISE_ARTIFACT"
        in evaluate_blend_prior(
            BlendInput(candidate_id="w1", excess_flux_mjy=5.0, wise_cc_flags="00D0")
        ).flags
    )
    assert (
        "AUTO_MIMIC_WISE_ARTIFACT"
        in evaluate_blend_prior(
            BlendInput(candidate_id="w2", excess_flux_mjy=5.0, wise_ext_flg=3)
        ).flags
    )
    assert (
        "AUTO_MIMIC_WISE_ARTIFACT"
        in evaluate_blend_prior(
            BlendInput(candidate_id="w3", excess_flux_mjy=5.0, wise_moon_lev="0070")
        ).flags
    )
    assert (
        "AUTO_MIMIC_WISE_ARTIFACT"
        in evaluate_blend_prior(
            BlendInput(candidate_id="w4", excess_flux_mjy=5.0, wise_w4_cirrus_var=8.5)
        ).flags
    )

    # Optical blend auto-veto triggers.
    assert (
        "AUTO_MIMIC_OPTICAL_BLEND"
        in evaluate_blend_prior(
            BlendInput(candidate_id="o1", excess_flux_mjy=5.0, optical_residual_n_sources=1)
        ).flags
    )
    assert (
        "AUTO_MIMIC_OPTICAL_BLEND"
        in evaluate_blend_prior(
            BlendInput(candidate_id="o2", excess_flux_mjy=5.0, optical_residual_peak_snr=6.0)
        ).flags
    )
    assert (
        "AUTO_MIMIC_OPTICAL_BLEND"
        in evaluate_blend_prior(
            BlendInput(
                candidate_id="o3", excess_flux_mjy=5.0, gaia_neighbor_3arcsec_flux_ratio=0.08
            )
        ).flags
    )
    assert (
        "AUTO_MIMIC_OPTICAL_BLEND"
        in evaluate_blend_prior(
            BlendInput(candidate_id="o4", excess_flux_mjy=5.0, gaia_ipd_frac_multi_peak=12.0)
        ).flags
    )
    assert (
        "AUTO_MIMIC_OPTICAL_BLEND"
        in evaluate_blend_prior(
            BlendInput(
                candidate_id="o5",
                excess_flux_mjy=5.0,
                gaia_ruwe=1.6,
                gaia_nss_two_body_orbit=True,
            )
        ).flags
    )

    # Radio AGN auto-veto triggers.
    assert (
        "AUTO_MIMIC_RADIO_AGN"
        in evaluate_blend_prior(
            BlendInput(candidate_id="r1", excess_flux_mjy=5.0, radio_peak_snr=6.2)
        ).flags
    )
    assert (
        "AUTO_MIMIC_RADIO_AGN"
        in evaluate_blend_prior(
            BlendInput(candidate_id="r2", excess_flux_mjy=5.0, radio_flux_mjy=2.5)
        ).flags
    )


def test_blend_falsifier_detects_residual_cutout_auto_veto(tmp_path: Path) -> None:
    cand = CandidateRecord(candidate_id="res_blend", ra_deg=10.0, dec_deg=20.0)
    (tmp_path / "blend.json").write_text(json.dumps({"excess_flux_mjy": 5.0}), encoding="utf-8")
    # Residual cutout with strong off-source companion.
    resid = np.zeros((48, 48), dtype=np.float64)
    ix = np.arange(48)[None, :]
    iy = np.arange(48)[:, None]
    resid += (((7 * ix + 13 * iy) % 11) - 5).astype(np.float64)
    resid += gaussian_image(36.0, 12.0, 180.0, background=0.0, side=48)
    write_fits_fz(tmp_path / "legacy_resid.fits.fz", np.rint(resid).astype(np.int32))
    out = HotDogBlendFalsifier().run(cand, tmp_path)
    assert not out.passed
    assert "AUTO_MIMIC_OPTICAL_BLEND" in out.flags
    assert out.metrics["optical_residual_n_sources"] >= 1.0


def test_blend_falsifier_ignores_radio_cutouts_for_secondary_peak_flag(tmp_path: Path) -> None:
    cand = CandidateRecord(candidate_id="radio_quiet", ra_deg=10.0, dec_deg=20.0)
    (tmp_path / "blend.json").write_text(json.dumps({"excess_flux_mjy": 5.0}), encoding="utf-8")
    radio_img = gaussian_image(25.0, 8.0, 400.0, background=0.0)
    write_fits_fz(tmp_path / "vlass.fits.fz", np.rint(radio_img).astype(np.int32))
    out = HotDogBlendFalsifier().run(cand, tmp_path)
    assert out.passed is True
    assert out.flags == []
    assert out.metrics["n_secondary_peaks"] == 0.0


def test_has_measured_excess_false_skips_chance_blend_but_keeps_vetoes(tmp_path: Path) -> None:
    clean_no_excess = evaluate_blend_prior(
        BlendInput(
            candidate_id="ctrl_clean",
            excess_flux_mjy=0.25,
            beam_fwhm_arcsec=12.0,
            deblending_resolution_arcsec=4.0,
            has_measured_excess=False,
        )
    )
    assert clean_no_excess.passed is True
    assert clean_no_excess.triggered_mimic is False
    assert clean_no_excess.flags == []
    assert clean_no_excess.metrics["p_chance_blend"] == 0.0
    assert clean_no_excess.metrics["expected_contaminants"] == 0.0
    assert clean_no_excess.metrics["p_blend_psf"] == 0.0

    # Real auto-vetoes still fire when has_measured_excess is False.
    vetoed = evaluate_blend_prior(
        BlendInput(
            candidate_id="ctrl_radio",
            excess_flux_mjy=0.25,
            has_measured_excess=False,
            radio_peak_snr=7.5,
        )
    )
    assert vetoed.passed is False
    assert vetoed.triggered_mimic is True
    assert vetoed.flags == ["AUTO_MIMIC_RADIO_AGN"]

    # HotDogBlendFalsifier also ignores off-source residuals outside 45 px search radius.
    cand = CandidateRecord(candidate_id="far_resid_blend", ra_deg=10.0, dec_deg=20.0)
    (tmp_path / "blend.json").write_text(json.dumps({"excess_flux_mjy": 5.0}), encoding="utf-8")
    ix = np.arange(128)[None, :]
    iy = np.arange(128)[:, None]
    far_resid = (((7 * ix + 13 * iy) % 11) - 5).astype(np.float64) + gaussian_image(
        10.0, 10.0, 200.0, background=0.0, side=128
    )
    write_fits_fz(tmp_path / "ls_dr10_resid.fits.fz", np.rint(far_resid).astype(np.int32))
    out = HotDogBlendFalsifier().run(cand, tmp_path)
    assert out.passed is True
    assert out.flags == []
    assert out.metrics["optical_residual_n_sources"] == 0.0


def test_calibrated_hard_vs_soft_veto_split_and_ungated_nss() -> None:
    # 1. Hard vetoes ONLY trigger triggered_mimic = True.
    assert evaluate_blend_prior(
        BlendInput(
            candidate_id="h_radio",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            radio_peak_snr=5.2,
        )
    ).flags == ["AUTO_MIMIC_RADIO_AGN"]

    # Hard cc_flags D/P/H/O only on detected bands (not lowercase, not undetected 'U' band).
    assert (
        "AUTO_MIMIC_WISE_ARTIFACT"
        not in evaluate_blend_prior(
            BlendInput(
                candidate_id="w_soft_cc",
                excess_flux_mjy=5.0,
                calibrated_veto_mode=True,
                wise_cc_flags="00dD",
                wise_ph_qual="AAAU",
            )
        ).flags
    )
    hard_cc = evaluate_blend_prior(
        BlendInput(
            candidate_id="w_hard_cc",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            wise_cc_flags="00D0",
            wise_ph_qual="AAAU",
        )
    )
    assert hard_cc.triggered_mimic is True
    assert "AUTO_MIMIC_WISE_ARTIFACT" in hard_cc.flags

    # W4 cirrus hard-vetoes ONLY when W3 excess < 3 sigma.
    cirrus_with_w3 = evaluate_blend_prior(
        BlendInput(
            candidate_id="w_cirrus_ok",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            wise_w4_cirrus_var=9.0,
            w3_excess_snr=4.5,
        )
    )
    assert cirrus_with_w3.triggered_mimic is False
    assert "AUTO_MIMIC_WISE_ARTIFACT" not in cirrus_with_w3.flags

    cirrus_no_w3 = evaluate_blend_prior(
        BlendInput(
            candidate_id="w_cirrus_bad",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            wise_w4_cirrus_var=9.0,
            w3_excess_snr=1.5,
        )
    )
    assert cirrus_no_w3.triggered_mimic is True
    assert "AUTO_MIMIC_WISE_ARTIFACT" in cirrus_no_w3.flags

    # Gaia 3" neighbor >= 0.05 and hard binary (RUWE >= 2.5 or IPD >= 10).
    nb3 = evaluate_blend_prior(
        BlendInput(
            candidate_id="g_nb3",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            gaia_neighbor_3arcsec_flux_ratio=0.06,
        )
    )
    assert nb3.triggered_mimic is True
    assert "GAIA_NEIGHBOR_3ARCSEC" in nb3.flags

    hard_bin = evaluate_blend_prior(
        BlendInput(
            candidate_id="g_bin",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            gaia_ruwe=2.6,
        )
    )
    assert hard_bin.triggered_mimic is True
    assert "GAIA_HARD_BINARY" in hard_bin.flags

    # 2. All 10 soft risk scores keep triggered_mimic = False and passed = True.
    soft_all = evaluate_blend_prior(
        BlendInput(
            candidate_id="soft_all",
            excess_flux_mjy=0.05,
            excess_flux_err_mjy=0.01,
            excess_band="W3",
            calibrated_veto_mode=True,
            sed_excess_required=True,
            sed_mimic_binary=True,
            sed_mimic_hotdog=True,
            optical_secondary_peaks_in_6as=1,
            optical_secondary_max_flux_ratio=0.12,
            gaia_g_mag=14.2,
            residual_dipole_ratio=0.9,
            residual_peak_snr=18.0,
            residual_dipole_g_bins=[
                ResidualDipoleGBin(g_min=10.0, g_max=13.0, p95_peak_snr=30.0),
                ResidualDipoleGBin(g_min=13.0, g_max=16.0, p95_peak_snr=12.0),
            ],
            gaia_ruwe=1.8,
            gaia_nss_two_body_orbit=True,
            gaia_vari_rotation_modulation=True,
            simbad_otype="BY*",
            gaia_vari_eclipsing_binary=True,
            control_percentiles={"dipole_snr": 97.5},
        )
    )
    assert soft_all.passed is True
    assert soft_all.triggered_mimic is False
    assert soft_all.metrics["n_hard_vetoes"] == 0.0
    assert soft_all.metrics["n_soft_risk_flags"] == 10.0
    assert soft_all.metrics["beam_fwhm_arcsec"] == pytest.approx(6.5)
    assert soft_all.metrics["control_pct.dipole_snr"] == pytest.approx(97.5)
    assert set(soft_all.flags) == {
        "SOFT_CHANCE_BLEND_PRIOR",
        "SOFT_GAIA_EB_VARIABILITY",
        "SOFT_GAIA_NSS_ORBIT",
        "SOFT_GAIA_ROTATION_MODULATION",
        "SOFT_GAIA_RUWE_ELEVATED",
        "SOFT_OPT_PEAK_IN_6AS",
        "SOFT_RESID_DIPOLE_P95",
        "SOFT_SED_MIMIC_BINARY",
        "SOFT_SED_MIMIC_HOTDOG",
        "SOFT_SIMBAD_ACTIVE_OTYPE",
    }

    # 3. NSS two-body orbit and acceleration report at ANY RUWE (fixing old RUWE >= 1.4 gate).
    nss_low_ruwe = evaluate_blend_prior(
        BlendInput(
            candidate_id="nss_low",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            gaia_ruwe=1.02,
            gaia_nss_acceleration_astro=True,
        )
    )
    assert nss_low_ruwe.passed is True
    assert nss_low_ruwe.triggered_mimic is False
    assert nss_low_ruwe.flags == ["SOFT_GAIA_NSS_ORBIT"]

    # 4. SOFT_CHANCE_BLEND_PRIOR is suppressed when excess / err < 3.0.
    low_snr_exc = evaluate_blend_prior(
        BlendInput(
            candidate_id="low_snr",
            excess_flux_mjy=0.05,
            excess_flux_err_mjy=0.03,
            excess_band="W3",
            calibrated_veto_mode=True,
        )
    )
    assert low_snr_exc.flags == []
    assert low_snr_exc.metrics["p_chance_blend"] == 0.0

    # 5. Bipolar dipole BELOW G-bin p95 is NOT blindly discarded or flagged.
    below_p95 = evaluate_blend_prior(
        BlendInput(
            candidate_id="dip_ok",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            gaia_g_mag=11.5,
            residual_dipole_ratio=0.95,
            residual_peak_snr=15.0,
            residual_dipole_g_bins=[
                ResidualDipoleGBin(g_min=10.0, g_max=13.0, p95_peak_snr=30.0),
            ],
        )
    )
    assert below_p95.passed is True
    assert below_p95.triggered_mimic is False
    assert "SOFT_RESID_DIPOLE_P95" not in below_p95.flags


def test_calibrated_blend_falsifier_cutout_integration(tmp_path: Path) -> None:
    cand = CandidateRecord(candidate_id="cal_cutout", ra_deg=10.0, dec_deg=20.0)
    (tmp_path / "blend.json").write_text(
        json.dumps(
            {
                "excess_flux_mjy": 5.0,
                "calibrated_veto_mode": True,
                "residual_dipole_control_p95": 15.0,
            }
        ),
        encoding="utf-8",
    )
    # Optical stamp (96x96 at 0.262"/px) with a 10% companion at 3.9" (15 px).
    ix = np.arange(96)[None, :]
    iy = np.arange(96)[:, None]
    noise = (((7 * ix + 13 * iy) % 11) - 5).astype(np.float64)
    opt = (
        gaussian_image(47.5, 47.5, 1000.0, background=100.0, side=96)
        + gaussian_image(62.5, 47.5, 120.0, background=0.0, side=96)
        + noise
    )
    write_fits_fz(tmp_path / "ls_dr10.fits.fz", np.rint(opt).astype(np.int32))
    # Residual stamp with strong off-core bipolar Tractor dipole (~2.1" = 8 px) exceeding p95 = 15.
    resid = (
        noise
        + gaussian_image(55.5, 47.5, 140.0, background=0.0, side=96, sigma=1.4)
        - gaussian_image(39.5, 47.5, 130.0, background=0.0, side=96, sigma=1.4)
    )
    write_fits_fz(tmp_path / "ls_dr10_resid.fits.fz", np.rint(resid).astype(np.int32))

    out = HotDogBlendFalsifier().run(cand, tmp_path)
    assert out.passed is True
    assert out.triggered_mimic is False
    assert "SOFT_OPT_PEAK_IN_6AS" in out.flags
    assert "SOFT_RESID_DIPOLE_P95" in out.flags
    assert out.metrics["residual_is_bipolar_dipole"] == 1.0
    assert 0.7 <= out.metrics["residual_dipole_ratio"] <= 1.2


def test_calibrated_eb_best_class_simbad_eb_query_euclid_neighbor_and_fits_pixscale(
    tmp_path: Path,
) -> None:
    from astropy.io import fits

    # 1. Gaia DR4 best_class="ECL" (with has_vari_eclipsing_binary=False) and SIMBAD "EB?".
    ecl_out = evaluate_blend_prior(
        BlendInput(
            candidate_id="ch24_26_like",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            gaia_vari_eclipsing_binary=False,
            gaia_phot_variable_best_class="ECL",
            gaia_phot_variable_score=0.999992,
            simbad_otype="EB?",
        )
    )
    assert ecl_out.passed is True
    assert ecl_out.triggered_mimic is False
    assert "SOFT_GAIA_EB_VARIABILITY" in ecl_out.flags
    assert "SOFT_SIMBAD_ACTIVE_OTYPE" in ecl_out.flags
    assert ecl_out.metrics["gaia_phot_variable_score"] == pytest.approx(0.999992)

    # 2. Euclid VIS < 1.5" neighbor triggers hard veto EUCLID_NEIGHBOR_1P5ARCSEC.
    euclid_hit = evaluate_blend_prior(
        BlendInput(
            candidate_id="euclid_hit",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            euclid_mer_neighbor_within_1p5arcsec=True,
        )
    )
    assert euclid_hit.passed is False
    assert euclid_hit.triggered_mimic is True
    assert euclid_hit.flags == ["EUCLID_NEIGHBOR_1P5ARCSEC"]
    assert euclid_hit.metrics["euclid_mer_neighbor_within_1p5arcsec"] == 1.0

    euclid_clean = evaluate_blend_prior(
        BlendInput(
            candidate_id="euclid_clean",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            euclid_mer_neighbor_within_1p5arcsec=False,
        )
    )
    assert euclid_clean.passed is True
    assert euclid_clean.triggered_mimic is False
    assert euclid_clean.flags == []
    assert euclid_clean.metrics["euclid_mer_neighbor_within_1p5arcsec"] == 0.0

    # 3. Per-cutout FITS PIXSCALE takes precedence over scalar optical_pixel_scale_arcsec.
    cand = CandidateRecord(candidate_id="multiscale", ra_deg=10.0, dec_deg=20.0)
    (tmp_path / "blend.json").write_text(
        json.dumps(
            {
                "excess_flux_mjy": 5.0,
                "calibrated_veto_mode": True,
                # Scalar fallback is 0.262"/px; FITS PIXSCALE=0.10"/px must take precedence.
                "optical_pixel_scale_arcsec": 0.262,
            }
        ),
        encoding="utf-8",
    )
    ix = np.arange(96)[None, :]
    iy = np.arange(96)[:, None]
    noise = (((7 * ix + 13 * iy) % 11) - 5).astype(np.float64)
    # Companion at 35 px from center: at PIXSCALE=0.10"/px this is 3.5" (<= 6"), so MUST be found.
    euclid_img = (
        gaussian_image(47.5, 47.5, 1000.0, background=100.0, side=96)
        + gaussian_image(82.5, 47.5, 150.0, background=0.0, side=96)
        + noise
    )
    hdr = fits.Header({"PIXSCALE": 0.10})
    comp = fits.CompImageHDU(
        data=np.rint(euclid_img).astype(np.int32),
        header=hdr,
        compression_type="GZIP_1",
    )
    fits.HDUList([fits.PrimaryHDU(), comp]).writeto(tmp_path / "euclid_vis.fits.fz", overwrite=True)

    multi_out = HotDogBlendFalsifier().run(cand, tmp_path)
    assert multi_out.passed is True
    assert "SOFT_OPT_PEAK_IN_6AS" in multi_out.flags
    assert multi_out.metrics["optical_secondary_peaks_in_6as"] == 1.0
    assert multi_out.metrics["optical_secondary_min_offset_arcsec"] == pytest.approx(3.5, abs=0.2)


def test_calibrated_unwise_chromatic_blend_hard_and_soft_flags() -> None:
    hard = evaluate_blend_prior(
        BlendInput(
            candidate_id="ch24_09_like",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            unwise_w1_offset_arcsec=0.04,
            unwise_w2_offset_arcsec=0.26,
            unwise_w2_minus_w1_arcsec=0.22,
            unwise_w2_minus_w1_sigma=5.4,
            w3_minus_w4_mag=2.65,
        )
    )
    assert hard.passed is False
    assert hard.triggered_mimic is True
    assert hard.flags == ["AUTO_MIMIC_UNWISE_CHROMATIC_BLEND"]
    assert hard.metrics["unwise_w1_offset_arcsec"] == pytest.approx(0.04)
    assert hard.metrics["unwise_w2_offset_arcsec"] == pytest.approx(0.26)
    assert hard.metrics["unwise_w2_minus_w1_arcsec"] == pytest.approx(0.22)
    assert hard.metrics["unwise_w2_minus_w1_sigma"] == pytest.approx(5.4)
    assert hard.metrics["w3_minus_w4_mag"] == pytest.approx(2.65)

    soft = evaluate_blend_prior(
        BlendInput(
            candidate_id="marginal_shift",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            unwise_w2_minus_w1_arcsec=0.12,
            unwise_w2_minus_w1_sigma=2.4,
        )
    )
    assert soft.passed is True
    assert soft.triggered_mimic is False
    assert soft.flags == ["SOFT_UNWISE_CENTROID_SHIFT"]

    soft_sub_3sigma = evaluate_blend_prior(
        BlendInput(
            candidate_id="large_shift_low_sigma",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            unwise_w2_minus_w1_arcsec=0.18,
            unwise_w2_minus_w1_sigma=2.5,
        )
    )
    assert soft_sub_3sigma.passed is True
    assert soft_sub_3sigma.triggered_mimic is False
    assert soft_sub_3sigma.flags == ["SOFT_UNWISE_CENTROID_SHIFT"]

    clean = evaluate_blend_prior(
        BlendInput(
            candidate_id="clean_unwise",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            unwise_w2_minus_w1_arcsec=0.05,
            unwise_w2_minus_w1_sigma=1.1,
        )
    )
    assert clean.passed is True
    assert clean.triggered_mimic is False
    assert clean.flags == []


def test_calibrated_class_ii_yso_and_xray_flags() -> None:
    # CH24_33-like Class II YSO: L_IR/L* >= 0.10 + X-ray + SIMBAD EmLine*.
    yso = evaluate_blend_prior(
        BlendInput(
            candidate_id="ch24_33_like",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            xray_detected=True,
            xray_det_like=42.5,
            xray_lum_erg_s=2.45e30,
            excess_l_ir_over_l_star=0.136,
            simbad_otype="EmLine*",
        )
    )
    assert yso.passed is False
    assert yso.triggered_mimic is True
    assert "AUTO_MIMIC_CLASS_II_YSO" in yso.flags
    assert "SOFT_XRAY_ACTIVE_YSO" in yso.flags
    assert "SOFT_OPTICALLY_THICK_DISK" in yso.flags
    assert "SOFT_SIMBAD_ACTIVE_OTYPE" in yso.flags
    assert yso.metrics["xray_detected"] == 1.0
    assert yso.metrics["xray_det_like"] == pytest.approx(42.5)
    assert yso.metrics["xray_lum_erg_s"] == pytest.approx(2.45e30)
    assert yso.metrics["excess_l_ir_over_l_star"] == pytest.approx(0.136)

    # SIMBAD emission/YSO otype + optically thick disk triggers hard veto even without X-ray.
    simbad_yso = evaluate_blend_prior(
        BlendInput(
            candidate_id="ttauri",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            xray_detected=False,
            excess_l_ir_over_l_star=0.12,
            simbad_otype="TT*",
        )
    )
    assert simbad_yso.passed is False
    assert simbad_yso.triggered_mimic is True
    assert "AUTO_MIMIC_CLASS_II_YSO" in simbad_yso.flags
    assert "SOFT_OPTICALLY_THICK_DISK" in simbad_yso.flags
    assert "SOFT_XRAY_ACTIVE_YSO" not in simbad_yso.flags

    # X-ray detected with low L_IR/L* (< 0.10) emits SOFT_XRAY_ACTIVE_YSO only (no hard veto).
    xray_only = evaluate_blend_prior(
        BlendInput(
            candidate_id="ch24_13_like",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            xray_detected=True,
            excess_l_ir_over_l_star=0.02,
        )
    )
    assert xray_only.passed is True
    assert xray_only.triggered_mimic is False
    assert xray_only.flags == ["SOFT_XRAY_ACTIVE_YSO"]

    # Optically thick disk alone emits SOFT_OPTICALLY_THICK_DISK only (no hard veto).
    thick_only = evaluate_blend_prior(
        BlendInput(
            candidate_id="thick_disk",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            xray_detected=False,
            excess_l_ir_over_l_star=0.15,
            simbad_otype="Star",
        )
    )
    assert thick_only.passed is True
    assert thick_only.triggered_mimic is False
    assert thick_only.flags == ["SOFT_OPTICALLY_THICK_DISK"]


def test_calibrated_radio_5arcsec_radius_and_w4_undetected_cirrus_guard() -> None:
    # On-source radio detection inside <= 5.0" triggers hard veto.
    on_src_5as = evaluate_blend_prior(
        BlendInput(
            candidate_id="radio_on_src",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            radio_peak_snr=6.1,
            radio_peak_offset_arcsec=1.4,
            radio_peak_snr_5arcsec=6.1,
        )
    )
    assert on_src_5as.passed is False
    assert on_src_5as.triggered_mimic is True
    assert on_src_5as.flags == ["AUTO_MIMIC_RADIO_AGN"]
    assert on_src_5as.metrics["radio_peak_offset_arcsec"] == pytest.approx(1.4)
    assert on_src_5as.metrics["radio_peak_snr_5arcsec"] == pytest.approx(6.1)

    on_src_offset = evaluate_blend_prior(
        BlendInput(
            candidate_id="radio_on_src_off",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            radio_peak_snr=5.5,
            radio_peak_offset_arcsec=4.8,
        )
    )
    assert on_src_offset.triggered_mimic is True
    assert on_src_offset.flags == ["AUTO_MIMIC_RADIO_AGN"]

    # CH24_24-like offset radio source at 10.58" emits SOFT_RADIO_OFFSET_SOURCE, not hard veto.
    offset_src = evaluate_blend_prior(
        BlendInput(
            candidate_id="ch24_24_like",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            radio_peak_snr=12.4,
            radio_peak_offset_arcsec=10.58,
            radio_peak_snr_5arcsec=1.2,
            radio_agn_detected=True,
        )
    )
    assert offset_src.passed is True
    assert offset_src.triggered_mimic is False
    assert offset_src.flags == ["SOFT_RADIO_OFFSET_SOURCE"]

    # Far offset > 12" emits neither hard veto nor offset soft flag.
    far_src = evaluate_blend_prior(
        BlendInput(
            candidate_id="radio_far",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            radio_peak_snr=15.0,
            radio_peak_offset_arcsec=14.0,
            radio_peak_snr_5arcsec=0.8,
        )
    )
    assert far_src.passed is True
    assert far_src.triggered_mimic is False
    assert far_src.flags == []

    # CH24_01 / CH24_19 guard: W4 undetected (ph_qual[3] in ('U', 'X')) disables W4 cirrus veto.
    for qual in ("AAAU", "AAAX"):
        w4_u = evaluate_blend_prior(
            BlendInput(
                candidate_id=f"w4_cirrus_{qual}",
                excess_flux_mjy=5.0,
                calibrated_veto_mode=True,
                wise_w4_cirrus_var=12.0,
                w3_excess_snr=1.0,
                wise_ph_qual=qual,
            )
        )
        assert w4_u.passed is True
        assert w4_u.triggered_mimic is False
        assert "AUTO_MIMIC_WISE_ARTIFACT" not in w4_u.flags

    # Detected W4 with low W3 excess still triggers W4 cirrus hard veto.
    w4_det = evaluate_blend_prior(
        BlendInput(
            candidate_id="w4_cirrus_det",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            wise_w4_cirrus_var=12.0,
            w3_excess_snr=1.0,
            wise_ph_qual="AAAB",
        )
    )
    assert w4_det.triggered_mimic is True
    assert "AUTO_MIMIC_WISE_ARTIFACT" in w4_det.flags


def test_calibrated_dipole_requires_bipolar_and_masks_saturated_cores(tmp_path: Path) -> None:
    # Non-bipolar residual peak above p95 must NOT fire SOFT_RESID_DIPOLE_P95.
    non_bipolar = evaluate_blend_prior(
        BlendInput(
            candidate_id="crater_only",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            residual_dipole_ratio=0.05,
            residual_peak_snr=120.0,
            residual_is_bipolar_dipole=False,
            residual_dipole_control_p95=15.0,
        )
    )
    assert non_bipolar.passed is True
    assert "SOFT_RESID_DIPOLE_P95" not in non_bipolar.flags
    assert non_bipolar.metrics["residual_is_bipolar_dipole"] == 0.0

    non_bipolar_pct = evaluate_blend_prior(
        BlendInput(
            candidate_id="crater_pct",
            excess_flux_mjy=5.0,
            calibrated_veto_mode=True,
            residual_dipole_ratio=0.8,
            residual_dipole_pct=99.0,
            residual_is_bipolar_dipole=False,
        )
    )
    assert "SOFT_RESID_DIPOLE_P95" not in non_bipolar_pct.flags

    # Cutout integration: central crater (r <= 1.5") and saturated optical ring (r = 1.75") masked.
    cand = CandidateRecord(candidate_id="ch24_29_like", ra_deg=10.0, dec_deg=-20.0)
    (tmp_path / "blend.json").write_text(
        json.dumps(
            {
                "excess_flux_mjy": 5.0,
                "calibrated_veto_mode": True,
                "residual_dipole_control_p95": 15.0,
            }
        ),
        encoding="utf-8",
    )
    ix = np.arange(96)[None, :]
    iy = np.arange(96)[:, None]
    noise = (((7 * ix + 13 * iy) % 11) - 5).astype(np.float64)
    # Saturated DECam optical stamp: zero-clipped center + ring peak at 1.75" (6.68 px).
    opt = gaussian_image(47.5, 47.5, 4000.0, background=100.0, side=96, sigma=2.5) + noise
    opt += gaussian_image(54.2, 47.5, 600.0, background=0.0, side=96, sigma=1.1)
    opt[46:50, 46:50] = 0.0
    write_fits_fz(tmp_path / "ls_dr10.fits.fz", np.rint(opt).astype(np.int32))
    # Residual stamp with only a huge central saturation crater inside 1.5".
    resid = noise - gaussian_image(47.5, 47.5, 5000.0, background=0.0, side=96, sigma=1.0)
    write_fits_fz(tmp_path / "ls_dr10_resid.fits.fz", np.rint(resid).astype(np.int32))

    out = HotDogBlendFalsifier().run(cand, tmp_path)
    assert out.passed is True
    assert "SOFT_OPT_PEAK_IN_6AS" not in out.flags
    assert "SOFT_RESID_DIPOLE_P95" not in out.flags
