"""Offline unit tests for explicit AB-to-Vega and Vega-to-AB photometry conversions."""

from __future__ import annotations

import json
import math

import pytest

from astrav.guardrails.photometry import (
    AB_ZERO_POINT_MJY,
    BAND_AB_MINUS_VEGA,
    ColorLocusKnot,
    ColorLocusTable,
    ab_minus_vega_offset,
    ab_to_vega,
    convert_magnitude_point,
    default_fgk_color_locus,
    flux_mjy_to_mag,
    interpolate_pecaut_mamajek,
    mag_err_to_flux_err_mjy,
    mag_to_flux_mjy,
    normalize_band_name,
    score_color_locus_excess,
    stellar_bolometric_flux_w_m2,
    vega_to_ab,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("band", sorted(BAND_AB_MINUS_VEGA))
def test_ab_vega_round_trip_all_bands(band: str) -> None:
    mag_vega = 12.345
    mag_ab = vega_to_ab(mag_vega, band)
    assert mag_ab - mag_vega == pytest.approx(BAND_AB_MINUS_VEGA[band], abs=1e-12)
    assert ab_to_vega(mag_ab, band) == pytest.approx(mag_vega, abs=1e-12)


def test_wise_and_gaia_standard_offsets_and_aliases() -> None:
    assert normalize_band_name("w1") == "WISE_W1"
    assert normalize_band_name("unwise-w2") == "WISE_W2"
    assert normalize_band_name("legacy_r") == "DECAM_R"
    assert ab_minus_vega_offset("W1") == pytest.approx(2.699)
    assert ab_minus_vega_offset("W2") == pytest.approx(3.339)
    assert ab_minus_vega_offset("W3") == pytest.approx(5.174)
    assert ab_minus_vega_offset("W4") == pytest.approx(6.620)
    assert ab_minus_vega_offset("G") == pytest.approx(0.1136)


def test_flux_magnitude_conversions_exact_zero_point() -> None:
    assert mag_to_flux_mjy(0.0, "AB") == pytest.approx(AB_ZERO_POINT_MJY, rel=1e-12)
    assert flux_mjy_to_mag(AB_ZERO_POINT_MJY, "AB") == pytest.approx(0.0, abs=1e-12)

    # Round-trip Vega W4 magnitude <-> mJy.
    w4_vega = 8.5
    flux = mag_to_flux_mjy(w4_vega, "Vega", "WISE_W4")
    expected_flux = AB_ZERO_POINT_MJY * 10.0 ** (-0.4 * (w4_vega + 6.620))
    assert flux == pytest.approx(expected_flux, rel=1e-12)
    assert flux_mjy_to_mag(flux, "Vega", "WISE_W4") == pytest.approx(w4_vega, abs=1e-12)


def test_mag_err_to_flux_err_and_convert_magnitude_point() -> None:
    err_mjy = mag_err_to_flux_err_mjy(10.0, 0.1)
    assert err_mjy == pytest.approx(10.0 * math.log(10.0) / 2.5 * 0.1, rel=1e-12)

    res = convert_magnitude_point("WISE_W4", 22.194, 8.0, 0.05, "Vega")
    assert res.mag_vega == pytest.approx(8.0)
    assert res.mag_ab == pytest.approx(8.0 + 6.620)
    assert res.flux_mjy == pytest.approx(mag_to_flux_mjy(8.0, "Vega", "WISE_W4"))
    assert res.flux_err_mjy == pytest.approx(mag_err_to_flux_err_mjy(res.flux_mjy, 0.05))
    json.loads(res.model_dump_json())

    custom = convert_magnitude_point(
        "CUSTOM_MIR", 15.0, 10.0, 0.1, "Vega", offset_ab_minus_vega=5.0
    )
    assert custom.mag_ab == pytest.approx(15.0)


def test_photometry_conversion_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="Unknown photometric band"):
        vega_to_ab(10.0, "NO_SUCH_BAND")
    with pytest.raises(ValueError, match="finite"):
        ab_to_vega(math.nan, "WISE_W1")
    with pytest.raises(ValueError, match="strictly positive"):
        flux_mjy_to_mag(0.0, "AB")
    with pytest.raises(ValueError, match="strictly positive"):
        mag_err_to_flux_err_mjy(1.0, 0.0)


def test_pecaut_mamajek_interpolation_and_solar_bolometric_flux() -> None:
    sun_ref = interpolate_pecaut_mamajek(0.82)
    assert sun_ref.teff_k == pytest.approx(5770.0)
    assert sun_ref.bc_g == pytest.approx(0.07)

    # Sun at 10 pc (G = 4.67, BP-RP = 0.82) -> L_sun / (4 pi (10 pc)^2) = 3.1993e-10 W m^-2.
    f_sun_10pc = stellar_bolometric_flux_w_m2(bp_rp=0.82, g_mag_vega=4.67)
    assert f_sun_10pc == pytest.approx(3.1993e-10, rel=1e-3)

    # Fallback via Ks magnitude + G-Ks offset gives consistent bolometric flux.
    f_sun_ks = stellar_bolometric_flux_w_m2(bp_rp=0.82, ks_mag_vega=4.67 - sun_ref.g_minus_ks)
    assert f_sun_ks == pytest.approx(f_sun_10pc, rel=1e-9)

    # Endpoint clamping stays finite.
    assert interpolate_pecaut_mamajek(-0.5).teff_k == pytest.approx(8100.0)
    assert interpolate_pecaut_mamajek(4.5).teff_k == pytest.approx(3210.0)
    with pytest.raises(ValueError, match="g_mag_vega or ks_mag_vega"):
        stellar_bolometric_flux_w_m2(bp_rp=0.82)


def test_empirical_color_locus_excess_scoring_clean_and_excess() -> None:
    # Build a clean G2V star (BP-RP = 0.82) sitting on the empirical locus.
    ref = interpolate_pecaut_mamajek(0.82)
    bp_mag, rp_mag = 12.41, 11.59
    g_mag = 12.00
    ks_mag = g_mag - ref.g_minus_ks
    w1_mag = ks_mag - ref.ks_minus_w1
    w2_mag = ks_mag - ref.ks_minus_w2
    w3_mag = w1_mag - ref.w1_minus_w3

    def _pt(band: str, wav: float, mag: float, err: float = 0.02) -> dict[str, float | str]:
        conv = convert_magnitude_point(band, wav, mag, err, "Vega")
        return {
            "band": band,
            "wavelength_um": wav,
            "flux_mjy": conv.flux_mjy,
            "flux_err_mjy": conv.flux_err_mjy,
        }

    clean_pts = [
        _pt("GAIA_BP", 0.511, bp_mag),
        _pt("GAIA_G", 0.622, g_mag),
        _pt("GAIA_RP", 0.777, rp_mag),
        _pt("2MASS_KS", 2.159, ks_mag),
        _pt("WISE_W1", 3.368, w1_mag),
        _pt("WISE_W2", 4.618, w2_mag),
        _pt("WISE_W3", 12.082, w3_mag, err=0.05),
    ]
    clean_res = score_color_locus_excess(clean_pts)
    assert clean_res.bp_rp == pytest.approx(0.82, abs=1e-4)
    assert clean_res.ks_w1_excess_mag == pytest.approx(0.0, abs=1e-4)
    assert clean_res.ks_w2_excess_mag == pytest.approx(0.0, abs=1e-4)
    assert clean_res.w1_w3_excess_mag == pytest.approx(0.0, abs=1e-4)
    assert clean_res.has_color_locus_excess is False

    # Add a 0.60 mag W3 excess + 0.25 mag W2 excess -> strong z-scores.
    excess_pts = [
        *clean_pts[:-2],
        _pt("WISE_W2", 4.618, w2_mag - 0.25),
        _pt("WISE_W3", 12.082, w3_mag - 0.60, err=0.05),
    ]
    custom_locus = ColorLocusTable(
        knots=[
            ColorLocusKnot(
                bp_rp=0.50,
                ks_w1_median=0.03,
                ks_w1_sigma=0.03,
                ks_w2_median=0.02,
                ks_w2_sigma=0.03,
                w1_w3_median=0.00,
                w1_w3_sigma=0.06,
            ),
            ColorLocusKnot(
                bp_rp=1.20,
                ks_w1_median=0.06,
                ks_w1_sigma=0.03,
                ks_w2_median=0.03,
                ks_w2_sigma=0.03,
                w1_w3_median=0.01,
                w1_w3_sigma=0.06,
            ),
        ]
    )
    exc_res = score_color_locus_excess(excess_pts, color_locus=custom_locus)
    assert exc_res.has_color_locus_excess is True
    assert exc_res.ks_w2_z is not None and exc_res.ks_w2_z > 5.0
    assert exc_res.w1_w3_z is not None and exc_res.w1_w3_z > 6.0
    assert exc_res.w3_excess_snr is not None and exc_res.w3_excess_snr > 5.0
    assert len(default_fgk_color_locus().knots) >= 10
