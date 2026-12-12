"""Offline unit tests for explicit AB-to-Vega and Vega-to-AB photometry conversions."""

from __future__ import annotations

import json
import math

import pytest

from astrav.guardrails.photometry import (
    AB_ZERO_POINT_MJY,
    BAND_AB_MINUS_VEGA,
    ab_minus_vega_offset,
    ab_to_vega,
    convert_magnitude_point,
    flux_mjy_to_mag,
    mag_err_to_flux_err_mjy,
    mag_to_flux_mjy,
    normalize_band_name,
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
