"""Explicit AB-to-Vega and Vega-to-AB photometry conversion kernels for Plane B.

All conversions use the standard relation ``m_AB = m_Vega + delta_m_AB_minus_Vega``
and the Oke & Gunn (1983) AB zero-point flux density ``3631 Jy = 3.631e6 mJy``.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MagSystem = Literal["AB", "Vega"]

AB_ZERO_POINT_MJY = 3.631e6
"""Oke & Gunn (1983) AB zero-point flux density in mJy (3631 Jy)."""

MAG_TO_FLUX_ERR_FACTOR = math.log(10.0) / 2.5
"""Linear error propagation factor ``ln(10) / 2.5`` from magnitude error to fractional flux."""

# Standard literature offsets: delta_m = m_AB - m_Vega.
BAND_AB_MINUS_VEGA: dict[str, float] = {
    # Gaia DR3/DR4 (Riello et al. 2021, A&A 649, A3, Table 3)
    "GAIA_G": 0.1136,
    "GAIA_BP": 0.0155,
    "GAIA_RP": 0.3561,
    # 2MASS (Blanton & Roweis 2007)
    "2MASS_J": 0.91,
    "2MASS_H": 1.39,
    "2MASS_KS": 1.85,
    # WISE / AllWISE / unWISE / NEOWISE (Jarrett et al. 2011; AllWISE Explanatory Supplement)
    "WISE_W1": 2.699,
    "WISE_W2": 3.339,
    "WISE_W3": 5.174,
    "WISE_W4": 6.620,
    # UKIDSS (Hewett et al. 2006)
    "UKIDSS_Y": 0.634,
    "UKIDSS_J": 0.938,
    "UKIDSS_H": 1.379,
    "UKIDSS_K": 1.900,
    # VISTA / VHS (Gonzalez-Fernandez et al. 2018)
    "VHS_Y": 0.618,
    "VHS_J": 0.916,
    "VHS_H": 1.366,
    "VHS_KS": 1.827,
    # SDSS (Blanton & Roweis 2007)
    "SDSS_U": 0.91,
    "SDSS_G": -0.08,
    "SDSS_R": 0.16,
    "SDSS_I": 0.37,
    "SDSS_Z": 0.54,
    # Legacy Surveys DECam (AB native, standard Vega offsets)
    "DECAM_G": -0.09,
    "DECAM_R": 0.15,
    "DECAM_I": 0.38,
    "DECAM_Z": 0.52,
    # Pan-STARRS1 (Tonry et al. 2012)
    "PS1_G": -0.09,
    "PS1_R": 0.16,
    "PS1_I": 0.37,
    "PS1_Z": 0.54,
    "PS1_Y": 0.63,
    # Euclid VIS / NISP (AB native; Hewett-consistent NIR offsets for Vega conversion)
    "EUCLID_IE": 0.0,
    "EUCLID_YE": 0.634,
    "EUCLID_JE": 0.938,
    "EUCLID_HE": 1.379,
}

_BAND_ALIASES: dict[str, str] = {
    "G": "GAIA_G",
    "BP": "GAIA_BP",
    "RP": "GAIA_RP",
    "J": "2MASS_J",
    "H": "2MASS_H",
    "K": "2MASS_KS",
    "KS": "2MASS_KS",
    "W1": "WISE_W1",
    "W2": "WISE_W2",
    "W3": "WISE_W3",
    "W4": "WISE_W4",
    "UNWISE_W1": "WISE_W1",
    "UNWISE_W2": "WISE_W2",
    "NEOWISE_W1": "WISE_W1",
    "NEOWISE_W2": "WISE_W2",
    "ALLWISE_W1": "WISE_W1",
    "ALLWISE_W2": "WISE_W2",
    "ALLWISE_W3": "WISE_W3",
    "ALLWISE_W4": "WISE_W4",
    "LEGACY_G": "DECAM_G",
    "LEGACY_R": "DECAM_R",
    "LEGACY_I": "DECAM_I",
    "LEGACY_Z": "DECAM_Z",
    "EUCLID_VIS": "EUCLID_IE",
}


class PhotometryConversionResult(BaseModel):
    """Deterministic magnitude and flux density conversion result."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    band: str = Field(min_length=1, max_length=32)
    canonical_band: str = Field(min_length=1, max_length=32)
    wavelength_um: float = Field(gt=0.1, le=1000.0)
    input_system: MagSystem
    ab_minus_vega_offset: float
    mag_ab: float
    mag_vega: float
    flux_mjy: float = Field(gt=0.0)
    flux_err_mjy: float = Field(gt=0.0)


def _require_finite(value: float, name: str) -> float:
    num = float(value)
    if not math.isfinite(num):
        msg = f"{name} must be finite, got {value!r}."
        raise ValueError(msg)
    return num


def normalize_band_name(band: str) -> str:
    """Normalize a band label into its canonical table key."""
    key = band.strip().upper().replace("-", "_").replace(" ", "_")
    return _BAND_ALIASES.get(key, key)


def ab_minus_vega_offset(
    band: str | None = None,
    *,
    offset_ab_minus_vega: float | None = None,
) -> float:
    """Return ``delta_m = m_AB - m_Vega`` for ``band`` or an explicit override."""
    if offset_ab_minus_vega is not None:
        return _require_finite(offset_ab_minus_vega, "offset_ab_minus_vega")
    if band is None:
        msg = "Either band or offset_ab_minus_vega must be supplied."
        raise ValueError(msg)
    canonical = normalize_band_name(band)
    if canonical not in BAND_AB_MINUS_VEGA:
        msg = f"Unknown photometric band for AB/Vega conversion: {band!r}."
        raise ValueError(msg)
    return BAND_AB_MINUS_VEGA[canonical]


def vega_to_ab(
    mag_vega: float,
    band: str | None = None,
    *,
    offset_ab_minus_vega: float | None = None,
) -> float:
    """Convert a Vega magnitude to an AB magnitude: ``m_AB = m_Vega + delta_m``."""
    val = _require_finite(mag_vega, "mag_vega")
    offset = ab_minus_vega_offset(band, offset_ab_minus_vega=offset_ab_minus_vega)
    return val + offset


def ab_to_vega(
    mag_ab: float,
    band: str | None = None,
    *,
    offset_ab_minus_vega: float | None = None,
) -> float:
    """Convert an AB magnitude to a Vega magnitude: ``m_Vega = m_AB - delta_m``."""
    val = _require_finite(mag_ab, "mag_ab")
    offset = ab_minus_vega_offset(band, offset_ab_minus_vega=offset_ab_minus_vega)
    return val - offset


def mag_to_flux_mjy(
    mag: float,
    mag_system: MagSystem,
    band: str | None = None,
    *,
    offset_ab_minus_vega: float | None = None,
) -> float:
    """Convert an AB or Vega magnitude to flux density in mJy."""
    val = _require_finite(mag, "mag")
    mag_ab = (
        val
        if mag_system == "AB"
        else vega_to_ab(val, band=band, offset_ab_minus_vega=offset_ab_minus_vega)
    )
    flux = AB_ZERO_POINT_MJY * (10.0 ** (-0.4 * mag_ab))
    if not math.isfinite(flux) or flux <= 0.0:
        msg = f"Magnitude {mag!r} ({mag_system}) produced invalid flux density {flux!r}."
        raise ValueError(msg)
    return float(flux)


def flux_mjy_to_mag(
    flux_mjy: float,
    mag_system: MagSystem,
    band: str | None = None,
    *,
    offset_ab_minus_vega: float | None = None,
) -> float:
    """Convert a positive flux density in mJy to an AB or Vega magnitude."""
    flux = _require_finite(flux_mjy, "flux_mjy")
    if flux <= 0.0:
        msg = f"flux_mjy must be strictly positive, got {flux!r}."
        raise ValueError(msg)
    mag_ab = -2.5 * math.log10(flux / AB_ZERO_POINT_MJY)
    if mag_system == "AB":
        return float(mag_ab)
    return ab_to_vega(mag_ab, band=band, offset_ab_minus_vega=offset_ab_minus_vega)


def mag_err_to_flux_err_mjy(flux_mjy: float, mag_err: float) -> float:
    """Propagate a magnitude uncertainty to flux density uncertainty in mJy."""
    flux = _require_finite(flux_mjy, "flux_mjy")
    err = _require_finite(mag_err, "mag_err")
    if flux <= 0.0:
        msg = f"flux_mjy must be strictly positive, got {flux!r}."
        raise ValueError(msg)
    if err <= 0.0:
        msg = f"mag_err must be strictly positive, got {err!r}."
        raise ValueError(msg)
    return float(flux * MAG_TO_FLUX_ERR_FACTOR * err)


def convert_magnitude_point(
    band: str,
    wavelength_um: float,
    mag: float,
    mag_err: float,
    mag_system: MagSystem,
    *,
    offset_ab_minus_vega: float | None = None,
) -> PhotometryConversionResult:
    """Convert a single magnitude measurement into canonical AB, Vega, and mJy values."""
    canonical = normalize_band_name(band)
    offset = (
        ab_minus_vega_offset(band, offset_ab_minus_vega=offset_ab_minus_vega)
        if (
            mag_system == "Vega"
            or offset_ab_minus_vega is not None
            or canonical in BAND_AB_MINUS_VEGA
        )
        else 0.0
    )
    mag_val = _require_finite(mag, "mag")
    mag_ab = mag_val if mag_system == "AB" else mag_val + offset
    mag_vega = mag_ab - offset
    flux = mag_to_flux_mjy(mag_ab, "AB")
    flux_err = mag_err_to_flux_err_mjy(flux, mag_err)
    return PhotometryConversionResult(
        band=band,
        canonical_band=canonical,
        wavelength_um=_require_finite(wavelength_um, "wavelength_um"),
        input_system=mag_system,
        ab_minus_vega_offset=offset,
        mag_ab=mag_ab,
        mag_vega=mag_vega,
        flux_mjy=flux,
        flux_err_mjy=flux_err,
    )


__all__ = [
    "AB_ZERO_POINT_MJY",
    "BAND_AB_MINUS_VEGA",
    "MAG_TO_FLUX_ERR_FACTOR",
    "MagSystem",
    "PhotometryConversionResult",
    "ab_minus_vega_offset",
    "ab_to_vega",
    "convert_magnitude_point",
    "flux_mjy_to_mag",
    "mag_err_to_flux_err_mjy",
    "mag_to_flux_mjy",
    "normalize_band_name",
    "vega_to_ab",
]
