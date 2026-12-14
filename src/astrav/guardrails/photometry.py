"""Explicit AB-to-Vega and Vega-to-AB photometry conversion kernels for Plane B.

All conversions use the standard relation ``m_AB = m_Vega + delta_m_AB_minus_Vega``
and the Oke & Gunn (1983) AB zero-point flux density ``3631 Jy = 3.631e6 mJy``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MagSystem = Literal["AB", "Vega"]

AB_ZERO_POINT_MJY = 3.631e6
"""Oke & Gunn (1983) AB zero-point flux density in mJy (3631 Jy)."""

IAU_BOLOMETRIC_ZERO_POINT_W_M2 = 2.518021002e-8
"""IAU 2015 Resolution B2 bolometric zero-point irradiance in W m^-2."""

MAG_TO_FLUX_ERR_FACTOR = math.log(10.0) / 2.5
"""Linear error propagation factor ``ln(10) / 2.5`` from magnitude error to fractional flux."""

FLUX_TO_MAG_ERR_FACTOR = 2.5 / math.log(10.0)
"""Linear error propagation factor ``2.5 / ln(10)`` from fractional flux error to magnitude."""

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


class DwarfPhotosphereRef(BaseModel):
    """Interpolated Pecaut-Mamajek dwarf intrinsic colors and bolometric correction."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    bp_rp: float
    teff_k: float = Field(gt=0.0)
    bc_g: float
    g_minus_ks: float
    ks_minus_w1: float
    ks_minus_w2: float
    w1_minus_w3: float
    w1_minus_w4: float


# Compact main-sequence dwarf table (Pecaut & Mamajek 2013, ApJS 208, 9; v2022.04.16):
# (bp_rp, teff_k, bc_g, g_minus_ks, ks_minus_w1, ks_minus_w2, w1_minus_w3, w1_minus_w4).
PECAUT_MAMAJEK_DWARF_TABLE: tuple[
    tuple[float, float, float, float, float, float, float, float], ...
] = (
    (0.21, 8100.0, 0.06, 0.37, 0.01, 0.01, 0.00, 0.02),
    (0.40, 7200.0, 0.09, 0.72, 0.02, 0.02, 0.00, 0.02),
    (0.59, 6510.0, 0.10, 1.07, 0.03, 0.02, 0.00, 0.02),
    (0.70, 6180.0, 0.09, 1.25, 0.03, 0.02, 0.00, 0.02),
    (0.78, 5930.0, 0.08, 1.38, 0.04, 0.02, 0.00, 0.02),
    (0.82, 5770.0, 0.07, 1.44, 0.04, 0.02, 0.00, 0.02),
    (0.85, 5660.0, 0.05, 1.50, 0.04, 0.02, 0.00, 0.02),
    (0.93, 5490.0, 0.01, 1.63, 0.05, 0.02, 0.00, 0.03),
    (0.98, 5280.0, -0.02, 1.73, 0.05, 0.02, 0.01, 0.03),
    (1.10, 5040.0, -0.08, 1.96, 0.06, 0.02, 0.01, 0.03),
    (1.34, 4620.0, -0.23, 2.38, 0.07, 0.04, 0.02, 0.04),
    (1.45, 4410.0, -0.32, 2.58, 0.08, 0.06, 0.03, 0.05),
    (1.71, 4070.0, -0.54, 2.98, 0.10, 0.11, 0.05, 0.08),
    (1.85, 3850.0, -0.68, 3.22, 0.12, 0.16, 0.08, 0.12),
    (2.22, 3550.0, -1.07, 3.74, 0.16, 0.25, 0.14, 0.20),
    (2.86, 3210.0, -1.78, 4.54, 0.22, 0.40, 0.22, 0.30),
)

DEFAULT_LOCUS_KS_W1_SIGMA = 0.04
DEFAULT_LOCUS_KS_W2_SIGMA = 0.04
DEFAULT_LOCUS_W1_W3_SIGMA = 0.08


def interpolate_pecaut_mamajek(bp_rp: float) -> DwarfPhotosphereRef:
    """Linearly interpolate Pecaut-Mamajek dwarf colors and ``BC_G`` at ``bp_rp`` (clamped)."""
    x = _require_finite(bp_rp, "bp_rp")
    table = PECAUT_MAMAJEK_DWARF_TABLE
    if x <= table[0][0]:
        row = table[0]
        return DwarfPhotosphereRef(
            bp_rp=x,
            teff_k=row[1],
            bc_g=row[2],
            g_minus_ks=row[3],
            ks_minus_w1=row[4],
            ks_minus_w2=row[5],
            w1_minus_w3=row[6],
            w1_minus_w4=row[7],
        )
    if x >= table[-1][0]:
        row = table[-1]
        return DwarfPhotosphereRef(
            bp_rp=x,
            teff_k=row[1],
            bc_g=row[2],
            g_minus_ks=row[3],
            ks_minus_w1=row[4],
            ks_minus_w2=row[5],
            w1_minus_w3=row[6],
            w1_minus_w4=row[7],
        )
    for lo, hi in itertools.pairwise(table):
        if lo[0] <= x <= hi[0]:
            t = (x - lo[0]) / (hi[0] - lo[0])
            vals = [lo[i] + t * (hi[i] - lo[i]) for i in range(1, 8)]
            return DwarfPhotosphereRef(
                bp_rp=x,
                teff_k=vals[0],
                bc_g=vals[1],
                g_minus_ks=vals[2],
                ks_minus_w1=vals[3],
                ks_minus_w2=vals[4],
                w1_minus_w3=vals[5],
                w1_minus_w4=vals[6],
            )
    row = table[-1]
    return DwarfPhotosphereRef(
        bp_rp=x,
        teff_k=row[1],
        bc_g=row[2],
        g_minus_ks=row[3],
        ks_minus_w1=row[4],
        ks_minus_w2=row[5],
        w1_minus_w3=row[6],
        w1_minus_w4=row[7],
    )


def stellar_bolometric_flux_w_m2(
    *,
    bp_rp: float,
    g_mag_vega: float | None = None,
    ks_mag_vega: float | None = None,
) -> float:
    """Return stellar bolometric irradiance ``F_star`` [W m^-2] via Pecaut-Mamajek ``BC_G``."""
    ref = interpolate_pecaut_mamajek(bp_rp)
    if g_mag_vega is not None:
        g_val = _require_finite(g_mag_vega, "g_mag_vega")
    elif ks_mag_vega is not None:
        g_val = _require_finite(ks_mag_vega, "ks_mag_vega") + ref.g_minus_ks
    else:
        msg = "Either g_mag_vega or ks_mag_vega must be supplied."
        raise ValueError(msg)
    m_bol = g_val + ref.bc_g
    flux = IAU_BOLOMETRIC_ZERO_POINT_W_M2 * (10.0 ** (-0.4 * m_bol))
    if not math.isfinite(flux) or flux <= 0.0:
        msg = f"Invalid stellar bolometric flux for m_bol={m_bol!r}."
        raise ValueError(msg)
    return float(flux)


class ColorLocusKnot(BaseModel):
    """One empirical control-locus knot indexed by Gaia ``BP - RP`` color."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    bp_rp: float = Field(ge=-1.0, le=6.0)
    ks_w1_median: float
    ks_w1_sigma: float = Field(gt=0.0)
    ks_w2_median: float
    ks_w2_sigma: float = Field(gt=0.0)
    w1_w3_median: float
    w1_w3_sigma: float = Field(gt=0.0)


class ColorLocusTable(BaseModel):
    """Frozen empirical control color-locus reference table vs ``BP - RP``."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    knots: list[ColorLocusKnot] = Field(min_length=2, max_length=256)

    @model_validator(mode="after")
    def _validate_increasing_bp_rp(self) -> ColorLocusTable:
        for lo, hi in itertools.pairwise(self.knots):
            if hi.bp_rp <= lo.bp_rp:
                msg = "color_locus knots must have strictly increasing bp_rp values."
                raise ValueError(msg)
        return self

    def interpolate(self, bp_rp: float) -> ColorLocusKnot:
        """Linearly interpolate median colors and scatters at ``bp_rp`` (clamped at ends)."""
        x = _require_finite(bp_rp, "bp_rp")
        if x <= self.knots[0].bp_rp:
            k = self.knots[0]
            return k.model_copy(update={"bp_rp": x})
        if x >= self.knots[-1].bp_rp:
            k = self.knots[-1]
            return k.model_copy(update={"bp_rp": x})
        for lo, hi in itertools.pairwise(self.knots):
            if lo.bp_rp <= x <= hi.bp_rp:
                t = (x - lo.bp_rp) / (hi.bp_rp - lo.bp_rp)
                return ColorLocusKnot(
                    bp_rp=x,
                    ks_w1_median=lo.ks_w1_median + t * (hi.ks_w1_median - lo.ks_w1_median),
                    ks_w1_sigma=lo.ks_w1_sigma + t * (hi.ks_w1_sigma - lo.ks_w1_sigma),
                    ks_w2_median=lo.ks_w2_median + t * (hi.ks_w2_median - lo.ks_w2_median),
                    ks_w2_sigma=lo.ks_w2_sigma + t * (hi.ks_w2_sigma - lo.ks_w2_sigma),
                    w1_w3_median=lo.w1_w3_median + t * (hi.w1_w3_median - lo.w1_w3_median),
                    w1_w3_sigma=lo.w1_w3_sigma + t * (hi.w1_w3_sigma - lo.w1_w3_sigma),
                )
        return self.knots[-1].model_copy(update={"bp_rp": x})


def default_fgk_color_locus() -> ColorLocusTable:
    """Return the embedded Pecaut-Mamajek main-sequence fallback color locus."""
    return ColorLocusTable(
        knots=[
            ColorLocusKnot(
                bp_rp=row[0],
                ks_w1_median=row[4],
                ks_w1_sigma=DEFAULT_LOCUS_KS_W1_SIGMA,
                ks_w2_median=row[5],
                ks_w2_sigma=DEFAULT_LOCUS_KS_W2_SIGMA,
                w1_w3_median=row[6],
                w1_w3_sigma=DEFAULT_LOCUS_W1_W3_SIGMA,
            )
            for row in PECAUT_MAMAJEK_DWARF_TABLE
        ]
    )


class ColorLocusExcessResult(BaseModel):
    """Empirical color-locus excess magnitudes, z-scores, and photospheric flux predictions."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    bp_rp: float | None = None
    ks_w1_excess_mag: float | None = None
    ks_w1_z: float | None = None
    ks_w2_excess_mag: float | None = None
    ks_w2_z: float | None = None
    w1_w3_excess_mag: float | None = None
    w1_w3_z: float | None = None
    max_excess_z: float | None = None
    has_color_locus_excess: bool = False
    w3_excess_mjy: float | None = None
    w3_excess_snr: float | None = None
    w4_excess_mjy: float | None = None
    w4_excess_snr: float | None = None
    phot_expected_flux_mjy: dict[str, float] = Field(default_factory=dict)


def _extract_vega_mags_from_points(
    points: Sequence[Any],
) -> dict[str, tuple[float, float, float, float]]:
    """Return ``{canonical_band: (mag_vega, mag_err, flux_mjy, flux_err_mjy)}``."""
    out: dict[str, tuple[float, float, float, float]] = {}
    for pt in points:
        if isinstance(pt, Mapping):
            band_raw = pt.get("band")
            flux_raw = pt.get("flux_mjy")
            err_raw = pt.get("flux_err_mjy")
        else:
            band_raw = getattr(pt, "band", None)
            flux_raw = getattr(pt, "flux_mjy", None)
            err_raw = getattr(pt, "flux_err_mjy", None)
        if not isinstance(band_raw, str):
            continue
        if not isinstance(flux_raw, int | float) or not isinstance(err_raw, int | float):
            continue
        flux = float(flux_raw)
        err = float(err_raw)
        if not (math.isfinite(flux) and flux > 0.0 and math.isfinite(err) and err > 0.0):
            continue
        canonical = normalize_band_name(band_raw)
        if canonical not in BAND_AB_MINUS_VEGA:
            continue
        mag_vega = flux_mjy_to_mag(flux, "Vega", canonical)
        mag_err = FLUX_TO_MAG_ERR_FACTOR * (err / flux)
        out[canonical] = (mag_vega, mag_err, flux, err)
    return out


def score_color_locus_excess(
    points: Sequence[Any],
    *,
    bp_rp: float | None = None,
    color_locus: ColorLocusTable | None = None,
    excess_z_threshold: float = 3.0,
) -> ColorLocusExcessResult:
    """Score empirical ``Ks - W1``, ``Ks - W2``, and ``W1 - W3`` excess vs ``BP - RP``."""
    mags = _extract_vega_mags_from_points(points)
    resolved_bp_rp: float | None = None
    if bp_rp is not None:
        resolved_bp_rp = _require_finite(bp_rp, "bp_rp")
    elif "GAIA_BP" in mags and "GAIA_RP" in mags:
        resolved_bp_rp = mags["GAIA_BP"][0] - mags["GAIA_RP"][0]

    if resolved_bp_rp is None:
        return ColorLocusExcessResult()

    table = color_locus if color_locus is not None else default_fgk_color_locus()
    knot = table.interpolate(resolved_bp_rp)
    pm_ref = interpolate_pecaut_mamajek(resolved_bp_rp)

    def _pair_score(
        band_a: str,
        band_b: str,
        expected: float,
        locus_sigma: float,
    ) -> tuple[float | None, float | None]:
        if band_a not in mags or band_b not in mags:
            return None, None
        obs_color = mags[band_a][0] - mags[band_b][0]
        excess = obs_color - expected
        color_err = math.hypot(mags[band_a][1], mags[band_b][1])
        sigma = math.hypot(locus_sigma, color_err)
        return excess, excess / sigma

    ks_w1_exc, ks_w1_z = _pair_score("2MASS_KS", "WISE_W1", knot.ks_w1_median, knot.ks_w1_sigma)
    ks_w2_exc, ks_w2_z = _pair_score("2MASS_KS", "WISE_W2", knot.ks_w2_median, knot.ks_w2_sigma)
    w1_w3_exc, w1_w3_z = _pair_score("WISE_W1", "WISE_W3", knot.w1_w3_median, knot.w1_w3_sigma)

    z_vals = [z for z in (ks_w1_z, ks_w2_z, w1_w3_z) if z is not None]
    max_z = max(z_vals) if z_vals else None

    # Calibrated photospheric expected IR fluxes anchored to Ks (or G via G - Ks, or W1).
    ks_anchor: float | None = None
    if "2MASS_KS" in mags:
        ks_anchor = mags["2MASS_KS"][0]
    elif "GAIA_G" in mags:
        ks_anchor = mags["GAIA_G"][0] - pm_ref.g_minus_ks

    phot_expected: dict[str, float] = {}
    if ks_anchor is not None:
        w1_phot_mag = ks_anchor - knot.ks_w1_median
        w2_phot_mag = ks_anchor - knot.ks_w2_median
        w3_phot_mag = w1_phot_mag - knot.w1_w3_median
        w4_phot_mag = w1_phot_mag - pm_ref.w1_minus_w4
        phot_expected["WISE_W1"] = mag_to_flux_mjy(w1_phot_mag, "Vega", "WISE_W1")
        phot_expected["WISE_W2"] = mag_to_flux_mjy(w2_phot_mag, "Vega", "WISE_W2")
        phot_expected["WISE_W3"] = mag_to_flux_mjy(w3_phot_mag, "Vega", "WISE_W3")
        phot_expected["WISE_W4"] = mag_to_flux_mjy(w4_phot_mag, "Vega", "WISE_W4")
    elif "WISE_W1" in mags:
        w1_obs_mag = mags["WISE_W1"][0]
        phot_expected["WISE_W3"] = mag_to_flux_mjy(
            w1_obs_mag - knot.w1_w3_median, "Vega", "WISE_W3"
        )
        phot_expected["WISE_W4"] = mag_to_flux_mjy(
            w1_obs_mag - pm_ref.w1_minus_w4, "Vega", "WISE_W4"
        )

    def _band_excess(band: str, locus_sigma: float) -> tuple[float | None, float | None]:
        if band not in mags or band not in phot_expected:
            return None, None
        _, _, obs_f, obs_err = mags[band]
        phot_f = phot_expected[band]
        exc_f = obs_f - phot_f
        phot_err = phot_f * MAG_TO_FLUX_ERR_FACTOR * locus_sigma
        tot_err = math.hypot(obs_err, phot_err)
        return exc_f, (exc_f / tot_err if tot_err > 0.0 else 0.0)

    w3_exc_mjy, w3_exc_snr = _band_excess("WISE_W3", knot.w1_w3_sigma)
    w4_exc_mjy, w4_exc_snr = _band_excess("WISE_W4", knot.w1_w3_sigma)

    return ColorLocusExcessResult(
        bp_rp=resolved_bp_rp,
        ks_w1_excess_mag=ks_w1_exc,
        ks_w1_z=ks_w1_z,
        ks_w2_excess_mag=ks_w2_exc,
        ks_w2_z=ks_w2_z,
        w1_w3_excess_mag=w1_w3_exc,
        w1_w3_z=w1_w3_z,
        max_excess_z=max_z,
        has_color_locus_excess=(max_z is not None and max_z >= excess_z_threshold),
        w3_excess_mjy=w3_exc_mjy,
        w3_excess_snr=w3_exc_snr,
        w4_excess_mjy=w4_exc_mjy,
        w4_excess_snr=w4_exc_snr,
        phot_expected_flux_mjy=phot_expected,
    )


__all__ = [
    "AB_ZERO_POINT_MJY",
    "BAND_AB_MINUS_VEGA",
    "DEFAULT_LOCUS_KS_W1_SIGMA",
    "DEFAULT_LOCUS_KS_W2_SIGMA",
    "DEFAULT_LOCUS_W1_W3_SIGMA",
    "FLUX_TO_MAG_ERR_FACTOR",
    "IAU_BOLOMETRIC_ZERO_POINT_W_M2",
    "MAG_TO_FLUX_ERR_FACTOR",
    "PECAUT_MAMAJEK_DWARF_TABLE",
    "ColorLocusExcessResult",
    "ColorLocusKnot",
    "ColorLocusTable",
    "DwarfPhotosphereRef",
    "MagSystem",
    "PhotometryConversionResult",
    "ab_minus_vega_offset",
    "ab_to_vega",
    "convert_magnitude_point",
    "default_fgk_color_locus",
    "flux_mjy_to_mag",
    "interpolate_pecaut_mamajek",
    "mag_err_to_flux_err_mjy",
    "mag_to_flux_mjy",
    "normalize_band_name",
    "score_color_locus_excess",
    "stellar_bolometric_flux_w_m2",
    "vega_to_ab",
]
