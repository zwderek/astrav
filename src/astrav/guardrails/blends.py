"""HotDOG / crowded-field blend prior falsifier and deterministic auto-veto rules.

A mid-infrared excess seen in a large WISE beam can come from an unrelated background
source (for example a Hot Dust-Obscured Galaxy) inside the beam. This falsifier computes:

1. Beam-level Poisson blend probability ``p_chance = 1 - exp(-N(>S) * pi * (FWHM / 2)^2)``.
2. Sub-arcsec Hot DOG chance-alignment prior ``P_blend(theta < theta_PSF)`` when
   ``deblending_resolution_arcsec`` is provided, emitting ``PSF_BACKGROUND_BLEND_CEILING``
   when it exceeds ``psf_blend_ceiling_threshold``.
3. Deterministic auto-veto flags ``AUTO_MIMIC_WISE_ARTIFACT``,
   ``AUTO_MIMIC_OPTICAL_BLEND``, and ``AUTO_MIMIC_RADIO_AGN`` when optional survey
   quality/residual/radio inputs trigger them.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from astrav.core.schemas import CandidateRecord, FalsifierOutput
from astrav.core.tools import ToolSpec
from astrav.guardrails import BLEND_FILE
from astrav.guardrails.cutouts import (
    DEFAULT_OPTICAL_MIN_FLUX_RATIO,
    DEFAULT_OPTICAL_OUTER_RADIUS_ARCSEC,
    DEFAULT_RESIDUAL_SEARCH_RADIUS_PX,
    band_name,
    compute_cutout_metrics,
    detect_off_source_residuals,
    detect_optical_secondary_peaks,
    find_cutouts,
    infer_pixel_scale_arcsec,
    is_radio_band,
    load_cutout,
    measure_residual_dipole,
)

ARCSEC2_PER_DEG2 = 3600.0**2
DEFAULT_HOTDOG_N_REF_PER_DEG2 = 1000.0
DEFAULT_HOTDOG_S_REF_MJY = 1.0
DEFAULT_HOTDOG_COUNT_SLOPE = 1.5
_HARD_WISE_CC_CODES = frozenset({"D", "P", "H", "O"})
_WISE_UNDETECTED_QUAL = frozenset({"U", "X"})
UNWISE_HARD_SHIFT_ARCSEC = 0.15
UNWISE_HARD_SHIFT_SIGMA = 3.0
UNWISE_SOFT_SHIFT_ARCSEC = 0.10
UNWISE_SOFT_SHIFT_SIGMA = 2.0
OPTICALLY_THICK_DISK_L_IR_THRESHOLD = 0.10
RADIO_ON_SOURCE_RADIUS_ARCSEC = 5.0
RADIO_OFFSET_OUTER_RADIUS_ARCSEC = 12.0
WISE_BAND_FWHM_ARCSEC: dict[str, float] = {
    "W1": 6.1,
    "W2": 6.4,
    "W3": 6.5,
    "W4": 12.0,
}
_WISE_BAND_TOKENS: tuple[str, ...] = (
    "wise",
    "unwise",
    "allwise",
    "neowise",
    "w1",
    "w2",
    "w3",
    "w4",
)
SIMBAD_ACTIVE_OTYPES: frozenset[str] = frozenset(
    {
        "AE*",
        "AGB*",
        "AGN",
        "BE*",
        "BLAZAR",
        "BLL",
        "BY*",
        "C*",
        "CV*",
        "EB*",
        "EB?",
        "EM*",
        "EMLINE*",
        "ER*",
        "FL*",
        "HAEBE",
        "HII",
        "LP*",
        "MIRA",
        "NOVA",
        "OH*",
        "OR*",
        "PA*",
        "PN",
        "PR*",
        "PR?",
        "QSO",
        "RGB*",
        "ROTV*",
        "RS*",
        "S*",
        "SB*",
        "SY1",
        "SY2",
        "TT*",
        "TT?",
        "WD*",
        "Y*?",
        "Y*O",
        "YSO",
    }
)

SIMBAD_YSO_EMISSION_OTYPES: frozenset[str] = frozenset(
    {
        "AE*",
        "EM*",
        "EMLINE*",
        "HAEBE",
        "OR*",
        "PR*",
        "PR?",
        "TT*",
        "TT?",
        "Y*?",
        "Y*O",
        "YSO",
    }
)


_EB_CLASS_TOKENS: frozenset[str] = frozenset({"EB", "EA", "EW", "ECL", "ECLIPSING_BINARY"})


def _is_eb_class(label: str | None) -> bool:
    if not label:
        return False
    norm = label.strip().upper().replace(" ", "_")
    return norm in _EB_CLASS_TOKENS


class ResidualDipoleGBin(BaseModel):
    """Frozen G-magnitude bin 95th-percentile threshold for residual dipole scoring."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    g_min: float = Field(ge=-5.0, le=30.0)
    g_max: float = Field(ge=-5.0, le=30.0)
    p95_peak_snr: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _check_range(self) -> ResidualDipoleGBin:
        if self.g_max <= self.g_min:
            msg = "g_max must exceed g_min."
            raise ValueError(msg)
        return self


class BlendInput(BaseModel):
    """Tool input for ``hotdog_blend_prior`` (backward-compatible with ``smoke_3star``)."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    candidate_id: str = Field(min_length=1)
    excess_flux_mjy: float = Field(ge=1.0e-6, le=1.0e7)
    beam_fwhm_arcsec: float = Field(default=12.0, gt=0.0, le=120.0)
    n_ref_per_deg2: float = Field(default=DEFAULT_HOTDOG_N_REF_PER_DEG2, gt=0.0, le=1.0e8)
    s_ref_mjy: float = Field(default=DEFAULT_HOTDOG_S_REF_MJY, ge=1.0e-6, le=1.0e7)
    count_slope: float = Field(default=DEFAULT_HOTDOG_COUNT_SLOPE, gt=0.0, le=5.0)
    centroid_offset_arcsec: float = Field(default=0.0, ge=0.0, le=600.0)
    astrometric_sigma_arcsec: float = Field(default=1.0, gt=0.0, le=60.0)
    n_gaia_neighbors: int = Field(default=0, ge=0)
    n_secondary_peaks: int = Field(default=0, ge=0)
    p_chance_threshold: float = Field(default=0.01, gt=0.0, lt=1.0)
    offset_sigma_threshold: float = Field(default=3.0, gt=0.0)
    has_measured_excess: bool = Field(default=True)

    # Optional sub-arcsec Hot DOG PSF blend prior inputs.
    deblending_resolution_arcsec: float | None = Field(default=None, gt=0.0, le=60.0)
    hotdog_n_ref_per_deg2: float = Field(default=DEFAULT_HOTDOG_N_REF_PER_DEG2, gt=0.0, le=1.0e8)
    hotdog_s_ref_mjy: float = Field(default=DEFAULT_HOTDOG_S_REF_MJY, ge=1.0e-6, le=1.0e7)
    hotdog_count_slope: float = Field(default=DEFAULT_HOTDOG_COUNT_SLOPE, gt=0.0, le=5.0)
    psf_blend_ceiling_threshold: float = Field(default=0.01, gt=0.0, lt=1.0)

    # Optional WISE artifact auto-veto inputs.
    wise_cc_flags: str | None = Field(default=None, min_length=4, max_length=4)
    wise_ext_flg: int | None = Field(default=None, ge=0, le=5)
    wise_moon_lev: str | None = Field(default=None, min_length=4, max_length=4)
    wise_w4_cirrus_var: float | None = Field(default=None, ge=0.0)
    wise_cirrus_var_threshold: float = Field(default=5.0, gt=0.0)
    wise_artifact_detected: bool | None = None

    # Optional optical/Gaia/residual blend auto-veto inputs.
    optical_residual_n_sources: int | None = Field(default=None, ge=0)
    optical_residual_peak_snr: float | None = Field(default=None, ge=0.0)
    optical_residual_snr_threshold: float = Field(default=5.0, gt=0.0)
    gaia_ruwe: float | None = Field(default=None, ge=0.0)
    gaia_ipd_frac_multi_peak: float | None = Field(default=None, ge=0.0, le=100.0)
    gaia_nss_two_body_orbit: bool | None = None
    gaia_neighbor_3arcsec_flux_ratio: float | None = Field(default=None, ge=0.0)
    gaia_neighbor_10arcsec_flux_ratio: float | None = Field(default=None, ge=0.0)
    optical_blend_detected: bool | None = None

    # Optional radio AGN auto-veto inputs.
    radio_peak_snr: float | None = Field(default=None, ge=0.0)
    radio_peak_offset_arcsec: float | None = Field(default=None, ge=0.0)
    radio_peak_snr_5arcsec: float | None = Field(default=None, ge=0.0)
    radio_snr_threshold: float = Field(default=5.0, gt=0.0)
    radio_flux_mjy: float | None = Field(default=None, ge=0.0)
    radio_flux_threshold_mjy: float = Field(default=1.0, gt=0.0)
    radio_agn_detected: bool | None = None

    # Optional chromatic unWISE W1->W2 centroid-shift and mid-IR color inputs.
    unwise_w1_offset_arcsec: float | None = Field(default=None, ge=0.0)
    unwise_w2_offset_arcsec: float | None = Field(default=None, ge=0.0)
    unwise_w2_minus_w1_arcsec: float | None = Field(default=None, ge=0.0)
    unwise_w2_minus_w1_sigma: float | None = Field(default=None, ge=0.0)
    w3_minus_w4_mag: float | None = None

    # Optional X-ray and Class II YSO / optically thick disk inputs.
    xray_detected: bool | None = None
    xray_det_like: float | None = Field(default=None, ge=0.0)
    xray_lum_erg_s: float | None = Field(default=None, ge=0.0)
    excess_l_ir_over_l_star: float | None = Field(default=None, ge=0.0)

    # Optional calibrated hard-vs-soft veto mode inputs (default False preserves smoke_3star).
    calibrated_veto_mode: bool = Field(default=False)
    excess_flux_err_mjy: float | None = Field(default=None, gt=0.0)
    excess_snr: float | None = None
    excess_band: Literal["W1", "W2", "W3", "W4"] | None = None
    w3_excess_snr: float | None = None
    wise_ph_qual: str | None = Field(default=None, min_length=4, max_length=4)
    gaia_g_mag: float | None = Field(default=None, ge=-5.0, le=30.0)
    gaia_nss_acceleration_astro: bool | None = None
    gaia_vari_rotation_modulation: bool | None = None
    gaia_vari_eclipsing_binary: bool | None = None
    gaia_phot_variable_best_class: str | None = Field(default=None, max_length=64)
    gaia_phot_variable_score: float | None = Field(default=None, ge=0.0, le=1.0)
    varwise_is_eb: bool | None = None
    euclid_mer_neighbor_within_1p5arcsec: bool | None = None
    simbad_otype: str | None = Field(default=None, max_length=64)
    simbad_active_otype: bool | None = None
    sed_excess_required: bool | None = None
    sed_mimic_binary: bool | None = None
    sed_mimic_binary_delta_bic: float | None = None
    sed_mimic_hotdog: bool | None = None
    sed_mimic_hotdog_delta_bic: float | None = None
    optical_pixel_scale_arcsec: float | None = Field(default=None, gt=0.0, le=30.0)
    residual_pixel_scale_arcsec: float | None = Field(default=None, gt=0.0, le=30.0)
    optical_secondary_peaks_in_6as: int | None = Field(default=None, ge=0)
    optical_secondary_max_flux_ratio: float | None = Field(default=None, ge=0.0)
    optical_secondary_min_offset_arcsec: float | None = Field(default=None, ge=0.0)
    residual_dipole_ratio: float | None = Field(default=None, ge=0.0)
    residual_peak_amplitude: float | None = Field(default=None, ge=0.0)
    residual_peak_snr: float | None = Field(default=None, ge=0.0)
    residual_is_bipolar_dipole: bool | None = None
    residual_dipole_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    residual_dipole_control_p95: float | None = Field(default=None, gt=0.0)
    residual_dipole_g_bins: list[ResidualDipoleGBin] | None = None
    control_percentiles: dict[str, float] | None = None


def expected_contaminants(inp: BlendInput) -> float:
    """Return the expected number of unrelated sources brighter than the excess in the beam."""
    density = inp.n_ref_per_deg2 * (inp.excess_flux_mjy / inp.s_ref_mjy) ** (-inp.count_slope)
    beam_area_deg2 = math.pi * (inp.beam_fwhm_arcsec / 2.0) ** 2 / ARCSEC2_PER_DEG2
    return density * beam_area_deg2


def hotdog_psf_blend_probability(
    excess_flux_mjy: float,
    theta_psf_arcsec: float,
    *,
    n_ref_per_deg2: float = DEFAULT_HOTDOG_N_REF_PER_DEG2,
    s_ref_mjy: float = DEFAULT_HOTDOG_S_REF_MJY,
    count_slope: float = DEFAULT_HOTDOG_COUNT_SLOPE,
) -> float:
    """Return Poisson chance-alignment prior ``P_blend(theta < theta_PSF)``."""
    if not (math.isfinite(excess_flux_mjy) and excess_flux_mjy > 0.0):
        msg = f"excess_flux_mjy must be finite and > 0, got {excess_flux_mjy!r}"
        raise ValueError(msg)
    if not (math.isfinite(theta_psf_arcsec) and theta_psf_arcsec > 0.0):
        msg = f"theta_psf_arcsec must be finite and > 0, got {theta_psf_arcsec!r}"
        raise ValueError(msg)
    density = n_ref_per_deg2 * (excess_flux_mjy / s_ref_mjy) ** (-count_slope)
    psf_area_deg2 = math.pi * (theta_psf_arcsec**2) / ARCSEC2_PER_DEG2
    mu_psf = density * psf_area_deg2
    return float(-math.expm1(-mu_psf))


def _triggers_wise_artifact(inp: BlendInput) -> bool:
    if inp.wise_artifact_detected is True:
        return True
    if inp.wise_cc_flags is not None:
        cc = inp.wise_cc_flags
        if cc[2] != "0" or cc[3] != "0" or any(ch in _HARD_WISE_CC_CODES for ch in cc):
            return True
    if inp.wise_ext_flg is not None and inp.wise_ext_flg >= 2:
        return True
    if inp.wise_moon_lev is not None:
        w3_w4_moon = inp.wise_moon_lev[2:4]
        if any(ch.isdigit() and int(ch) >= 5 for ch in w3_w4_moon):
            return True
    return (
        inp.wise_w4_cirrus_var is not None
        and inp.wise_w4_cirrus_var >= inp.wise_cirrus_var_threshold
    )


def _triggers_optical_blend(inp: BlendInput) -> bool:
    if inp.optical_blend_detected is True:
        return True
    if inp.optical_residual_n_sources is not None and inp.optical_residual_n_sources >= 1:
        return True
    if (
        inp.optical_residual_peak_snr is not None
        and inp.optical_residual_peak_snr >= inp.optical_residual_snr_threshold
    ):
        return True
    if (
        inp.gaia_neighbor_3arcsec_flux_ratio is not None
        and inp.gaia_neighbor_3arcsec_flux_ratio >= 0.05
    ):
        return True
    if (
        inp.gaia_neighbor_10arcsec_flux_ratio is not None
        and inp.gaia_neighbor_10arcsec_flux_ratio >= 0.10
    ):
        return True
    if inp.gaia_ipd_frac_multi_peak is not None and inp.gaia_ipd_frac_multi_peak >= 10.0:
        return True
    if inp.gaia_ruwe is not None:
        if inp.gaia_ruwe >= 2.5:
            return True
        if inp.gaia_ruwe >= 1.4 and (
            (inp.gaia_ipd_frac_multi_peak is not None and inp.gaia_ipd_frac_multi_peak >= 2.0)
            or inp.gaia_nss_two_body_orbit is True
        ):
            return True
    return False


def _triggers_radio_agn(inp: BlendInput) -> bool:
    if inp.radio_agn_detected is True:
        return True
    if inp.radio_peak_snr is not None and inp.radio_peak_snr >= inp.radio_snr_threshold:
        return True
    return (
        inp.radio_peak_snr is None
        and inp.radio_flux_mjy is not None
        and inp.radio_flux_mjy >= inp.radio_flux_threshold_mjy
    )


def _triggers_calibrated_radio_agn(inp: BlendInput) -> bool:
    """Calibrated hard radio AGN veto restricted to on-source peaks within ``<= 5.0\"``."""
    if inp.radio_peak_snr_5arcsec is not None:
        return inp.radio_peak_snr_5arcsec >= inp.radio_snr_threshold
    if inp.radio_peak_offset_arcsec is not None:
        if inp.radio_peak_offset_arcsec > RADIO_ON_SOURCE_RADIUS_ARCSEC:
            return False
        if inp.radio_peak_snr is not None:
            return inp.radio_peak_snr >= inp.radio_snr_threshold
        if inp.radio_agn_detected is True:
            return True
        return inp.radio_flux_mjy is not None and inp.radio_flux_mjy >= inp.radio_flux_threshold_mjy
    return _triggers_radio_agn(inp)


def _triggers_calibrated_radio_offset_source(inp: BlendInput) -> bool:
    """Return True when a ``>= 5 sigma`` radio source lies at ``5.0\" < offset <= 12.0\"``."""
    return (
        inp.radio_peak_offset_arcsec is not None
        and RADIO_ON_SOURCE_RADIUS_ARCSEC
        < inp.radio_peak_offset_arcsec
        <= RADIO_OFFSET_OUTER_RADIUS_ARCSEC
        and inp.radio_peak_snr is not None
        and inp.radio_peak_snr >= inp.radio_snr_threshold
    )


def _triggers_calibrated_wise_artifact(inp: BlendInput) -> bool:
    """Calibrated hard WISE artifact veto: D/P/H/O on detected bands, ext>=2, gated W4 cirrus."""
    if inp.wise_artifact_detected is True:
        return True
    if inp.wise_cc_flags is not None:
        ph_qual = inp.wise_ph_qual
        for idx, ch in enumerate(inp.wise_cc_flags):
            if ph_qual is not None and ph_qual[idx].upper() in _WISE_UNDETECTED_QUAL:
                continue
            if ch in _HARD_WISE_CC_CODES:
                return True
    if inp.wise_ext_flg is not None and inp.wise_ext_flg >= 2:
        return True
    if (
        inp.wise_w4_cirrus_var is not None
        and inp.wise_w4_cirrus_var >= inp.wise_cirrus_var_threshold
    ):
        w4_undetected = (
            inp.wise_ph_qual is not None
            and len(inp.wise_ph_qual) == 4
            and inp.wise_ph_qual[3].upper() in _WISE_UNDETECTED_QUAL
        )
        if not w4_undetected:
            return inp.w3_excess_snr is None or inp.w3_excess_snr < 3.0
    return False


def _triggers_unwise_chromatic_blend(inp: BlendInput) -> bool:
    return (
        inp.unwise_w2_minus_w1_arcsec is not None
        and inp.unwise_w2_minus_w1_sigma is not None
        and inp.unwise_w2_minus_w1_arcsec >= UNWISE_HARD_SHIFT_ARCSEC
        and inp.unwise_w2_minus_w1_sigma >= UNWISE_HARD_SHIFT_SIGMA
    )


def _triggers_soft_unwise_centroid_shift(inp: BlendInput) -> bool:
    if _triggers_unwise_chromatic_blend(inp):
        return False
    return (
        inp.unwise_w2_minus_w1_arcsec is not None
        and inp.unwise_w2_minus_w1_sigma is not None
        and inp.unwise_w2_minus_w1_arcsec >= UNWISE_SOFT_SHIFT_ARCSEC
        and inp.unwise_w2_minus_w1_sigma >= UNWISE_SOFT_SHIFT_SIGMA
    )


def _simbad_otype_tokens(simbad_otype: str | None) -> list[str]:
    if not simbad_otype:
        return []
    return [
        tok.strip().upper()
        for part in simbad_otype.replace("|", ",").split(",")
        for tok in part.split()
        if tok.strip()
    ]


def _is_simbad_yso_emission_otype(simbad_otype: str | None) -> bool:
    return any(tok in SIMBAD_YSO_EMISSION_OTYPES for tok in _simbad_otype_tokens(simbad_otype))


def _triggers_class_ii_yso(inp: BlendInput) -> bool:
    return (
        inp.excess_l_ir_over_l_star is not None
        and inp.excess_l_ir_over_l_star >= OPTICALLY_THICK_DISK_L_IR_THRESHOLD
        and (inp.xray_detected is True or _is_simbad_yso_emission_otype(inp.simbad_otype))
    )


def _triggers_gaia_neighbor_3arcsec(inp: BlendInput) -> bool:
    return (
        inp.gaia_neighbor_3arcsec_flux_ratio is not None
        and inp.gaia_neighbor_3arcsec_flux_ratio >= 0.05
    )


def _triggers_gaia_hard_binary(inp: BlendInput) -> bool:
    if inp.gaia_ruwe is not None and inp.gaia_ruwe >= 2.5:
        return True
    return inp.gaia_ipd_frac_multi_peak is not None and inp.gaia_ipd_frac_multi_peak >= 10.0


def _is_simbad_active_otype(inp: BlendInput) -> bool:
    if inp.simbad_active_otype is not None:
        return inp.simbad_active_otype
    return any(tok in SIMBAD_ACTIVE_OTYPES for tok in _simbad_otype_tokens(inp.simbad_otype))


def _resolve_dipole_p95_threshold(inp: BlendInput) -> float | None:
    if inp.residual_dipole_control_p95 is not None:
        return inp.residual_dipole_control_p95
    if not inp.residual_dipole_g_bins or inp.gaia_g_mag is None:
        return None
    g_mag = inp.gaia_g_mag
    ordered = sorted(inp.residual_dipole_g_bins, key=lambda b: (b.g_min, b.g_max))
    for gbin in ordered:
        if gbin.g_min <= g_mag <= gbin.g_max:
            return gbin.p95_peak_snr
    if g_mag < ordered[0].g_min:
        return ordered[0].p95_peak_snr
    return ordered[-1].p95_peak_snr


def _is_optical_cutout_band(band: str) -> bool:
    low = band.strip().lower()
    if "resid" in low or is_radio_band(low):
        return False
    return not any(
        tok == low or tok in low.split("_") or "wise" in low for tok in _WISE_BAND_TOKENS
    )


def _evaluate_calibrated_blend_prior(inp: BlendInput) -> FalsifierOutput:
    """Strictly separate hard auto-vetoes from structured numeric soft risk scores."""
    eff_beam_fwhm = (
        WISE_BAND_FWHM_ARCSEC[inp.excess_band]
        if inp.excess_band is not None
        else inp.beam_fwhm_arcsec
    )
    eff_excess_snr: float | None = inp.excess_snr
    if eff_excess_snr is None and inp.excess_flux_err_mjy is not None:
        eff_excess_snr = inp.excess_flux_mjy / inp.excess_flux_err_mjy
    if eff_excess_snr is None and inp.w3_excess_snr is not None:
        eff_excess_snr = inp.w3_excess_snr

    excess_significant = inp.has_measured_excess and (
        eff_excess_snr is None or eff_excess_snr >= 3.0
    )
    if excess_significant:
        density = inp.n_ref_per_deg2 * (inp.excess_flux_mjy / inp.s_ref_mjy) ** (-inp.count_slope)
        beam_area_deg2 = math.pi * (eff_beam_fwhm / 2.0) ** 2 / ARCSEC2_PER_DEG2
        mu = density * beam_area_deg2
        p_chance = -math.expm1(-mu)
    else:
        mu = 0.0
        p_chance = 0.0

    offset_sigma = inp.centroid_offset_arcsec / inp.astrometric_sigma_arcsec
    hard_flags: list[str] = []
    soft_flags: list[str] = []

    metrics: dict[str, float] = {
        "expected_contaminants": mu,
        "p_chance_blend": p_chance,
        "centroid_offset_sigma": offset_sigma,
        "beam_fwhm_arcsec": eff_beam_fwhm,
        "excess_flux_mjy": inp.excess_flux_mjy,
        "n_gaia_neighbors": float(inp.n_gaia_neighbors),
        "n_secondary_peaks": float(inp.n_secondary_peaks),
    }
    if eff_excess_snr is not None:
        metrics["excess_snr"] = float(eff_excess_snr)

    p_blend_psf = 0.0
    if inp.deblending_resolution_arcsec is not None:
        if excess_significant:
            p_blend_psf = hotdog_psf_blend_probability(
                inp.excess_flux_mjy,
                inp.deblending_resolution_arcsec,
                n_ref_per_deg2=inp.hotdog_n_ref_per_deg2,
                s_ref_mjy=inp.hotdog_s_ref_mjy,
                count_slope=inp.hotdog_count_slope,
            )
        metrics["deblending_resolution_arcsec"] = inp.deblending_resolution_arcsec
        metrics["p_blend_psf"] = p_blend_psf

    # Hard auto-vetoes ONLY (triggered_mimic = True).
    if _triggers_calibrated_radio_agn(inp):
        hard_flags.append("AUTO_MIMIC_RADIO_AGN")
    if _triggers_calibrated_wise_artifact(inp):
        hard_flags.append("AUTO_MIMIC_WISE_ARTIFACT")
    if _triggers_unwise_chromatic_blend(inp):
        hard_flags.append("AUTO_MIMIC_UNWISE_CHROMATIC_BLEND")
    if _triggers_class_ii_yso(inp):
        hard_flags.append("AUTO_MIMIC_CLASS_II_YSO")
    if _triggers_gaia_neighbor_3arcsec(inp):
        hard_flags.append("GAIA_NEIGHBOR_3ARCSEC")
    if inp.euclid_mer_neighbor_within_1p5arcsec is True:
        hard_flags.append("EUCLID_NEIGHBOR_1P5ARCSEC")
    if _triggers_gaia_hard_binary(inp):
        hard_flags.append("GAIA_HARD_BINARY")

    # Structured soft risk scores (NEVER trigger triggered_mimic).
    if _triggers_soft_unwise_centroid_shift(inp):
        soft_flags.append("SOFT_UNWISE_CENTROID_SHIFT")
    if inp.xray_detected is True:
        soft_flags.append("SOFT_XRAY_ACTIVE_YSO")
    if (
        inp.excess_l_ir_over_l_star is not None
        and inp.excess_l_ir_over_l_star >= OPTICALLY_THICK_DISK_L_IR_THRESHOLD
    ):
        soft_flags.append("SOFT_OPTICALLY_THICK_DISK")
    if _triggers_calibrated_radio_offset_source(inp):
        soft_flags.append("SOFT_RADIO_OFFSET_SOURCE")

    sed_excess_ok = inp.sed_excess_required is not False
    if inp.sed_mimic_binary is True and sed_excess_ok:
        soft_flags.append("SOFT_SED_MIMIC_BINARY")
    if inp.sed_mimic_hotdog is True and sed_excess_ok:
        soft_flags.append("SOFT_SED_MIMIC_HOTDOG")

    opt_peaks_6as = inp.optical_secondary_peaks_in_6as
    opt_flux_ratio = inp.optical_secondary_max_flux_ratio
    if (
        opt_peaks_6as is not None
        and opt_peaks_6as >= 1
        and (opt_flux_ratio is None or opt_flux_ratio >= DEFAULT_OPTICAL_MIN_FLUX_RATIO)
    ):
        soft_flags.append("SOFT_OPT_PEAK_IN_6AS")

    dipole_p95_thresh = _resolve_dipole_p95_threshold(inp)
    dipole_score_val = (
        inp.residual_peak_snr if inp.residual_peak_snr is not None else inp.residual_peak_amplitude
    )
    dipole_is_bipolar = inp.residual_is_bipolar_dipole is True or (
        inp.residual_is_bipolar_dipole is None
        and inp.residual_dipole_ratio is not None
        and 0.3 <= inp.residual_dipole_ratio <= 3.0
    )
    if inp.residual_dipole_pct is not None:
        metrics["residual_dipole_pct"] = float(inp.residual_dipole_pct)
        if dipole_is_bipolar and inp.residual_dipole_pct >= 95.0:
            soft_flags.append("SOFT_RESID_DIPOLE_P95")
    elif dipole_p95_thresh is not None and dipole_score_val is not None:
        metrics["residual_dipole_control_p95"] = float(dipole_p95_thresh)
        metrics["residual_dipole_p95_ratio"] = float(dipole_score_val / dipole_p95_thresh)
        if dipole_is_bipolar and dipole_score_val >= dipole_p95_thresh:
            soft_flags.append("SOFT_RESID_DIPOLE_P95")

    if excess_significant and (
        p_chance >= inp.p_chance_threshold
        or (
            inp.deblending_resolution_arcsec is not None
            and p_blend_psf >= inp.psf_blend_ceiling_threshold
        )
    ):
        soft_flags.append("SOFT_CHANCE_BLEND_PRIOR")

    if inp.gaia_ruwe is not None and 1.4 <= inp.gaia_ruwe < 2.5:
        soft_flags.append("SOFT_GAIA_RUWE_ELEVATED")

    # Report NSS two-body orbit or acceleration at ANY RUWE.
    if inp.gaia_nss_two_body_orbit is True or inp.gaia_nss_acceleration_astro is True:
        soft_flags.append("SOFT_GAIA_NSS_ORBIT")

    if inp.gaia_vari_rotation_modulation is True:
        soft_flags.append("SOFT_GAIA_ROTATION_MODULATION")

    simbad_active = _is_simbad_active_otype(inp)
    if simbad_active:
        soft_flags.append("SOFT_SIMBAD_ACTIVE_OTYPE")

    if (
        inp.gaia_vari_eclipsing_binary is True
        or inp.varwise_is_eb is True
        or _is_eb_class(inp.gaia_phot_variable_best_class)
    ):
        soft_flags.append("SOFT_GAIA_EB_VARIABILITY")

    optional_metrics: dict[str, float | int | None] = {
        "wise_ext_flg": inp.wise_ext_flg,
        "wise_w4_cirrus_var": inp.wise_w4_cirrus_var,
        "w3_excess_snr": inp.w3_excess_snr,
        "optical_residual_n_sources": inp.optical_residual_n_sources,
        "optical_residual_peak_snr": inp.optical_residual_peak_snr,
        "optical_secondary_peaks_in_6as": inp.optical_secondary_peaks_in_6as,
        "optical_secondary_max_flux_ratio": inp.optical_secondary_max_flux_ratio,
        "optical_secondary_min_offset_arcsec": inp.optical_secondary_min_offset_arcsec,
        "residual_dipole_ratio": inp.residual_dipole_ratio,
        "residual_peak_amplitude": inp.residual_peak_amplitude,
        "residual_peak_snr": inp.residual_peak_snr,
        "gaia_g_mag": inp.gaia_g_mag,
        "gaia_ruwe": inp.gaia_ruwe,
        "gaia_ipd_frac_multi_peak": inp.gaia_ipd_frac_multi_peak,
        "gaia_phot_variable_score": inp.gaia_phot_variable_score,
        "gaia_neighbor_3arcsec_flux_ratio": inp.gaia_neighbor_3arcsec_flux_ratio,
        "gaia_neighbor_10arcsec_flux_ratio": inp.gaia_neighbor_10arcsec_flux_ratio,
        "radio_peak_snr": inp.radio_peak_snr,
        "radio_peak_offset_arcsec": inp.radio_peak_offset_arcsec,
        "radio_peak_snr_5arcsec": inp.radio_peak_snr_5arcsec,
        "radio_flux_mjy": inp.radio_flux_mjy,
        "unwise_w1_offset_arcsec": inp.unwise_w1_offset_arcsec,
        "unwise_w2_offset_arcsec": inp.unwise_w2_offset_arcsec,
        "unwise_w2_minus_w1_arcsec": inp.unwise_w2_minus_w1_arcsec,
        "unwise_w2_minus_w1_sigma": inp.unwise_w2_minus_w1_sigma,
        "w3_minus_w4_mag": inp.w3_minus_w4_mag,
        "xray_det_like": inp.xray_det_like,
        "xray_lum_erg_s": inp.xray_lum_erg_s,
        "excess_l_ir_over_l_star": inp.excess_l_ir_over_l_star,
        "sed_mimic_binary_delta_bic": inp.sed_mimic_binary_delta_bic,
        "sed_mimic_hotdog_delta_bic": inp.sed_mimic_hotdog_delta_bic,
    }
    for key, val in optional_metrics.items():
        if val is not None:
            metrics[key] = float(val)

    bool_metrics: dict[str, bool | None] = {
        "gaia_nss_two_body_orbit": inp.gaia_nss_two_body_orbit,
        "gaia_nss_acceleration_astro": inp.gaia_nss_acceleration_astro,
        "gaia_vari_rotation_modulation": inp.gaia_vari_rotation_modulation,
        "gaia_vari_eclipsing_binary": inp.gaia_vari_eclipsing_binary,
        "varwise_is_eb": inp.varwise_is_eb,
        "euclid_mer_neighbor_within_1p5arcsec": inp.euclid_mer_neighbor_within_1p5arcsec,
        "xray_detected": inp.xray_detected,
        "residual_is_bipolar_dipole": inp.residual_is_bipolar_dipole,
    }
    for key, bval in bool_metrics.items():
        if bval is not None:
            metrics[key] = 1.0 if bval else 0.0
    if inp.simbad_active_otype is not None or inp.simbad_otype is not None:
        metrics["simbad_active_otype"] = 1.0 if simbad_active else 0.0

    if inp.control_percentiles:
        for pct_key, pct_val in sorted(inp.control_percentiles.items()):
            metrics[f"control_pct.{pct_key}"] = float(pct_val)

    metrics["n_hard_vetoes"] = float(len(hard_flags))
    metrics["n_soft_risk_flags"] = float(len(soft_flags))

    all_flags = sorted(hard_flags + soft_flags)
    triggered_mimic = bool(hard_flags)
    passed = not triggered_mimic
    return FalsifierOutput(
        falsifier_name=HotDogBlendFalsifier.name,
        candidate_id=inp.candidate_id,
        passed=passed,
        triggered_mimic=triggered_mimic,
        metrics=metrics,
        flags=all_flags,
        summary=(
            f"calibrated: hard_vetoes={len(hard_flags)}; soft_risks={len(soft_flags)}; "
            f"p_chance={p_chance:.3g}."
        ),
    )


def evaluate_blend_prior(inp: BlendInput) -> FalsifierOutput:
    """Evaluate the blend prior, PSF blend ceiling, and auto-veto rules."""
    if inp.calibrated_veto_mode:
        return _evaluate_calibrated_blend_prior(inp)
    if inp.has_measured_excess:
        mu = expected_contaminants(inp)
        p_chance = -math.expm1(-mu)
    else:
        mu = 0.0
        p_chance = 0.0
    offset_sigma = inp.centroid_offset_arcsec / inp.astrometric_sigma_arcsec
    flags: list[str] = []
    if inp.has_measured_excess and p_chance >= inp.p_chance_threshold:
        flags.append("CHANCE_BLEND_PROBABLE")
    if offset_sigma >= inp.offset_sigma_threshold:
        flags.append("CENTROID_OFFSET")
    if inp.n_gaia_neighbors > 0:
        flags.append("GAIA_NEIGHBOR_IN_BEAM")
    if inp.n_secondary_peaks > 0:
        flags.append("SECONDARY_PEAK")

    metrics: dict[str, float] = {
        "expected_contaminants": mu,
        "p_chance_blend": p_chance,
        "centroid_offset_sigma": offset_sigma,
        "beam_fwhm_arcsec": inp.beam_fwhm_arcsec,
        "excess_flux_mjy": inp.excess_flux_mjy,
        "n_gaia_neighbors": float(inp.n_gaia_neighbors),
        "n_secondary_peaks": float(inp.n_secondary_peaks),
    }

    if inp.deblending_resolution_arcsec is not None:
        if inp.has_measured_excess:
            p_blend_psf = hotdog_psf_blend_probability(
                inp.excess_flux_mjy,
                inp.deblending_resolution_arcsec,
                n_ref_per_deg2=inp.hotdog_n_ref_per_deg2,
                s_ref_mjy=inp.hotdog_s_ref_mjy,
                count_slope=inp.hotdog_count_slope,
            )
            if p_blend_psf >= inp.psf_blend_ceiling_threshold:
                flags.append("PSF_BACKGROUND_BLEND_CEILING")
        else:
            p_blend_psf = 0.0
        metrics["deblending_resolution_arcsec"] = inp.deblending_resolution_arcsec
        metrics["p_blend_psf"] = p_blend_psf

    if _triggers_wise_artifact(inp):
        flags.append("AUTO_MIMIC_WISE_ARTIFACT")
    if _triggers_optical_blend(inp):
        flags.append("AUTO_MIMIC_OPTICAL_BLEND")
    if _triggers_radio_agn(inp):
        flags.append("AUTO_MIMIC_RADIO_AGN")

    optional_metrics: dict[str, float | int | None] = {
        "wise_ext_flg": inp.wise_ext_flg,
        "wise_w4_cirrus_var": inp.wise_w4_cirrus_var,
        "optical_residual_n_sources": inp.optical_residual_n_sources,
        "optical_residual_peak_snr": inp.optical_residual_peak_snr,
        "gaia_ruwe": inp.gaia_ruwe,
        "gaia_ipd_frac_multi_peak": inp.gaia_ipd_frac_multi_peak,
        "gaia_neighbor_3arcsec_flux_ratio": inp.gaia_neighbor_3arcsec_flux_ratio,
        "gaia_neighbor_10arcsec_flux_ratio": inp.gaia_neighbor_10arcsec_flux_ratio,
        "radio_peak_snr": inp.radio_peak_snr,
        "radio_flux_mjy": inp.radio_flux_mjy,
    }
    for key, val in optional_metrics.items():
        if val is not None:
            metrics[key] = float(val)

    passed = not flags
    return FalsifierOutput(
        falsifier_name=HotDogBlendFalsifier.name,
        candidate_id=inp.candidate_id,
        passed=passed,
        triggered_mimic=not passed,
        metrics=metrics,
        flags=sorted(flags),
        summary=(
            f"p_chance={p_chance:.3g} (threshold {inp.p_chance_threshold:g}); "
            f"offset={offset_sigma:.2f} sigma; flags={len(flags)}."
        ),
    )


class HotDogBlendFalsifier:
    """``astrav.falsifiers`` entry point ``hotdog_blend_prior``."""

    name: str = "hotdog_blend_prior"
    description: str = (
        "HotDOG / crowded-field blend prior: Poisson chance of an unrelated source brighter "
        "than the excess inside the beam and PSF ceiling, plus centroid-offset, Gaia-neighbour, "
        "secondary-peak, and deterministic auto-veto checks."
    )

    def run(self, candidate: CandidateRecord, artifact_dir: Path) -> FalsifierOutput:
        """Read ``blend.json`` and inspect local cutouts for secondary peaks and residuals."""
        path = artifact_dir / BLEND_FILE
        if not path.is_file():
            return FalsifierOutput(
                falsifier_name=self.name,
                candidate_id=candidate.candidate_id,
                passed=False,
                flags=["NO_BLEND_INPUTS"],
                summary="No blend.json was found.",
            )
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return FalsifierOutput(
                falsifier_name=self.name,
                candidate_id=candidate.candidate_id,
                passed=False,
                flags=["INVALID_BLEND_INPUTS"],
                summary=f"blend.json failed JSON parsing ({type(exc).__name__}).",
            )
        if not isinstance(raw, dict):
            raw = {}
        raw["candidate_id"] = candidate.candidate_id
        artifacts = [BLEND_FILE]
        cutouts = find_cutouts(artifact_dir)
        non_resid_cutouts = [
            p
            for p in cutouts
            if "resid" not in band_name(p).lower() and not is_radio_band(band_name(p))
        ]
        resid_cutouts = [p for p in cutouts if "resid" in band_name(p).lower()]
        calibrated = bool(raw.get("calibrated_veto_mode"))

        if calibrated:
            opt_cutouts = [p for p in non_resid_cutouts if _is_optical_cutout_band(band_name(p))]
            if opt_cutouts and "optical_secondary_peaks_in_6as" not in raw:
                scale_override = raw.get("optical_pixel_scale_arcsec")
                scale_fallback = (
                    float(scale_override)
                    if isinstance(scale_override, int | float) and float(scale_override) > 0.0
                    else None
                )
                opt_results = []
                for p in opt_cutouts:
                    scale = infer_pixel_scale_arcsec(
                        band_name(p), p, fallback_scale_arcsec=scale_fallback
                    )
                    opt_results.append(
                        detect_optical_secondary_peaks(
                            load_cutout(p),
                            max_radius_arcsec=DEFAULT_OPTICAL_OUTER_RADIUS_ARCSEC,
                            pixel_scale_arcsec=scale,
                            min_flux_ratio=DEFAULT_OPTICAL_MIN_FLUX_RATIO,
                        )
                    )
                    if p.name not in artifacts:
                        artifacts.append(p.name)
                raw["optical_secondary_peaks_in_6as"] = max(
                    (r.n_peaks for r in opt_results), default=0
                )
                raw["optical_secondary_max_flux_ratio"] = max(
                    (r.max_flux_ratio for r in opt_results), default=0.0
                )
                offsets = [
                    r.min_offset_arcsec for r in opt_results if r.min_offset_arcsec is not None
                ]
                if offsets:
                    raw["optical_secondary_min_offset_arcsec"] = min(offsets)

            if resid_cutouts:
                res_scale_override = raw.get("residual_pixel_scale_arcsec")
                res_scale_fallback = (
                    float(res_scale_override)
                    if isinstance(res_scale_override, int | float)
                    and float(res_scale_override) > 0.0
                    else None
                )
                dipoles = []
                res_results = []
                for p in resid_cutouts:
                    scale = infer_pixel_scale_arcsec(
                        band_name(p), p, fallback_scale_arcsec=res_scale_fallback
                    )
                    img = load_cutout(p)
                    dipoles.append(
                        measure_residual_dipole(
                            img,
                            radius_arcsec=DEFAULT_OPTICAL_OUTER_RADIUS_ARCSEC,
                            pixel_scale_arcsec=scale,
                        )
                    )
                    res_results.append(
                        detect_off_source_residuals(
                            img,
                            search_radius_px=DEFAULT_OPTICAL_OUTER_RADIUS_ARCSEC / scale,
                        )
                    )
                    if p.name not in artifacts:
                        artifacts.append(p.name)
                if dipoles:
                    bipolar_dipoles = [d for d in dipoles if d.is_bipolar_dipole]
                    strongest = max(bipolar_dipoles or dipoles, key=lambda d: d.peak_snr)
                    if "residual_dipole_ratio" not in raw:
                        raw["residual_dipole_ratio"] = strongest.dipole_ratio
                    if "residual_peak_amplitude" not in raw:
                        raw["residual_peak_amplitude"] = strongest.peak_amplitude
                    if "residual_peak_snr" not in raw:
                        raw["residual_peak_snr"] = strongest.peak_snr
                    if "residual_is_bipolar_dipole" not in raw:
                        raw["residual_is_bipolar_dipole"] = strongest.is_bipolar_dipole
                if (
                    "optical_residual_n_sources" not in raw
                    and "optical_residual_peak_snr" not in raw
                ):
                    raw["optical_residual_n_sources"] = sum(
                        r.n_off_source_detections for r in res_results
                    )
                    raw["optical_residual_peak_snr"] = max(
                        (r.max_off_source_snr for r in res_results), default=0.0
                    )
        else:
            if "n_secondary_peaks" not in raw:
                raw["n_secondary_peaks"] = max(
                    (
                        compute_cutout_metrics(load_cutout(p)).n_secondary_peaks
                        for p in non_resid_cutouts
                    ),
                    default=0,
                )
                artifacts.extend(p.name for p in non_resid_cutouts)

            if (
                resid_cutouts
                and "optical_residual_n_sources" not in raw
                and "optical_residual_peak_snr" not in raw
            ):
                res_results = [
                    detect_off_source_residuals(
                        load_cutout(p), search_radius_px=DEFAULT_RESIDUAL_SEARCH_RADIUS_PX
                    )
                    for p in resid_cutouts
                ]
                raw["optical_residual_n_sources"] = sum(
                    r.n_off_source_detections for r in res_results
                )
                raw["optical_residual_peak_snr"] = max(
                    (r.max_off_source_snr for r in res_results), default=0.0
                )
                for p in resid_cutouts:
                    if p.name not in artifacts:
                        artifacts.append(p.name)

        try:
            inp = BlendInput.model_validate(raw)
        except ValidationError as exc:
            return FalsifierOutput(
                falsifier_name=self.name,
                candidate_id=candidate.candidate_id,
                passed=False,
                flags=["INVALID_BLEND_INPUTS"],
                summary=f"blend.json failed validation ({exc.error_count()} error(s)).",
            )
        output = evaluate_blend_prior(inp)
        return output.model_copy(update={"artifact_paths": artifacts})

    def to_tool_spec(self) -> ToolSpec:
        """Expose the falsifier as an offline ``ToolSpec``."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_model=BlendInput,
            output_model=FalsifierOutput,
            handler=evaluate_blend_prior,
            network_required=False,
        )
