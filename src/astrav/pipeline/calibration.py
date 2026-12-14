"""Control-only empirical calibration fitter and Clopper-Pearson false-positive bounds."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import beta as beta_dist

from astrav.core.ports import ArtifactStore
from astrav.core.schemas import CandidateRecord, EvidencePacket
from astrav.guardrails import CUTOUT_SUFFIX, PHOTOMETRY_FILE, VARIABILITY_FILE
from astrav.guardrails.blends import ResidualDipoleGBin
from astrav.guardrails.cutouts import (
    DEFAULT_OPTICAL_OUTER_RADIUS_ARCSEC,
    DEFAULT_RESIDUAL_CORE_MASK_RADIUS_ARCSEC,
    infer_pixel_scale_arcsec,
    load_cutout,
    measure_residual_dipole,
)
from astrav.guardrails.photometry import (
    DEFAULT_LOCUS_KS_W1_SIGMA,
    DEFAULT_LOCUS_KS_W2_SIGMA,
    DEFAULT_LOCUS_W1_W3_SIGMA,
    FLUX_TO_MAG_ERR_FACTOR,
    ColorLocusKnot,
    ColorLocusTable,
    default_fgk_color_locus,
    interpolate_pecaut_mamajek,
)
from astrav.guardrails.sed import SedInput, fit_sed_grid_bic
from astrav.guardrails.variability import (
    DEFAULT_MAD_CLIP_SIGMA,
    VariabilityControlRef,
    VariabilityPayload,
    evaluate_variability,
    load_variability,
)

MAD_TO_SIGMA = 1.482602218505602
MIN_KS_WISE_SIGMA_FLOOR = 0.02
MIN_W1_W3_SIGMA_FLOOR = 0.05
DEFAULT_MIN_DIPOLE_P95_SNR = 3.0
MAX_W1_W3_PHOTOSPHERE_DEVIATION_MAG = 0.50
WISE_NON_DETECTION_QUAL: frozenset[str] = frozenset({"U", "X"})
WISE_SNR3_PH_QUAL: frozenset[str] = frozenset({"A", "B"})
_HARD_WISE_CC_CODES: frozenset[str] = frozenset({"D", "P", "H", "O"})

_FORBIDDEN_TARGET_SPLITS: frozenset[str] = frozenset(
    {"validate", "validation", "test", "holdout", "target", "ch53"}
)


class ControlCalibrationSample(BaseModel):
    """Single control-star observation vector used to fit frozen calibration references."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    candidate_id: str = Field(min_length=1, max_length=128)
    source_catalog: str = ""
    split: str | None = None
    bp_rp: float | None = Field(default=None, ge=-1.0, le=6.0)
    g_mag: float | None = Field(default=None, ge=-5.0, le=30.0)
    ks_mag: float | None = None
    w1_mag: float | None = None
    w2_mag: float | None = None
    w3_mag: float | None = None
    wise_ph_qual: str | None = Field(default=None, min_length=4, max_length=4)
    w3_snr: float | None = Field(default=None, ge=0.0)
    is_hard_vetoed: bool = False
    has_sed_excess: bool = False
    residual_peak_snr: float | None = Field(default=None, ge=0.0)
    residual_is_bipolar_dipole: bool | None = None
    stetson_j_w1_w2: float | None = None
    w1_slope_mag_yr: float | None = None
    w2_slope_mag_yr: float | None = None
    baseline_years: float | None = Field(default=None, ge=0.0, le=50.0)
    n_epochs_clean: int | None = Field(default=None, ge=0)


class CalibrationCohortSummary(BaseModel):
    """Provenance counts and candidate digest of the control calibration cohort."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    cohort_id: str = Field(default="control_calibrate", min_length=1, max_length=128)
    n_controls: int = Field(ge=1)
    n_color_locus_stars: int = Field(ge=0)
    n_w3_detected_stars: int = Field(ge=0)
    n_dipole_stars: int = Field(ge=0)
    n_variability_stars: int = Field(ge=0)
    candidate_ids_sha256: str = Field(min_length=64, max_length=64)


class CalibrationReference(BaseModel):
    """Frozen empirical calibration reference table passed into Plane B staging."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    schema_major: int = 1
    schema_version: str = "1.0"
    color_locus: ColorLocusTable
    residual_dipole_g_bins: list[ResidualDipoleGBin] = Field(default_factory=list)
    variability_control_ref: VariabilityControlRef = Field(default_factory=VariabilityControlRef)
    cohort_summary: CalibrationCohortSummary | None = None


class ClopperPearsonSummary(BaseModel):
    """Exact Clopper-Pearson binomial rate and upper false-positive confidence bounds."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    k: int = Field(ge=0)
    n: int = Field(ge=1)
    rate: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(gt=0.0, lt=1.0)
    upper_one_sided: float = Field(ge=0.0, le=1.0)
    lower_two_sided: float = Field(ge=0.0, le=1.0)
    upper_two_sided: float = Field(ge=0.0, le=1.0)


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _first_finite_float(*values: Any) -> float | None:
    for val in values:
        parsed = _finite_float(val)
        if parsed is not None:
            return parsed
    return None


def _finite_int(val: Any) -> int | None:
    num = _finite_float(val)
    if num is None:
        return None
    rounded = round(num)
    return rounded if math.isclose(num, float(rounded), abs_tol=1e-6) else None


def is_wise_detection(
    ph_qual: str | None,
    band_idx: int,
    mag_err: float | None = None,
    *,
    allowed_qual: frozenset[str] | None = None,
    require_ph_qual: bool = False,
) -> bool:
    """Return True when WISE band ``band_idx`` (0..3) is a real detection, not an upper limit."""
    if ph_qual is not None and len(ph_qual) > band_idx:
        code = ph_qual[band_idx].upper()
        if code in WISE_NON_DETECTION_QUAL:
            return False
        if allowed_qual is not None:
            return code in allowed_qual
        return True
    if require_ph_qual:
        return False
    if mag_err is not None and mag_err > 0.0:
        return True
    return ph_qual is None


def _is_clean_w3_photosphere(sample: ControlCalibrationSample) -> bool:
    """Return True when ``sample`` is an unvetoed ``ph_qual[2] in ('A', 'B')`` W3 photosphere."""
    if sample.is_hard_vetoed or sample.has_sed_excess:
        return False
    if sample.bp_rp is None or sample.w1_mag is None or sample.w3_mag is None:
        return False
    if not (
        math.isfinite(sample.bp_rp)
        and math.isfinite(sample.w1_mag)
        and math.isfinite(sample.w3_mag)
    ):
        return False
    if sample.wise_ph_qual is not None and (
        len(sample.wise_ph_qual) < 3 or sample.wise_ph_qual[2].upper() not in WISE_SNR3_PH_QUAL
    ):
        return False
    if sample.w3_snr is not None and sample.w3_snr < 3.0:
        return False
    pm_w1_w3 = interpolate_pecaut_mamajek(float(sample.bp_rp)).w1_minus_w3
    return (
        abs(float(sample.w1_mag - sample.w3_mag) - pm_w1_w3) <= MAX_W1_W3_PHOTOSPHERE_DEVIATION_MAG
    )


def validate_control_only_cohort(
    samples: Sequence[ControlCalibrationSample],
    *,
    expected_split: str | None = "calibrate",
) -> None:
    """Reject empty, non-calibration split, or target-contaminated calibration inputs."""
    if not samples:
        msg = "Calibration cohort requires at least one control sample."
        raise ValueError(msg)

    seen_ids: set[str] = set()
    norm_expected = expected_split.strip().lower() if expected_split is not None else None

    for sample in samples:
        cid = sample.candidate_id.strip()
        if cid in seen_ids:
            msg = f"Duplicate candidate_id in calibration cohort: {cid!r}."
            raise ValueError(msg)
        seen_ids.add(cid)

        upper_cid = cid.upper()
        low_cat = sample.source_catalog.strip().lower()
        if upper_cid.startswith("CH24_") or "contardo_hogg" in low_cat:
            msg = f"Target star {cid!r} ({sample.source_catalog!r}) cannot enter control fitting."
            raise ValueError(msg)
        if "excess" in low_cat:
            msg = (
                f"Excess-enriched star {cid!r} ({sample.source_catalog!r}) cannot fit clean locus."
            )
            raise ValueError(msg)

        if sample.split is not None and sample.split.strip():
            norm_split = sample.split.strip().lower()
            if norm_split in _FORBIDDEN_TARGET_SPLITS:
                msg = (
                    f"Holdout split {sample.split!r} for {cid!r} cannot enter calibration fitting."
                )
                raise ValueError(msg)
            if norm_expected is not None and norm_split != norm_expected:
                msg = f"Sample {cid!r} has split={sample.split!r}; expected {expected_split!r}."
                raise ValueError(msg)


def _robust_location_and_sigma(
    values: Sequence[float],
    *,
    sigma_floor: float,
    clip_nsigma: float = 3.0,
) -> tuple[float, float]:
    arr = np.asarray([float(v) for v in values if math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        msg = "Cannot compute location and scatter on empty values."
        raise ValueError(msg)
    med = float(np.median(arr))
    if arr.size == 1:
        return med, sigma_floor
    mad = float(np.median(np.abs(arr - med)))
    raw_sigma = max(sigma_floor, MAD_TO_SIGMA * mad)
    keep = np.abs(arr - med) <= clip_nsigma * raw_sigma
    clipped = arr[keep] if int(np.count_nonzero(keep)) >= max(2, arr.size // 2) else arr
    c_med = float(np.median(clipped))
    c_mad = float(np.median(np.abs(clipped - c_med)))
    if c_mad > 0.0:
        sigma = max(sigma_floor, MAD_TO_SIGMA * c_mad)
    else:
        std = float(np.std(clipped, ddof=1)) if clipped.size >= 2 else 0.0
        sigma = max(sigma_floor, std)
    return c_med, sigma


def _fit_robust_linear_color(
    pairs: Sequence[tuple[float, float]],
    *,
    sigma_floor: float,
) -> tuple[float, float, float] | None:
    """Fit ``color = intercept + slope * bp_rp`` with 3-sigma MAD outlier rejection."""
    clean = [
        (float(x), float(y))
        for x, y in pairs
        if math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    if len(clean) < 3:
        return None
    x = np.asarray([p[0] for p in clean], dtype=np.float64)
    y = np.asarray([p[1] for p in clean], dtype=np.float64)
    med_y = float(np.median(y))
    mad_y = float(np.median(np.abs(y - med_y)))
    init_sig = max(sigma_floor, MAD_TO_SIGMA * mad_y)
    keep = np.abs(y - med_y) <= 3.5 * init_sig
    xk = x[keep] if int(np.count_nonzero(keep)) >= 3 else x
    yk = y[keep] if int(np.count_nonzero(keep)) >= 3 else y
    if float(np.std(xk)) < 1e-4:
        loc, sig = _robust_location_and_sigma(yk.tolist(), sigma_floor=sigma_floor)
        return loc, 0.0, sig
    slope, intercept = np.polyfit(xk, yk, 1)
    resid = yk - (float(intercept) + float(slope) * xk)
    _, resid_sig = _robust_location_and_sigma(resid.tolist(), sigma_floor=sigma_floor)
    return float(intercept), float(slope), resid_sig


def fit_color_locus(
    samples: Sequence[ControlCalibrationSample],
    *,
    n_knots: int = 5,
    min_bin_points: int = 5,
) -> ColorLocusTable:
    """Fit empirical ``Ks - W1``, ``Ks - W2``, and ``W1 - W3`` color-locus knots vs ``BP - RP``."""
    if n_knots < 2:
        msg = f"n_knots must be >= 2, got {n_knots!r}."
        raise ValueError(msg)

    with_bprp = sorted(
        (s for s in samples if s.bp_rp is not None and math.isfinite(s.bp_rp)),
        key=lambda s: (float(s.bp_rp or 0.0), s.candidate_id),
    )
    distinct_bprp = sorted({round(float(s.bp_rp), 6) for s in with_bprp if s.bp_rp is not None})
    if len(distinct_bprp) < 2:
        return default_fgk_color_locus()

    clean_bprp = [s for s in with_bprp if not s.is_hard_vetoed and not s.has_sed_excess]
    locus_pool = (
        clean_bprp
        if len({round(float(s.bp_rp), 6) for s in clean_bprp if s.bp_rp is not None}) >= 2
        else with_bprp
    )

    ks_w1_all = [
        (float(s.bp_rp), float(s.ks_mag - s.w1_mag))
        for s in locus_pool
        if s.bp_rp is not None and s.ks_mag is not None and s.w1_mag is not None
    ]
    ks_w2_all = [
        (float(s.bp_rp), float(s.ks_mag - s.w2_mag))
        for s in locus_pool
        if s.bp_rp is not None and s.ks_mag is not None and s.w2_mag is not None
    ]

    global_ks_w1 = _fit_robust_linear_color(ks_w1_all, sigma_floor=MIN_KS_WISE_SIGMA_FLOOR)
    global_ks_w2 = _fit_robust_linear_color(ks_w2_all, sigma_floor=MIN_KS_WISE_SIGMA_FLOOR)

    eff_knots = min(n_knots, max(2, len(with_bprp) // max(1, min_bin_points)), len(distinct_bprp))
    chunks = [
        list(chunk)
        for chunk in np.array_split(np.arange(len(with_bprp)), eff_knots)
        if len(chunk) > 0
    ]

    knots: list[ColorLocusKnot] = []
    for idx_list in chunks:
        bin_samples = [with_bprp[int(i)] for i in idx_list]
        unvetoed_bin = [s for s in bin_samples if not s.is_hard_vetoed and not s.has_sed_excess]
        ks_bin_source = unvetoed_bin if unvetoed_bin else bin_samples
        bprp_vals = [float(s.bp_rp) for s in bin_samples if s.bp_rp is not None]
        knot_bprp = round(float(np.median(np.asarray(bprp_vals, dtype=np.float64))), 6)
        if knots and knot_bprp <= knots[-1].bp_rp:
            knot_bprp = round(min(6.0, knots[-1].bp_rp + 0.01), 6)
        pm = interpolate_pecaut_mamajek(knot_bprp)

        bin_ks_w1 = [
            float(s.ks_mag - s.w1_mag)
            for s in ks_bin_source
            if s.ks_mag is not None and s.w1_mag is not None
        ]
        if len(bin_ks_w1) >= min_bin_points:
            ks_w1_med, ks_w1_sig = _robust_location_and_sigma(
                bin_ks_w1, sigma_floor=MIN_KS_WISE_SIGMA_FLOOR
            )
        elif global_ks_w1 is not None:
            ks_w1_med = global_ks_w1[0] + global_ks_w1[1] * knot_bprp
            ks_w1_sig = global_ks_w1[2]
        elif len(bin_ks_w1) >= 2:
            ks_w1_med, ks_w1_sig = _robust_location_and_sigma(
                bin_ks_w1, sigma_floor=MIN_KS_WISE_SIGMA_FLOOR
            )
        else:
            ks_w1_med, ks_w1_sig = pm.ks_minus_w1, DEFAULT_LOCUS_KS_W1_SIGMA

        bin_ks_w2 = [
            float(s.ks_mag - s.w2_mag)
            for s in ks_bin_source
            if s.ks_mag is not None and s.w2_mag is not None
        ]
        if len(bin_ks_w2) >= min_bin_points:
            ks_w2_med, ks_w2_sig = _robust_location_and_sigma(
                bin_ks_w2, sigma_floor=MIN_KS_WISE_SIGMA_FLOOR
            )
        elif global_ks_w2 is not None:
            ks_w2_med = global_ks_w2[0] + global_ks_w2[1] * knot_bprp
            ks_w2_sig = global_ks_w2[2]
        elif len(bin_ks_w2) >= 2:
            ks_w2_med, ks_w2_sig = _robust_location_and_sigma(
                bin_ks_w2, sigma_floor=MIN_KS_WISE_SIGMA_FLOOR
            )
        else:
            ks_w2_med, ks_w2_sig = pm.ks_minus_w2, DEFAULT_LOCUS_KS_W2_SIGMA

        bin_w1_w3 = [
            float(s.w1_mag - s.w3_mag)
            for s in bin_samples
            if _is_clean_w3_photosphere(s) and s.w1_mag is not None and s.w3_mag is not None
        ]
        if len(bin_w1_w3) >= min_bin_points:
            w1_w3_med, w1_w3_sig = _robust_location_and_sigma(
                bin_w1_w3, sigma_floor=MIN_W1_W3_SIGMA_FLOOR
            )
        else:
            w1_w3_med, w1_w3_sig = pm.w1_minus_w3, DEFAULT_LOCUS_W1_W3_SIGMA

        knots.append(
            ColorLocusKnot(
                bp_rp=knot_bprp,
                ks_w1_median=round(ks_w1_med, 6),
                ks_w1_sigma=round(ks_w1_sig, 6),
                ks_w2_median=round(ks_w2_med, 6),
                ks_w2_sigma=round(ks_w2_sig, 6),
                w1_w3_median=round(w1_w3_med, 6),
                w1_w3_sigma=round(w1_w3_sig, 6),
            )
        )

    if len(knots) < 2:
        return default_fgk_color_locus()
    return ColorLocusTable(knots=knots)


def _effective_bipolar_dipole_snr(sample: ControlCalibrationSample) -> float | None:
    if sample.residual_peak_snr is None or not math.isfinite(sample.residual_peak_snr):
        return None
    if sample.residual_peak_snr < 0.0:
        return None
    if sample.residual_is_bipolar_dipole is False:
        return 0.0
    return float(sample.residual_peak_snr)


def fit_residual_dipole_g_bins(
    samples: Sequence[ControlCalibrationSample],
    *,
    n_bins: int = 4,
    min_bin_points: int = 5,
    min_p95_snr: float = DEFAULT_MIN_DIPOLE_P95_SNR,
) -> list[ResidualDipoleGBin]:
    """Fit G-stratified 95th-percentile core-masked bipolar residual dipole SNR thresholds."""
    if n_bins < 1:
        msg = f"n_bins must be >= 1, got {n_bins!r}."
        raise ValueError(msg)

    unvetoed = [s for s in samples if not s.is_hard_vetoed]
    pool = unvetoed if unvetoed else list(samples)
    valid = sorted(
        (
            (float(s.g_mag), eff_snr, s.candidate_id)
            for s in pool
            if s.g_mag is not None
            and math.isfinite(s.g_mag)
            and (eff_snr := _effective_bipolar_dipole_snr(s)) is not None
        ),
        key=lambda item: (item[0], item[2]),
    )
    if not valid:
        return []

    eff_bins = min(n_bins, max(1, len(valid) // max(1, min_bin_points)))
    chunks = [list(c) for c in np.array_split(np.arange(len(valid)), eff_bins) if len(c) > 0]

    bins: list[ResidualDipoleGBin] = []
    prev_max: float | None = None
    for idx, chunk in enumerate(chunks):
        g_vals = [valid[int(i)][0] for i in chunk]
        snrs = np.asarray([valid[int(i)][1] for i in chunk], dtype=np.float64)
        p95 = max(min_p95_snr, float(np.percentile(snrs, 95.0)))

        g_lo = g_vals[0] - 0.5 if idx == 0 else (prev_max if prev_max is not None else g_vals[0])
        if idx == len(chunks) - 1:
            g_hi = max(g_vals[-1] + 0.5, g_lo + 0.1)
        else:
            next_first_g = valid[int(chunks[idx + 1][0])][0]
            g_hi = max(0.5 * (g_vals[-1] + next_first_g), g_lo + 0.05)

        g_lo_r = round(g_lo, 4)
        g_hi_r = round(max(g_hi, g_lo_r + 0.05), 4)
        prev_max = g_hi_r
        bins.append(
            ResidualDipoleGBin(
                g_min=g_lo_r,
                g_max=g_hi_r,
                p95_peak_snr=round(p95, 6),
            )
        )
    return bins


def fit_variability_control_ref(
    samples: Sequence[ControlCalibrationSample],
    *,
    min_epochs_clean: int = 10,
    min_baseline_years: float = 1.0,
) -> VariabilityControlRef:
    """Build empirical NEOWISE Stetson J and |slope| CDF samples and p99 thresholds."""
    stetson_vals: list[float] = []
    w1_abs_vals: list[float] = []
    w2_abs_vals: list[float] = []

    unvetoed = [s for s in samples if not s.is_hard_vetoed]
    pool = unvetoed if unvetoed else list(samples)
    for sample in pool:
        if sample.n_epochs_clean is not None and sample.n_epochs_clean < min_epochs_clean:
            continue
        if sample.baseline_years is not None and sample.baseline_years < min_baseline_years:
            continue
        if sample.stetson_j_w1_w2 is not None and math.isfinite(sample.stetson_j_w1_w2):
            stetson_vals.append(round(float(sample.stetson_j_w1_w2), 6))
        if sample.w1_slope_mag_yr is not None and math.isfinite(sample.w1_slope_mag_yr):
            w1_abs_vals.append(round(abs(float(sample.w1_slope_mag_yr)), 6))
        if sample.w2_slope_mag_yr is not None and math.isfinite(sample.w2_slope_mag_yr):
            w2_abs_vals.append(round(abs(float(sample.w2_slope_mag_yr)), 6))

    stetson_sorted = sorted(stetson_vals)
    w1_sorted = sorted(w1_abs_vals)
    w2_sorted = sorted(w2_abs_vals)

    stetson_p99 = (
        round(float(np.percentile(np.asarray(stetson_sorted, dtype=np.float64), 99.0)), 6)
        if stetson_sorted
        else None
    )
    w1_p99 = (
        round(float(np.percentile(np.asarray(w1_sorted, dtype=np.float64), 99.0)), 6)
        if w1_sorted
        else None
    )
    w2_p99 = (
        round(float(np.percentile(np.asarray(w2_sorted, dtype=np.float64), 99.0)), 6)
        if w2_sorted
        else None
    )

    return VariabilityControlRef(
        stetson_j_samples=stetson_sorted,
        w1_abs_slope_samples=w1_sorted,
        w2_abs_slope_samples=w2_sorted,
        stetson_j_p99=stetson_p99,
        w1_abs_slope_p99=w1_p99,
        w2_abs_slope_p99=w2_p99,
    )


def fit_calibration_reference(
    samples: Sequence[ControlCalibrationSample],
    *,
    cohort_id: str = "control_calibrate",
    expected_split: str | None = "calibrate",
    n_color_knots: int = 5,
    n_dipole_g_bins: int = 4,
    min_bin_points: int = 5,
    min_epochs_clean: int = 10,
    min_baseline_years: float = 1.0,
) -> CalibrationReference:
    """Fit a frozen ``CalibrationReference`` strictly from a clean calibration control cohort."""
    validate_control_only_cohort(samples, expected_split=expected_split)
    ordered = sorted(samples, key=lambda s: s.candidate_id)

    color_locus = fit_color_locus(ordered, n_knots=n_color_knots, min_bin_points=min_bin_points)
    dipole_bins = fit_residual_dipole_g_bins(
        ordered, n_bins=n_dipole_g_bins, min_bin_points=min_bin_points
    )
    var_ref = fit_variability_control_ref(
        ordered,
        min_epochs_clean=min_epochs_clean,
        min_baseline_years=min_baseline_years,
    )

    ids_blob = json.dumps([s.candidate_id for s in ordered], allow_nan=False).encode("utf-8")
    ids_sha = hashlib.sha256(ids_blob).hexdigest()
    n_color = sum(
        1
        for s in ordered
        if s.bp_rp is not None
        and s.w1_mag is not None
        and (s.ks_mag is not None or s.w3_mag is not None)
    )
    n_w3 = sum(1 for s in ordered if _is_clean_w3_photosphere(s))
    n_dipole = sum(
        1
        for s in ordered
        if not s.is_hard_vetoed
        and s.g_mag is not None
        and _effective_bipolar_dipole_snr(s) is not None
    )

    summary = CalibrationCohortSummary(
        cohort_id=cohort_id,
        n_controls=len(ordered),
        n_color_locus_stars=n_color,
        n_w3_detected_stars=n_w3,
        n_dipole_stars=n_dipole,
        n_variability_stars=len(var_ref.stetson_j_samples),
        candidate_ids_sha256=ids_sha,
    )
    return CalibrationReference(
        color_locus=color_locus,
        residual_dipole_g_bins=dipole_bins,
        variability_control_ref=var_ref,
        cohort_summary=summary,
    )


def clopper_pearson_interval(
    k: int,
    n: int,
    *,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Return exact two-sided Clopper-Pearson binomial confidence interval ``(lower, upper)``."""
    if isinstance(k, bool) or isinstance(n, bool) or n < 1 or k < 0 or k > n:
        msg = f"Require integer 0 <= k <= n with n >= 1; got k={k!r}, n={n!r}."
        raise ValueError(msg)
    if not (0.0 < confidence < 1.0) or not math.isfinite(confidence):
        msg = f"confidence must be in (0, 1), got {confidence!r}."
        raise ValueError(msg)
    alpha = 1.0 - confidence
    lower = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    upper = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return max(0.0, min(lower, 1.0)), max(0.0, min(upper, 1.0))


def clopper_pearson_upper_bound(
    k: int,
    n: int,
    *,
    confidence: float = 0.95,
    one_sided: bool = True,
) -> float:
    """Return exact Clopper-Pearson upper confidence bound (one-sided by default)."""
    if isinstance(k, bool) or isinstance(n, bool) or n < 1 or k < 0 or k > n:
        msg = f"Require integer 0 <= k <= n with n >= 1; got k={k!r}, n={n!r}."
        raise ValueError(msg)
    if not (0.0 < confidence < 1.0) or not math.isfinite(confidence):
        msg = f"confidence must be in (0, 1), got {confidence!r}."
        raise ValueError(msg)
    if k == n:
        return 1.0
    if one_sided:
        return max(0.0, min(float(beta_dist.ppf(confidence, k + 1, n - k)), 1.0))
    _, upper_two = clopper_pearson_interval(k, n, confidence=confidence)
    return upper_two


def summarize_false_positive_rate(
    k: int,
    n: int,
    *,
    confidence: float = 0.95,
) -> ClopperPearsonSummary:
    """Compute empirical false-positive rate ``k / n`` and Clopper-Pearson upper bounds."""
    lo_two, hi_two = clopper_pearson_interval(k, n, confidence=confidence)
    hi_one = clopper_pearson_upper_bound(k, n, confidence=confidence, one_sided=True)
    return ClopperPearsonSummary(
        k=k,
        n=n,
        rate=round(k / n, 6),
        confidence=confidence,
        upper_one_sided=round(hi_one, 6),
        lower_two_sided=round(lo_two, 6),
        upper_two_sided=round(hi_two, 6),
    )


def load_calibration_reference(
    source: CalibrationReference | Mapping[str, Any] | str | Path,
) -> CalibrationReference:
    """Load and validate a frozen ``CalibrationReference`` from a model, dict, or JSON path."""
    if isinstance(source, CalibrationReference):
        return source
    if isinstance(source, Mapping):
        return CalibrationReference.model_validate(dict(source))
    path = Path(source)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return CalibrationReference.model_validate(raw)


def save_calibration_reference(ref: CalibrationReference, path: str | Path) -> Path:
    """Write ``ref`` to ``path`` in canonical deterministic JSON (``allow_nan=False``)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        ref.model_dump(mode="json", exclude_none=True), allow_nan=False, sort_keys=True, indent=2
    )
    out_path.write_text(text + "\n", encoding="utf-8")
    return out_path


def _first_record(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {}
    recs = payload.get("records")
    if isinstance(recs, list) and recs and isinstance(recs[0], dict):
        return dict(recs[0])
    return {}


def _read_raw_json(
    artifact_store: ArtifactStore,
    run_id: str,
    candidate_id: str,
    plugin_name: str,
) -> dict[str, Any] | None:
    uri = artifact_store.resolve_uri(run_id, f"{candidate_id}/raw/{plugin_name}.json")
    if not artifact_store.exists(uri):
        return None
    return artifact_store.read_json(uri)


def _detect_raw_control_hard_veto(
    *,
    gaia_rec: Mapping[str, Any],
    neo_rec: Mapping[str, Any],
    allwise: Mapping[str, Any],
    leg_rec: Mapping[str, Any],
    rad_rec: Mapping[str, Any],
    meta: Mapping[str, Any],
    ph_qual: str | None,
) -> bool:
    """Return True when raw Plane A control diagnostics trigger any calibrated hard veto."""
    raw_cc: Any = None
    for src in (neo_rec, allwise, meta):
        candidate_cc = src.get("cc_flags")
        if candidate_cc not in (None, ""):
            raw_cc = candidate_cc
            break
    if raw_cc is not None:
        cc_text = "0000" if str(raw_cc).strip() == "0" else str(raw_cc).strip()
        if len(cc_text) == 4:
            for idx, ch in enumerate(cc_text):
                if (
                    ph_qual is not None
                    and len(ph_qual) > idx
                    and ph_qual[idx].upper() in WISE_NON_DETECTION_QUAL
                ):
                    continue
                if ch.upper() in _HARD_WISE_CC_CODES:
                    return True

    ext_flg = _finite_int(
        neo_rec.get("ext_flg")
        if neo_rec.get("ext_flg") is not None
        else (
            allwise.get("ext_flg") if allwise.get("ext_flg") is not None else meta.get("ext_flag")
        )
    )
    if ext_flg is not None and ext_flg >= 2:
        return True

    unwise_shift = _first_finite_float(
        neo_rec.get("unwise_w2_minus_w1_arcsec"),
        meta.get("unwise_w2_minus_w1_arcsec"),
    )
    unwise_sig = _first_finite_float(
        neo_rec.get("unwise_w2_minus_w1_sigma"),
        meta.get("unwise_w2_minus_w1_sigma"),
    )
    if (
        unwise_shift is not None
        and unwise_sig is not None
        and unwise_shift >= 0.15
        and unwise_sig >= 3.0
    ):
        return True

    snr_5as = _first_finite_float(
        rad_rec.get("peak_snr_5arcsec"),
        rad_rec.get("radio_peak_snr_5arcsec"),
        meta.get("radio_peak_snr_5arcsec"),
    )
    if snr_5as is not None:
        if snr_5as >= 5.0:
            return True
    elif bool(rad_rec.get("radio_detected_5sigma")):
        rad_off = _finite_float(rad_rec.get("peak_offset_arcsec"))
        if rad_off is None or rad_off <= 5.0:
            return True

    nb3 = _finite_float(gaia_rec.get("neighbor_flux_ratio_3arcsec"))
    if nb3 is not None and nb3 >= 0.05:
        return True

    if bool(leg_rec.get("euclid_mer_neighbor_within_1p5arcsec")):
        return True

    ruwe = _first_finite_float(gaia_rec.get("ruwe"), meta.get("ruwe"))
    if ruwe is not None and ruwe >= 2.5:
        return True

    ipd = _first_finite_float(gaia_rec.get("ipd_frac_multi_peak"), meta.get("ipd_frac_multi_peak"))
    return ipd is not None and ipd >= 10.0


def extract_calibration_samples(
    candidates: Sequence[CandidateRecord],
    artifact_store: ArtifactStore,
    run_id: str,
    *,
    staged_input_dir: Path | None = None,
    packets: Mapping[str, EvidencePacket] | None = None,
) -> list[ControlCalibrationSample]:
    """Extract deterministic ``ControlCalibrationSample`` records from harvested Plane A/B data."""
    out: list[ControlCalibrationSample] = []
    for cand in candidates:
        meta = cand.metadata
        pkt = packets.get(cand.candidate_id) if packets is not None else None
        gaia_rec = _first_record(
            _read_raw_json(artifact_store, run_id, cand.candidate_id, "gaia_dr4")
        )
        neo_rec = _first_record(
            _read_raw_json(artifact_store, run_id, cand.candidate_id, "neowise")
        )
        leg_rec = _first_record(
            _read_raw_json(artifact_store, run_id, cand.candidate_id, "legacy_dr10")
        )
        rad_rec = _first_record(
            _read_raw_json(artifact_store, run_id, cand.candidate_id, "radio_cutout")
        )
        allwise = dict(neo_rec["allwise"]) if isinstance(neo_rec.get("allwise"), dict) else {}
        lc_stats = (
            dict(neo_rec["lightcurve_stats"])
            if isinstance(neo_rec.get("lightcurve_stats"), dict)
            else {}
        )

        g_mag = _first_finite_float(
            gaia_rec.get("phot_g_mean_mag"),
            meta.get("phot_g_mean_mag"),
        )
        bp_rp = _first_finite_float(gaia_rec.get("bp_rp"), meta.get("bp_rp"))

        ks_mag: float | None = None
        for source in (allwise, neo_rec, gaia_rec, meta):
            for key in ("ks_m", "k_m", "k_m_2mass"):
                ks_mag = _finite_float(source.get(key))
                if ks_mag is not None:
                    break
            if ks_mag is not None:
                break

        raw_ph_qual = neo_rec.get("ph_qual") or allwise.get("ph_qual") or meta.get("ph_qual")
        cleaned_ph_qual = (
            str(raw_ph_qual).strip().upper()
            if isinstance(raw_ph_qual, str) and raw_ph_qual.strip()
            else None
        )
        ph_qual = (
            cleaned_ph_qual if (cleaned_ph_qual is not None and len(cleaned_ph_qual) == 4) else None
        )

        w1_err = _first_finite_float(
            allwise.get("w1sigmpro"),
            neo_rec.get("w1sigmpro"),
            meta.get("w1sigmpro"),
            meta.get("w1mpro_error"),
        )
        w1_raw = _first_finite_float(
            neo_rec.get("w1mpro"),
            allwise.get("w1mpro"),
            lc_stats.get("w1_weighted_mean_mag"),
            meta.get("w1mpro"),
        )
        w1_mag = w1_raw if (w1_raw is not None and is_wise_detection(ph_qual, 0, w1_err)) else None

        w2_err = _first_finite_float(
            allwise.get("w2sigmpro"),
            neo_rec.get("w2sigmpro"),
            meta.get("w2sigmpro"),
            meta.get("w2mpro_error"),
        )
        w2_raw = _first_finite_float(
            neo_rec.get("w2mpro"),
            allwise.get("w2mpro"),
            lc_stats.get("w2_weighted_mean_mag"),
            meta.get("w2mpro"),
        )
        w2_mag = w2_raw if (w2_raw is not None and is_wise_detection(ph_qual, 1, w2_err)) else None

        w3_err = _first_finite_float(
            allwise.get("w3sigmpro"),
            neo_rec.get("w3sigmpro"),
            meta.get("w3sigmpro"),
            meta.get("w3mpro_error"),
        )
        w3_snr = _first_finite_float(
            allwise.get("w3snr"),
            neo_rec.get("w3snr"),
            meta.get("w3_snr"),
            meta.get("w3snr"),
        )
        if w3_snr is None and w3_err is not None and w3_err > 0.0:
            w3_snr = FLUX_TO_MAG_ERR_FACTOR / w3_err
        w3_raw = _first_finite_float(
            neo_rec.get("w3mpro"),
            allwise.get("w3mpro"),
            meta.get("w3mpro"),
        )
        w3_is_ab = is_wise_detection(
            ph_qual,
            2,
            w3_err,
            allowed_qual=WISE_SNR3_PH_QUAL,
            require_ph_qual=True,
        ) and (w3_snr is None or w3_snr >= 3.0)
        w3_mag = w3_raw if (w3_raw is not None and w3_is_ab) else None

        if pkt is not None:
            is_hard_vetoed = any(r.triggered_mimic for r in pkt.falsifier_results)
            has_sed_excess = "sed_grid_bic:EXCESS_REQUIRED" in pkt.flags
        else:
            is_hard_vetoed = _detect_raw_control_hard_veto(
                gaia_rec=gaia_rec,
                neo_rec=neo_rec,
                allwise=allwise,
                leg_rec=leg_rec,
                rad_rec=rad_rec,
                meta=meta,
                ph_qual=ph_qual,
            )
            has_sed_excess = False
            if staged_input_dir is not None:
                phot_file = staged_input_dir / cand.candidate_id / PHOTOMETRY_FILE
                if phot_file.is_file():
                    try:
                        raw_phot = json.loads(phot_file.read_text(encoding="utf-8"))
                        phot_pts = (
                            raw_phot.get("photometry") if isinstance(raw_phot, dict) else raw_phot
                        )
                        if isinstance(phot_pts, list) and len(phot_pts) >= 5:
                            sed_out = fit_sed_grid_bic(
                                SedInput(
                                    candidate_id=cand.candidate_id,
                                    photometry=phot_pts,
                                    compare_mimic_models=False,
                                    calibration_mode=True,
                                    bp_rp=bp_rp
                                    if bp_rp is not None and -1.0 <= bp_rp <= 6.0
                                    else None,
                                )
                            )
                            has_sed_excess = "EXCESS_REQUIRED" in sed_out.flags
                    except Exception:
                        pass

        resid_snr: float | None = None
        resid_bipolar: bool | None = None
        if pkt is not None and "hotdog_blend_prior.residual_peak_snr" in pkt.metrics:
            resid_snr = _finite_float(pkt.metrics.get("hotdog_blend_prior.residual_peak_snr"))
            raw_bip = _finite_float(
                pkt.metrics.get("hotdog_blend_prior.residual_is_bipolar_dipole")
            )
            if raw_bip is not None:
                resid_bipolar = raw_bip >= 0.5
        elif staged_input_dir is not None:
            cand_dir = staged_input_dir / cand.candidate_id
            if cand_dir.is_dir():
                resid_files = sorted(
                    p
                    for p in cand_dir.glob(f"*{CUTOUT_SUFFIX}")
                    if p.is_file() and "resid" in p.name.lower()
                )
                if resid_files:
                    dipoles = []
                    for r_path in resid_files:
                        band = r_path.name[: -len(CUTOUT_SUFFIX)]
                        scale = infer_pixel_scale_arcsec(band, r_path)
                        dipoles.append(
                            measure_residual_dipole(
                                load_cutout(r_path),
                                radius_arcsec=DEFAULT_OPTICAL_OUTER_RADIUS_ARCSEC,
                                pixel_scale_arcsec=scale,
                                core_mask_radius_arcsec=DEFAULT_RESIDUAL_CORE_MASK_RADIUS_ARCSEC,
                            )
                        )
                    if dipoles:
                        bipolar_dipoles = [d for d in dipoles if d.is_bipolar_dipole]
                        strongest = max(bipolar_dipoles or dipoles, key=lambda d: d.peak_snr)
                        resid_snr = strongest.peak_snr
                        resid_bipolar = strongest.is_bipolar_dipole

        stetson_j: float | None = None
        w1_slope: float | None = None
        w2_slope: float | None = None
        baseline: float | None = None
        n_clean: int | None = None
        if pkt is not None and any(k.startswith("variability.") for k in pkt.metrics):
            stetson_j = _finite_float(pkt.metrics.get("variability.stetson_j_w1_w2"))
            w1_slope = _finite_float(pkt.metrics.get("variability.w1_slope_mag_yr"))
            w2_slope = _finite_float(pkt.metrics.get("variability.w2_slope_mag_yr"))
            baseline = _finite_float(pkt.metrics.get("variability.baseline_years"))
            n_clean = _finite_int(pkt.metrics.get("variability.n_epochs_clean"))
        else:
            var_eval = None
            if staged_input_dir is not None:
                cand_dir = staged_input_dir / cand.candidate_id
                if (cand_dir / VARIABILITY_FILE).is_file():
                    try:
                        loaded_var = load_variability(cand_dir)
                        if loaded_var is not None:
                            var_eval = evaluate_variability(loaded_var)
                    except Exception:
                        var_eval = None
            if var_eval is None:
                raw_epochs = neo_rec.get("epochs")
                if not isinstance(raw_epochs, list):
                    raw_epochs = lc_stats.get("epochs")
                if isinstance(raw_epochs, list) and raw_epochs:
                    try:
                        var_eval = evaluate_variability(
                            VariabilityPayload.model_validate(
                                {
                                    "epochs": raw_epochs,
                                    "mad_clip_sigma": DEFAULT_MAD_CLIP_SIGMA,
                                }
                            )
                        )
                    except Exception:
                        var_eval = None

            if var_eval is not None:
                stetson_j = var_eval.stetson_j_w1_w2
                w1_slope = var_eval.w1_slope_mag_yr
                w2_slope = var_eval.w2_slope_mag_yr
                baseline = var_eval.baseline_years
                n_clean = var_eval.n_epochs_clean
            else:
                stetson_j = _finite_float(neo_rec.get("stetson_j_w1_w2"))
                if stetson_j is None:
                    stetson_j = _finite_float(lc_stats.get("stetson_j_w1_w2"))
                w1_slope = _finite_float(neo_rec.get("w1_slope_mag_yr"))
                if w1_slope is None:
                    w1_slope = _finite_float(lc_stats.get("w1_slope_mag_yr"))
                w2_slope = _finite_float(neo_rec.get("w2_slope_mag_yr"))
                if w2_slope is None:
                    w2_slope = _finite_float(lc_stats.get("w2_slope_mag_yr"))
                baseline = _finite_float(lc_stats.get("baseline_years"))
                if baseline is None:
                    baseline = _finite_float(neo_rec.get("baseline_years"))
                n_clean = _finite_int(lc_stats.get("n_epochs_clean"))
                if n_clean is None:
                    n_clean = _finite_int(neo_rec.get("n_epochs_clean"))

        raw_split = meta.get("split")
        split_str = (
            str(raw_split).strip() if isinstance(raw_split, str) and raw_split.strip() else None
        )

        out.append(
            ControlCalibrationSample(
                candidate_id=cand.candidate_id,
                source_catalog=cand.source_catalog,
                split=split_str,
                bp_rp=bp_rp if bp_rp is not None and -1.0 <= bp_rp <= 6.0 else None,
                g_mag=g_mag if g_mag is not None and -5.0 <= g_mag <= 30.0 else None,
                ks_mag=ks_mag,
                w1_mag=w1_mag,
                w2_mag=w2_mag,
                w3_mag=w3_mag,
                wise_ph_qual=ph_qual,
                w3_snr=round(w3_snr, 4) if (w3_snr is not None and w3_snr >= 0.0) else None,
                is_hard_vetoed=is_hard_vetoed,
                has_sed_excess=has_sed_excess,
                residual_peak_snr=resid_snr,
                residual_is_bipolar_dipole=resid_bipolar,
                stetson_j_w1_w2=stetson_j,
                w1_slope_mag_yr=w1_slope,
                w2_slope_mag_yr=w2_slope,
                baseline_years=baseline
                if baseline is not None and 0.0 <= baseline <= 50.0
                else None,
                n_epochs_clean=n_clean if n_clean is not None and n_clean >= 0 else None,
            )
        )
    return out


__all__ = [
    "DEFAULT_MIN_DIPOLE_P95_SNR",
    "MAX_W1_W3_PHOTOSPHERE_DEVIATION_MAG",
    "WISE_NON_DETECTION_QUAL",
    "WISE_SNR3_PH_QUAL",
    "CalibrationCohortSummary",
    "CalibrationReference",
    "ClopperPearsonSummary",
    "ControlCalibrationSample",
    "clopper_pearson_interval",
    "clopper_pearson_upper_bound",
    "extract_calibration_samples",
    "fit_calibration_reference",
    "fit_color_locus",
    "fit_residual_dipole_g_bins",
    "fit_variability_control_ref",
    "is_wise_detection",
    "load_calibration_reference",
    "save_calibration_reference",
    "summarize_false_positive_rate",
    "validate_control_only_cohort",
]
