"""Offline NEOWISE 10.6-year correlated variability and empirical percentile scoring.

All calculations run strictly offline in Plane B. Linear slopes are ranked solely against
empirical control distributions (``stetson_j_pct``, ``w1_slope_pct``, ``w2_slope_pct``)
and never reported as formal per-epoch slope sigmas.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from astrav.guardrails import VARIABILITY_FILE

DAYS_PER_JULIAN_YEAR = 365.25
DEFAULT_STETSON_J_P99_THRESHOLD = 0.50
_EB_CLASS_TOKENS: frozenset[str] = frozenset({"EB", "EA", "EW", "ECL", "ECLIPSING_BINARY"})


class VariabilityEpoch(BaseModel):
    """One cleaned single-exposure NEOWISE epoch for offline Stetson J and slope checks."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    mjd: float = Field(ge=40000.0, le=80000.0)
    w1_mag: float | None = None
    w1_err: float | None = Field(default=None, gt=0.0)
    w2_mag: float | None = None
    w2_err: float | None = Field(default=None, gt=0.0)


class VariabilityControlRef(BaseModel):
    """Frozen empirical control distributions or p99 cutoffs for percentile ranking."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    stetson_j_samples: list[float] = Field(default_factory=list)
    w1_abs_slope_samples: list[float] = Field(default_factory=list)
    w2_abs_slope_samples: list[float] = Field(default_factory=list)
    stetson_j_p99: float | None = None
    w1_abs_slope_p99: float | None = Field(default=None, ge=0.0)
    w2_abs_slope_p99: float | None = Field(default=None, ge=0.0)


class VariabilityPayload(BaseModel):
    """Optional ``variability.json`` input schema staged by Plane A for Plane B."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    stetson_j_w1_w2: float | None = None
    w1_slope_mag_yr: float | None = None
    w2_slope_mag_yr: float | None = None
    baseline_years: float | None = Field(default=None, ge=0.0, le=50.0)
    n_epochs_clean: int | None = Field(default=None, ge=0)
    n_paired_epochs: int | None = Field(default=None, ge=0)
    epochs: list[VariabilityEpoch] | None = None

    stetson_j_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    w1_slope_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    w2_slope_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    control_ref: VariabilityControlRef | None = None
    stetson_j_p99_threshold: float = Field(default=DEFAULT_STETSON_J_P99_THRESHOLD)
    min_epochs_for_flag: int = Field(default=10, ge=2)
    min_baseline_years: float = Field(default=1.0, ge=0.0)

    gaia_phot_variable_flag: str | None = Field(default=None, max_length=64)
    gaia_phot_variable_best_class: str | None = Field(default=None, max_length=64)
    gaia_phot_variable_score: float | None = Field(default=None, ge=0.0, le=1.0)
    gaia_vari_eclipsing_binary: bool | None = None
    gaia_vari_rotation_modulation: bool | None = None
    varwise_is_eb: bool | None = None
    varwise_class: str | None = Field(default=None, max_length=64)


class VariabilityResult(BaseModel):
    """Validated variability metrics, empirical control percentiles, and flags."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    stetson_j_w1_w2: float | None = None
    w1_slope_mag_yr: float | None = None
    w2_slope_mag_yr: float | None = None
    baseline_years: float | None = None
    n_epochs_clean: int | None = None
    n_paired_epochs: int | None = None
    stetson_j_pct: float | None = None
    w1_slope_pct: float | None = None
    w2_slope_pct: float | None = None
    gaia_phot_variable_flag: str | None = None
    gaia_youth_activity_correlate: bool = False
    is_stetson_j_p99: bool = False
    variability_dust_claim_vetoed: bool = False
    metrics: dict[str, float] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)


def compute_stetson_j(
    w1_mags: Sequence[float],
    w1_errs: Sequence[float],
    w2_mags: Sequence[float],
    w2_errs: Sequence[float],
) -> float | None:
    """Compute correlated Stetson J across simultaneous W1 and W2 epochs."""
    paired = [
        (m1, e1, m2, e2)
        for m1, e1, m2, e2 in zip(w1_mags, w1_errs, w2_mags, w2_errs, strict=True)
        if (
            math.isfinite(m1)
            and math.isfinite(e1)
            and e1 > 0.0
            and math.isfinite(m2)
            and math.isfinite(e2)
            and e2 > 0.0
        )
    ]
    n = len(paired)
    if n < 2:
        return None
    m1_arr = np.array([p[0] for p in paired], dtype=np.float64)
    e1_arr = np.array([p[1] for p in paired], dtype=np.float64)
    m2_arr = np.array([p[2] for p in paired], dtype=np.float64)
    e2_arr = np.array([p[3] for p in paired], dtype=np.float64)
    w1 = 1.0 / (e1_arr * e1_arr)
    w2 = 1.0 / (e2_arr * e2_arr)
    mu1 = float(np.sum(w1 * m1_arr) / np.sum(w1))
    mu2 = float(np.sum(w2 * m2_arr) / np.sum(w2))
    scale = math.sqrt(float(n) / float(n - 1))
    d1 = scale * (m1_arr - mu1) / e1_arr
    d2 = scale * (m2_arr - mu2) / e2_arr
    prod = d1 * d2
    return float(np.mean(np.sign(prod) * np.sqrt(np.abs(prod))))


def compute_linear_slope_mag_yr(
    mjds: Sequence[float],
    mags: Sequence[float],
    errs: Sequence[float],
) -> float | None:
    """Compute weighted linear drift rate [mag/yr] (without formal per-epoch slope sigma)."""
    pts = [
        (t, m, e)
        for t, m, e in zip(mjds, mags, errs, strict=True)
        if math.isfinite(t) and math.isfinite(m) and math.isfinite(e) and e > 0.0
    ]
    if len(pts) < 2:
        return None
    t_arr = np.array([p[0] for p in pts], dtype=np.float64)
    m_arr = np.array([p[1] for p in pts], dtype=np.float64)
    e_arr = np.array([p[2] for p in pts], dtype=np.float64)
    w = 1.0 / (e_arr * e_arr)
    w_sum = float(np.sum(w))
    t_yr = (t_arr - float(np.mean(t_arr))) / DAYS_PER_JULIAN_YEAR
    s_x = float(np.sum(w * t_yr))
    s_xx = float(np.sum(w * t_yr * t_yr))
    s_y = float(np.sum(w * m_arr))
    s_xy = float(np.sum(w * t_yr * m_arr))
    denom = w_sum * s_xx - s_x * s_x
    if denom <= 1e-18:
        return None
    return float((w_sum * s_xy - s_x * s_y) / denom)


def empirical_percentile_rank(value: float, reference_samples: Sequence[float]) -> float:
    """Return empirical CDF percentile rank in ``[0.0, 100.0]`` against ``reference_samples``."""
    val = float(value)
    if not math.isfinite(val):
        msg = f"value must be finite, got {value!r}."
        raise ValueError(msg)
    clean = np.sort(
        np.array([float(x) for x in reference_samples if math.isfinite(float(x))], dtype=np.float64)
    )
    if clean.size == 0:
        msg = "reference_samples must contain at least one finite value."
        raise ValueError(msg)
    rank = int(np.searchsorted(clean, val, side="right"))
    pct = 100.0 * float(rank) / float(clean.size)
    return min(max(pct, 0.0), 100.0)


def _is_eb_class(varwise_class: str | None) -> bool:
    if not varwise_class:
        return False
    norm = varwise_class.strip().upper().replace(" ", "_")
    return norm in _EB_CLASS_TOKENS


def evaluate_variability(payload: VariabilityPayload) -> VariabilityResult:
    """Validate NEOWISE variability inputs, compute empirical control ranks, and emit flags."""
    stetson_j = payload.stetson_j_w1_w2
    w1_slope = payload.w1_slope_mag_yr
    w2_slope = payload.w2_slope_mag_yr
    baseline_years = payload.baseline_years
    n_epochs = payload.n_epochs_clean
    n_paired = payload.n_paired_epochs

    if payload.epochs:
        all_mjds: list[float] = []
        w1_t: list[float] = []
        w1_m: list[float] = []
        w1_e: list[float] = []
        w2_t: list[float] = []
        w2_m: list[float] = []
        w2_e: list[float] = []
        p_w1_m: list[float] = []
        p_w1_e: list[float] = []
        p_w2_m: list[float] = []
        p_w2_e: list[float] = []
        for ep in payload.epochs:
            has_w1 = ep.w1_mag is not None and ep.w1_err is not None
            has_w2 = ep.w2_mag is not None and ep.w2_err is not None
            if not (has_w1 or has_w2):
                continue
            all_mjds.append(ep.mjd)
            if has_w1 and ep.w1_mag is not None and ep.w1_err is not None:
                w1_t.append(ep.mjd)
                w1_m.append(ep.w1_mag)
                w1_e.append(ep.w1_err)
            if has_w2 and ep.w2_mag is not None and ep.w2_err is not None:
                w2_t.append(ep.mjd)
                w2_m.append(ep.w2_mag)
                w2_e.append(ep.w2_err)
            if (
                has_w1
                and has_w2
                and ep.w1_mag is not None
                and ep.w1_err is not None
                and ep.w2_mag is not None
                and ep.w2_err is not None
            ):
                p_w1_m.append(ep.w1_mag)
                p_w1_e.append(ep.w1_err)
                p_w2_m.append(ep.w2_mag)
                p_w2_e.append(ep.w2_err)
        if n_epochs is None:
            n_epochs = len(all_mjds)
        if n_paired is None:
            n_paired = len(p_w1_m)
        if baseline_years is None:
            baseline_years = (
                float((max(all_mjds) - min(all_mjds)) / DAYS_PER_JULIAN_YEAR)
                if len(all_mjds) >= 2
                else 0.0
            )
        if stetson_j is None:
            stetson_j = compute_stetson_j(p_w1_m, p_w1_e, p_w2_m, p_w2_e)
        if w1_slope is None:
            w1_slope = compute_linear_slope_mag_yr(w1_t, w1_m, w1_e)
        if w2_slope is None:
            w2_slope = compute_linear_slope_mag_yr(w2_t, w2_m, w2_e)

    ref = payload.control_ref
    stetson_j_pct = payload.stetson_j_pct
    if stetson_j_pct is None and stetson_j is not None and ref and ref.stetson_j_samples:
        stetson_j_pct = empirical_percentile_rank(stetson_j, ref.stetson_j_samples)

    w1_slope_pct = payload.w1_slope_pct
    if w1_slope_pct is None and w1_slope is not None and ref and ref.w1_abs_slope_samples:
        w1_slope_pct = empirical_percentile_rank(abs(w1_slope), ref.w1_abs_slope_samples)

    w2_slope_pct = payload.w2_slope_pct
    if w2_slope_pct is None and w2_slope is not None and ref and ref.w2_abs_slope_samples:
        w2_slope_pct = empirical_percentile_rank(abs(w2_slope), ref.w2_abs_slope_samples)

    epochs_sufficient = n_epochs is None or n_epochs >= payload.min_epochs_for_flag
    baseline_sufficient = baseline_years is None or baseline_years >= payload.min_baseline_years
    sampling_ok = epochs_sufficient and baseline_sufficient

    is_stetson_p99 = False
    if sampling_ok:
        if ref is not None and ref.stetson_j_p99 is not None and stetson_j is not None:
            is_stetson_p99 = stetson_j >= ref.stetson_j_p99
        elif stetson_j_pct is not None:
            is_stetson_p99 = stetson_j_pct >= 99.0
        elif stetson_j is not None:
            is_stetson_p99 = stetson_j >= payload.stetson_j_p99_threshold

    eb_non_dust = (
        payload.gaia_vari_eclipsing_binary is True
        or payload.varwise_is_eb is True
        or _is_eb_class(payload.varwise_class)
        or _is_eb_class(payload.gaia_phot_variable_best_class)
    )
    gaia_var_norm = (
        payload.gaia_phot_variable_flag.strip().upper()
        if payload.gaia_phot_variable_flag is not None
        else None
    )
    gaia_youth_activity = gaia_var_norm == "VARIABLE"

    flags: list[str] = []
    if is_stetson_p99:
        flags.append("VAR_STETSON_J_P99")
    if eb_non_dust:
        flags.append("VAR_EB_NON_DUST")
    if gaia_youth_activity:
        flags.append("VAR_GAIA_YOUTH_ACTIVITY_CORRELATE")
    if payload.gaia_vari_rotation_modulation is True:
        flags.append("VAR_GAIA_ROTATION_MODULATION_CORRELATE")

    metrics: dict[str, float] = {}
    numeric_fields: dict[str, float | int | None] = {
        "stetson_j_w1_w2": stetson_j,
        "w1_slope_mag_yr": w1_slope,
        "w2_slope_mag_yr": w2_slope,
        "baseline_years": baseline_years,
        "n_epochs_clean": n_epochs,
        "n_paired_epochs": n_paired,
        "stetson_j_pct": stetson_j_pct,
        "w1_slope_pct": w1_slope_pct,
        "w2_slope_pct": w2_slope_pct,
    }
    for key, val in numeric_fields.items():
        if val is not None:
            metrics[key] = float(val)

    if gaia_var_norm is not None:
        metrics["gaia_phot_variable"] = 1.0 if gaia_youth_activity else 0.0
    if payload.gaia_phot_variable_score is not None:
        metrics["gaia_phot_variable_score"] = float(payload.gaia_phot_variable_score)
    if payload.gaia_vari_rotation_modulation is not None:
        metrics["gaia_vari_rotation_modulation"] = (
            1.0 if payload.gaia_vari_rotation_modulation else 0.0
        )
    metrics["is_stetson_j_p99"] = 1.0 if is_stetson_p99 else 0.0
    metrics["variability_dust_claim_vetoed"] = 1.0 if eb_non_dust else 0.0

    return VariabilityResult(
        stetson_j_w1_w2=stetson_j,
        w1_slope_mag_yr=w1_slope,
        w2_slope_mag_yr=w2_slope,
        baseline_years=baseline_years,
        n_epochs_clean=n_epochs,
        n_paired_epochs=n_paired,
        stetson_j_pct=stetson_j_pct,
        w1_slope_pct=w1_slope_pct,
        w2_slope_pct=w2_slope_pct,
        gaia_phot_variable_flag=payload.gaia_phot_variable_flag,
        gaia_youth_activity_correlate=gaia_youth_activity,
        is_stetson_j_p99=is_stetson_p99,
        variability_dust_claim_vetoed=eb_non_dust,
        metrics=metrics,
        flags=sorted(flags),
    )


def load_variability(artifact_dir: Path) -> VariabilityPayload | None:
    """Load optional ``variability.json`` from ``artifact_dir`` when present."""
    path = artifact_dir / VARIABILITY_FILE
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return VariabilityPayload.model_validate(raw)


__all__ = [
    "DAYS_PER_JULIAN_YEAR",
    "DEFAULT_STETSON_J_P99_THRESHOLD",
    "VARIABILITY_FILE",
    "VariabilityControlRef",
    "VariabilityEpoch",
    "VariabilityPayload",
    "VariabilityResult",
    "compute_linear_slope_mag_yr",
    "compute_stetson_j",
    "empirical_percentile_rank",
    "evaluate_variability",
    "load_variability",
]
