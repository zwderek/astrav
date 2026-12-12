"""Grid-BIC SED falsifier and ``scipy.optimize`` multi-model comparison.

Baseline two-model grid test (backward-compatible with ``smoke_3star``):
- Model 1 (photosphere): one Planck component ``a * B_nu(T_star)`` (k = 2).
- Model 2 (photosphere + warm excess): ``a * B_nu(T_star) + b * B_nu(T_dust)`` (k = 4).

Extended M2 multi-model comparison (``compare_sed_models``, or enabled via optional
``compare_mimic_models: true`` in ``photometry.json``) refines four physical models
with deterministic grid-seeded ``scipy.optimize.least_squares`` + ``scipy.optimize.nnls``:
- ``Photosphere`` (k = 2): single stellar blackbody.
- ``Star+Disk`` (k = 4): stellar photosphere + warm/cool dust disk (50-1000 K).
- ``Star+HotDOG`` (k = 5): stellar photosphere + obscured power-law Hot DOG continuum.
- ``Star+Binary`` (k = 4): primary photosphere + cooler stellar/substellar companion (1200-4500 K).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from scipy import optimize

from astrav.core.schemas import CandidateRecord, FalsifierOutput
from astrav.core.tools import ToolSpec
from astrav.guardrails import PHOTOMETRY_FILE
from astrav.guardrails.photometry import MagSystem, convert_magnitude_point

FloatArray = npt.NDArray[np.float64]
SedModelName = Literal["Photosphere", "Star+Disk", "Star+HotDOG", "Star+Binary"]

HC_OVER_K_UM_K = 14387.768775039337
"""Second radiation constant ``h c / k`` in micrometre kelvin."""

T_STAR_GRID_K: FloatArray = np.arange(2500.0, 12000.0 + 1.0, 100.0, dtype=np.float64)
T_DUST_GRID_K: FloatArray = np.arange(50.0, 1500.0 + 1.0, 25.0, dtype=np.float64)
T_DISK_OPT_BOUNDS_K: tuple[float, float] = (50.0, 1000.0)
T_COMPANION_GRID_K: FloatArray = np.arange(1200.0, 4500.0 + 1.0, 150.0, dtype=np.float64)
T_COMPANION_BOUNDS_K: tuple[float, float] = (1200.0, 4500.0)
HOTDOG_ALPHA_GRID: FloatArray = np.array([1.2, 2.0, 2.8, 3.8], dtype=np.float64)
HOTDOG_LAMBDA_C_GRID_UM: FloatArray = np.array([2.4, 3.5, 5.0, 7.0], dtype=np.float64)
HOTDOG_ALPHA_BOUNDS: tuple[float, float] = (0.8, 5.0)
HOTDOG_LAMBDA_C_BOUNDS_UM: tuple[float, float] = (2.0, 8.0)
HOTDOG_REF_LAMBDA_UM = 12.0
MIN_BANDS_FOR_EXCESS_FIT = 5


class PhotometryPoint(BaseModel):
    """One broadband flux density measurement (direct mJy or AB/Vega magnitude)."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    band: str = Field(min_length=1, max_length=32)
    wavelength_um: float = Field(gt=0.1, le=1000.0)
    flux_mjy: float
    flux_err_mjy: float = Field(gt=0.0)

    @model_validator(mode="before")
    @classmethod
    def _convert_magnitude_if_needed(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if "flux_mjy" in data and "flux_err_mjy" in data:
            return data
        if "mag" in data and "mag_err" in data and "mag_system" in data:
            mag_system: MagSystem = data["mag_system"]
            if mag_system not in ("AB", "Vega"):
                msg = f"mag_system must be 'AB' or 'Vega', got {mag_system!r}"
                raise ValueError(msg)
            converted = convert_magnitude_point(
                band=str(data["band"]),
                wavelength_um=float(data["wavelength_um"]),
                mag=float(data["mag"]),
                mag_err=float(data["mag_err"]),
                mag_system=mag_system,
                offset_ab_minus_vega=(
                    float(data["ab_minus_vega_offset"])
                    if data.get("ab_minus_vega_offset") is not None
                    else None
                ),
            )
            return {
                "band": converted.band,
                "wavelength_um": converted.wavelength_um,
                "flux_mjy": converted.flux_mjy,
                "flux_err_mjy": converted.flux_err_mjy,
            }
        return data


class SedInput(BaseModel):
    """Tool input for ``sed_grid_bic``."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    candidate_id: str = Field(min_length=1)
    photometry: list[PhotometryPoint] = Field(min_length=3, max_length=64)
    delta_bic_threshold: float = Field(default=10.0, gt=0.0, le=1000.0)
    waste_heat_t_min_k: float = Field(default=100.0, gt=0.0)
    waste_heat_t_max_k: float = Field(default=700.0, gt=0.0)
    compare_mimic_models: bool = Field(default=False)

    @model_validator(mode="after")
    def _check_window(self) -> SedInput:
        if self.waste_heat_t_min_k >= self.waste_heat_t_max_k:
            msg = "waste_heat_t_min_k must be below waste_heat_t_max_k."
            raise ValueError(msg)
        return self


class SedModelFit(BaseModel):
    """Best-fit chi-squared, BIC, and parameters for one SED model family."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    model_name: SedModelName
    n_params: int = Field(ge=1)
    chi2: float = Field(ge=0.0)
    bic: float
    params: dict[str, float] = Field(default_factory=dict)


class SedModelComparison(BaseModel):
    """Grid-seeded ``scipy.optimize`` BIC comparison across four physical SED families."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    candidate_id: str = Field(min_length=1)
    n_bands: int = Field(ge=3)
    photosphere: SedModelFit
    star_disk: SedModelFit
    star_hotdog: SedModelFit
    star_binary: SedModelFit
    best_model: SedModelName
    delta_bic_disk_vs_photosphere: float
    delta_bic_disk_vs_hotdog: float
    delta_bic_disk_vs_binary: float


def planck_shape(wavelength_um: npt.ArrayLike, temperature_k: npt.ArrayLike) -> FloatArray:
    """Return ``B_nu`` up to a constant factor, broadcast over wavelength and temperature.

    Uses ``lambda^-3 * exp(-x) / (1 - exp(-x))`` with ``x = hc / (lambda k T)``, which is
    overflow-free for large ``x``.
    """
    lam = np.asarray(wavelength_um, dtype=np.float64)
    temp = np.asarray(temperature_k, dtype=np.float64)
    x = HC_OVER_K_UM_K / (lam * temp)
    with np.errstate(under="ignore", over="ignore"):
        return np.asarray(lam**-3 * np.exp(-x) / -np.expm1(-x), dtype=np.float64)


def hotdog_shape(
    wavelength_um: npt.ArrayLike,
    alpha: float,
    lambda_c_um: float,
) -> FloatArray:
    """Return obscured Hot DOG mid-IR template ``(lam / 12)^alpha * exp(-(lam_c / lam)^2)``."""
    lam = np.asarray(wavelength_um, dtype=np.float64)
    with np.errstate(under="ignore", over="ignore"):
        raw = np.power(lam / HOTDOG_REF_LAMBDA_UM, alpha) * np.exp(-((lambda_c_um / lam) ** 2))
    arr = np.asarray(raw, dtype=np.float64)
    peak = float(np.max(arr)) if arr.size else 0.0
    return arr / peak if peak > 0.0 else arr


def _normalised_templates(
    wavelength_um: FloatArray, grid_k: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return ``(templates[n_band, n_temp] / column_max, column_max)``."""
    raw = planck_shape(wavelength_um[:, None], grid_k[None, :])
    peak = raw.max(axis=0)
    safe = np.where(peak > 0.0, peak, 1.0)
    return raw / safe, safe


def _normalised_vector(vec: FloatArray) -> FloatArray:
    peak = float(np.max(vec)) if vec.size else 0.0
    return vec / peak if peak > 0.0 else vec


def _weighted_nnls_residuals(
    design: FloatArray,
    flux: FloatArray,
    inv_err: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Solve non-negative weighted least squares via ``scipy.optimize.nnls``."""
    w_design = design * inv_err[:, None]
    w_flux = flux * inv_err
    coefs, _ = optimize.nnls(w_design, w_flux)
    resid = w_design @ coefs - w_flux
    return np.asarray(coefs, dtype=np.float64), np.asarray(resid, dtype=np.float64)


def _fit_photosphere_opt(
    lam: FloatArray,
    flux: FloatArray,
    inv_err: FloatArray,
    t_star_init: float,
    log_n: float,
) -> SedModelFit:
    def _resid(params: FloatArray) -> FloatArray:
        tmpl = _normalised_vector(planck_shape(lam, float(params[0])))
        _, resid = _weighted_nnls_residuals(tmpl[:, None], flux, inv_err)
        return resid

    res = optimize.least_squares(
        _resid,
        x0=np.array([t_star_init], dtype=np.float64),
        bounds=(np.array([2500.0]), np.array([12000.0])),
        method="trf",
        max_nfev=100,
    )
    t_best = float(res.x[0])
    chi2 = float(np.sum(res.fun**2))
    return SedModelFit(
        model_name="Photosphere",
        n_params=2,
        chi2=max(0.0, chi2),
        bic=max(0.0, chi2) + 2.0 * log_n,
        params={"t_star_k": t_best},
    )


def _fit_star_disk_opt(
    lam: FloatArray,
    flux: FloatArray,
    inv_err: FloatArray,
    t_star_init: float,
    t_disk_init: float,
    log_n: float,
) -> SedModelFit:
    t_disk_seed = min(max(t_disk_init, T_DISK_OPT_BOUNDS_K[0]), T_DISK_OPT_BOUNDS_K[1])

    def _resid(params: FloatArray) -> FloatArray:
        t_star, t_disk = float(params[0]), float(params[1])
        s_vec = _normalised_vector(planck_shape(lam, t_star))
        d_vec = _normalised_vector(planck_shape(lam, t_disk))
        _, resid = _weighted_nnls_residuals(np.column_stack([s_vec, d_vec]), flux, inv_err)
        return resid

    res = optimize.least_squares(
        _resid,
        x0=np.array([t_star_init, t_disk_seed], dtype=np.float64),
        bounds=(
            np.array([2500.0, T_DISK_OPT_BOUNDS_K[0]]),
            np.array([12000.0, T_DISK_OPT_BOUNDS_K[1]]),
        ),
        method="trf",
        max_nfev=150,
    )
    t_star_best, t_disk_best = float(res.x[0]), float(res.x[1])
    raw_star = planck_shape(lam, t_star_best)
    raw_disk = planck_shape(lam, t_disk_best)
    s_peak = float(np.max(raw_star))
    d_peak = float(np.max(raw_disk))
    s_vec = raw_star / s_peak if s_peak > 0.0 else raw_star
    d_vec = raw_disk / d_peak if d_peak > 0.0 else raw_disk
    coefs, resid = _weighted_nnls_residuals(np.column_stack([s_vec, d_vec]), flux, inv_err)
    chi2 = max(0.0, float(np.sum(resid**2)))
    lum_star = float(coefs[0]) / s_peak * (t_star_best**4) if s_peak > 0.0 else 0.0
    lum_disk = float(coefs[1]) / d_peak * (t_disk_best**4) if d_peak > 0.0 else 0.0
    total = lum_star + lum_disk
    frac = lum_disk / total if total > 0.0 else 0.0
    return SedModelFit(
        model_name="Star+Disk",
        n_params=4,
        chi2=chi2,
        bic=chi2 + 4.0 * log_n,
        params={
            "t_star_k": t_star_best,
            "t_disk_k": t_disk_best,
            "excess_luminosity_fraction": frac,
        },
    )


def _fit_star_hotdog_opt(
    lam: FloatArray,
    flux: FloatArray,
    inv_err: FloatArray,
    t_star_init: float,
    log_n: float,
) -> SedModelFit:
    s_init_vec = _normalised_vector(planck_shape(lam, t_star_init))
    best_chi2 = math.inf
    best_seed = (t_star_init, 2.5, 4.5)
    for alpha in HOTDOG_ALPHA_GRID:
        for lam_c in HOTDOG_LAMBDA_C_GRID_UM:
            h_vec = hotdog_shape(lam, float(alpha), float(lam_c))
            _, resid = _weighted_nnls_residuals(np.column_stack([s_init_vec, h_vec]), flux, inv_err)
            chi2_val = float(np.sum(resid**2))
            if chi2_val < best_chi2:
                best_chi2 = chi2_val
                best_seed = (t_star_init, float(alpha), float(lam_c))

    def _resid(params: FloatArray) -> FloatArray:
        t_star, alpha_v, lam_c_v = float(params[0]), float(params[1]), float(params[2])
        s_vec = _normalised_vector(planck_shape(lam, t_star))
        h_vec = hotdog_shape(lam, alpha_v, lam_c_v)
        _, resid = _weighted_nnls_residuals(np.column_stack([s_vec, h_vec]), flux, inv_err)
        return resid

    res = optimize.least_squares(
        _resid,
        x0=np.array(best_seed, dtype=np.float64),
        bounds=(
            np.array([2500.0, HOTDOG_ALPHA_BOUNDS[0], HOTDOG_LAMBDA_C_BOUNDS_UM[0]]),
            np.array([12000.0, HOTDOG_ALPHA_BOUNDS[1], HOTDOG_LAMBDA_C_BOUNDS_UM[1]]),
        ),
        method="trf",
        max_nfev=150,
    )
    chi2 = max(0.0, float(np.sum(res.fun**2)))
    return SedModelFit(
        model_name="Star+HotDOG",
        n_params=5,
        chi2=chi2,
        bic=chi2 + 5.0 * log_n,
        params={
            "t_star_k": float(res.x[0]),
            "hotdog_alpha": float(res.x[1]),
            "hotdog_lambda_c_um": float(res.x[2]),
        },
    )


def _fit_star_binary_opt(
    lam: FloatArray,
    flux: FloatArray,
    inv_err: FloatArray,
    t_star_init: float,
    log_n: float,
) -> SedModelFit:
    primary_seed = max(t_star_init, 3000.0)
    s_init_vec = _normalised_vector(planck_shape(lam, primary_seed))
    best_chi2 = math.inf
    best_t_comp = min(2500.0, primary_seed - 300.0)
    for t_comp in T_COMPANION_GRID_K:
        if t_comp >= primary_seed - 200.0:
            continue
        c_vec = _normalised_vector(planck_shape(lam, float(t_comp)))
        _, resid = _weighted_nnls_residuals(np.column_stack([s_init_vec, c_vec]), flux, inv_err)
        chi2_val = float(np.sum(resid**2))
        if chi2_val < best_chi2:
            best_chi2 = chi2_val
            best_t_comp = float(t_comp)

    upper_comp = min(T_COMPANION_BOUNDS_K[1], max(T_COMPANION_BOUNDS_K[0] + 100.0, primary_seed))
    comp_seed = min(max(best_t_comp, T_COMPANION_BOUNDS_K[0]), upper_comp)

    def _resid(params: FloatArray) -> FloatArray:
        t_prim, t_comp = float(params[0]), float(params[1])
        s_vec = _normalised_vector(planck_shape(lam, t_prim))
        c_vec = _normalised_vector(planck_shape(lam, t_comp))
        _, resid = _weighted_nnls_residuals(np.column_stack([s_vec, c_vec]), flux, inv_err)
        return resid

    res = optimize.least_squares(
        _resid,
        x0=np.array([primary_seed, comp_seed], dtype=np.float64),
        bounds=(
            np.array([2500.0, T_COMPANION_BOUNDS_K[0]]),
            np.array([12000.0, T_COMPANION_BOUNDS_K[1]]),
        ),
        method="trf",
        max_nfev=150,
    )
    t_prim_best = max(float(res.x[0]), float(res.x[1]))
    t_comp_best = min(float(res.x[0]), float(res.x[1]))
    chi2 = max(0.0, float(np.sum(res.fun**2)))
    return SedModelFit(
        model_name="Star+Binary",
        n_params=4,
        chi2=chi2,
        bic=chi2 + 4.0 * log_n,
        params={
            "t_star_k": t_prim_best,
            "t_companion_k": t_comp_best,
        },
    )


def compare_sed_models(inp: SedInput) -> SedModelComparison:
    """Compare ``Photosphere``, ``Star+Disk``, ``Star+HotDOG``, and ``Star+Binary`` by BIC."""
    points = sorted(inp.photometry, key=lambda p: (p.wavelength_um, p.band))
    lam = np.array([p.wavelength_um for p in points], dtype=np.float64)
    flux = np.array([p.flux_mjy for p in points], dtype=np.float64)
    err = np.array([p.flux_err_mjy for p in points], dtype=np.float64)
    inv_err = 1.0 / err
    weight = inv_err**2
    n_bands = int(lam.size)
    log_n = math.log(n_bands)

    # Coarse grid seeds (deterministic, zero RNG).
    star_t, _ = _normalised_templates(lam, T_STAR_GRID_K)
    s_ff = float(np.sum(weight * flux**2))
    s_fa = (weight * flux) @ star_t
    s_aa = weight @ (star_t**2)
    scale_a = np.clip(s_fa / s_aa, 0.0, None)
    chi2_1 = np.maximum(s_ff - 2.0 * scale_a * s_fa + scale_a**2 * s_aa, 0.0)
    t_star_seed = float(T_STAR_GRID_K[int(np.argmin(chi2_1))])

    t_disk_min, t_disk_max = T_DISK_OPT_BOUNDS_K
    dust_grid = T_DUST_GRID_K
    disk_grid = dust_grid[(dust_grid >= t_disk_min) & (dust_grid <= t_disk_max)]
    best_disk_chi2 = math.inf
    t_disk_seed = 300.0
    s_seed_vec = _normalised_vector(planck_shape(lam, t_star_seed))
    for t_d in disk_grid:
        d_vec = _normalised_vector(planck_shape(lam, float(t_d)))
        _, resid = _weighted_nnls_residuals(np.column_stack([s_seed_vec, d_vec]), flux, inv_err)
        c2 = float(np.sum(resid**2))
        if c2 < best_disk_chi2:
            best_disk_chi2 = c2
            t_disk_seed = float(t_d)

    phot = _fit_photosphere_opt(lam, flux, inv_err, t_star_seed, log_n)
    t_star_refined = phot.params["t_star_k"]
    star_disk = _fit_star_disk_opt(lam, flux, inv_err, t_star_refined, t_disk_seed, log_n)
    star_hotdog = _fit_star_hotdog_opt(lam, flux, inv_err, t_star_refined, log_n)
    star_binary = _fit_star_binary_opt(lam, flux, inv_err, t_star_refined, log_n)

    candidates = [phot, star_disk, star_hotdog, star_binary]
    best = min(candidates, key=lambda m: (m.bic, m.n_params))
    return SedModelComparison(
        candidate_id=inp.candidate_id,
        n_bands=n_bands,
        photosphere=phot,
        star_disk=star_disk,
        star_hotdog=star_hotdog,
        star_binary=star_binary,
        best_model=best.model_name,
        delta_bic_disk_vs_photosphere=phot.bic - star_disk.bic,
        delta_bic_disk_vs_hotdog=star_hotdog.bic - star_disk.bic,
        delta_bic_disk_vs_binary=star_binary.bic - star_disk.bic,
    )


def fit_sed_grid_bic(inp: SedInput) -> FalsifierOutput:
    """Fit Model 1 and Model 2 on the fixed grids and return a ``FalsifierOutput``."""
    points = sorted(inp.photometry, key=lambda p: (p.wavelength_um, p.band))
    lam = np.array([p.wavelength_um for p in points], dtype=np.float64)
    flux = np.array([p.flux_mjy for p in points], dtype=np.float64)
    err = np.array([p.flux_err_mjy for p in points], dtype=np.float64)
    weight = 1.0 / err**2
    n_bands = int(lam.size)
    log_n = math.log(n_bands)

    star_t, star_peak = _normalised_templates(lam, T_STAR_GRID_K)
    s_ff = float(np.sum(weight * flux**2))
    s_fa = (weight * flux) @ star_t
    s_aa = weight @ (star_t**2)
    scale_a = np.clip(s_fa / s_aa, 0.0, None)
    chi2_1 = np.maximum(s_ff - 2.0 * scale_a * s_fa + scale_a**2 * s_aa, 0.0)
    i1 = int(np.argmin(chi2_1))
    chi2_phot = float(chi2_1[i1])
    bic_phot = chi2_phot + 2.0 * log_n

    flags: list[str] = []
    best_t_dust = 0.0
    best_t_star_2 = float(T_STAR_GRID_K[i1])
    excess_fraction = 0.0
    if n_bands < MIN_BANDS_FOR_EXCESS_FIT:
        chi2_exc = chi2_phot
        bic_exc = chi2_phot + 4.0 * log_n
        flags.append("INSUFFICIENT_BANDS")
    else:
        dust_t, dust_peak = _normalised_templates(lam, T_DUST_GRID_K)
        s_fd = (weight * flux) @ dust_t
        s_dd = weight @ (dust_t**2)
        s_ad = star_t.T @ (weight[:, None] * dust_t)
        m_aa = s_aa[:, None]
        m_dd = s_dd[None, :]
        b_a = s_fa[:, None]
        b_d = s_fd[None, :]
        det = m_aa * m_dd - s_ad**2
        valid_det = det > 1e-12 * m_aa * m_dd
        safe_det = np.where(valid_det, det, 1.0)
        coef_a = (b_a * m_dd - b_d * s_ad) / safe_det
        coef_d = (b_d * m_aa - b_a * s_ad) / safe_det
        hotter = T_STAR_GRID_K[:, None] > T_DUST_GRID_K[None, :]
        valid = valid_det & hotter & (coef_a >= 0.0) & (coef_d > 0.0)
        chi2_2 = (
            s_ff
            - 2.0 * coef_a * b_a
            - 2.0 * coef_d * b_d
            + coef_a**2 * m_aa
            + 2.0 * coef_a * coef_d * s_ad
            + coef_d**2 * m_dd
        )
        chi2_2 = np.where(valid, np.maximum(chi2_2, 0.0), np.inf)
        flat = int(np.argmin(chi2_2))
        i2, j2 = np.unravel_index(flat, chi2_2.shape)
        if np.isfinite(chi2_2[i2, j2]) and float(chi2_2[i2, j2]) < chi2_phot:
            chi2_exc = float(chi2_2[i2, j2])
            best_t_star_2 = float(T_STAR_GRID_K[i2])
            best_t_dust = float(T_DUST_GRID_K[j2])
            lum_star = float(coef_a[i2, j2]) / float(star_peak[i2]) * best_t_star_2**4
            lum_dust = float(coef_d[i2, j2]) / float(dust_peak[j2]) * best_t_dust**4
            total = lum_star + lum_dust
            excess_fraction = lum_dust / total if total > 0.0 else 0.0
        else:
            chi2_exc = chi2_phot
        bic_exc = chi2_exc + 4.0 * log_n

    delta_bic = bic_phot - bic_exc
    excess_required = n_bands >= MIN_BANDS_FOR_EXCESS_FIT and delta_bic >= inp.delta_bic_threshold
    in_window = inp.waste_heat_t_min_k <= best_t_dust <= inp.waste_heat_t_max_k
    triggered_mimic = excess_required and not in_window
    passed = excess_required and in_window
    if not excess_required and "INSUFFICIENT_BANDS" not in flags:
        flags.append("NO_SIGNIFICANT_EXCESS")
    if excess_required:
        flags.append("EXCESS_REQUIRED")
    if triggered_mimic:
        flags.append("EXCESS_TEMPERATURE_OUTSIDE_WASTE_HEAT_WINDOW")

    dof_1 = max(n_bands - 2, 1)
    metrics = {
        "n_bands": float(n_bands),
        "best_t_star_k": float(T_STAR_GRID_K[i1]),
        "best_t_star_excess_model_k": best_t_star_2,
        "best_t_dust_k": best_t_dust,
        "chi2_photosphere": chi2_phot,
        "chi2_reduced_photosphere": chi2_phot / dof_1,
        "chi2_excess": chi2_exc,
        "bic_photosphere": bic_phot,
        "bic_excess": bic_exc,
        "delta_bic": delta_bic,
        "excess_luminosity_fraction": excess_fraction,
    }

    if inp.compare_mimic_models and n_bands >= MIN_BANDS_FOR_EXCESS_FIT:
        comp = compare_sed_models(inp)
        metrics.update(
            {
                "chi2_star_disk": comp.star_disk.chi2,
                "bic_star_disk": comp.star_disk.bic,
                "chi2_star_hotdog": comp.star_hotdog.chi2,
                "bic_star_hotdog": comp.star_hotdog.bic,
                "chi2_star_binary": comp.star_binary.chi2,
                "bic_star_binary": comp.star_binary.bic,
                "delta_bic_disk_vs_hotdog": comp.delta_bic_disk_vs_hotdog,
                "delta_bic_disk_vs_binary": comp.delta_bic_disk_vs_binary,
                "best_t_disk_opt_k": comp.star_disk.params["t_disk_k"],
                "best_t_companion_k": comp.star_binary.params["t_companion_k"],
                "best_hotdog_alpha": comp.star_hotdog.params["hotdog_alpha"],
                "best_hotdog_lambda_c_um": comp.star_hotdog.params["hotdog_lambda_c_um"],
            }
        )
        model_flag = {
            "Photosphere": "BEST_SED_MODEL_PHOTOSPHERE",
            "Star+Disk": "BEST_SED_MODEL_STAR_DISK",
            "Star+HotDOG": "BEST_SED_MODEL_STAR_HOTDOG",
            "Star+Binary": "BEST_SED_MODEL_STAR_BINARY",
        }[comp.best_model]
        flags.append(model_flag)
        if (
            comp.best_model == "Star+HotDOG"
            and comp.delta_bic_disk_vs_hotdog <= -inp.delta_bic_threshold
        ):
            flags.append("SED_MIMIC_HOTDOG")
            triggered_mimic = True
            passed = False
        elif (
            comp.best_model == "Star+Binary"
            and comp.delta_bic_disk_vs_binary <= -inp.delta_bic_threshold
        ):
            flags.append("SED_MIMIC_BINARY")
            triggered_mimic = True
            passed = False

    summary = (
        f"delta_BIC={delta_bic:.3f} (threshold {inp.delta_bic_threshold:g}); "
        f"T_star={metrics['best_t_star_k']:.0f} K; T_dust={best_t_dust:.0f} K."
    )
    return FalsifierOutput(
        falsifier_name=GridBicSedFalsifier.name,
        candidate_id=inp.candidate_id,
        passed=passed,
        triggered_mimic=triggered_mimic,
        metrics=metrics,
        flags=sorted(flags),
        summary=summary,
    )


def _load_photometry_payload(
    candidate: CandidateRecord, artifact_dir: Path
) -> tuple[list[Any] | None, dict[str, Any]]:
    path = artifact_dir / PHOTOMETRY_FILE
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return [{"invalid": True}], {}
        if isinstance(raw, dict):
            opts = {
                k: raw[k]
                for k in (
                    "compare_mimic_models",
                    "delta_bic_threshold",
                    "waste_heat_t_min_k",
                    "waste_heat_t_max_k",
                )
                if k in raw
            }
            pts = raw.get("photometry")
            return (pts if isinstance(pts, list) else None), opts
        return (raw if isinstance(raw, list) else None), {}
    meta = candidate.metadata.get("photometry")
    return (meta if isinstance(meta, list) else None), {}


class GridBicSedFalsifier:
    """``astrav.falsifiers`` entry point ``sed_grid_bic``."""

    name: str = "sed_grid_bic"
    description: str = (
        "Grid-BIC SED test: fits a single Planck photosphere and a photosphere plus warm "
        "excess by exact weighted least squares, with optional scipy.optimize comparison "
        "against Star+Disk, Star+HotDOG, and Star+Binary models."
    )

    def run(self, candidate: CandidateRecord, artifact_dir: Path) -> FalsifierOutput:
        """Read ``photometry.json`` (or ``candidate.metadata['photometry']``) and fit."""
        raw, opts = _load_photometry_payload(candidate, artifact_dir)
        if raw is None:
            return FalsifierOutput(
                falsifier_name=self.name,
                candidate_id=candidate.candidate_id,
                passed=False,
                flags=["NO_PHOTOMETRY"],
                summary="No photometry was found.",
            )
        try:
            inp = SedInput(candidate_id=candidate.candidate_id, photometry=raw, **opts)
        except ValidationError as exc:
            return FalsifierOutput(
                falsifier_name=self.name,
                candidate_id=candidate.candidate_id,
                passed=False,
                flags=["INVALID_PHOTOMETRY"],
                summary=f"Photometry failed validation ({exc.error_count()} error(s)).",
            )
        output = fit_sed_grid_bic(inp)
        if (artifact_dir / PHOTOMETRY_FILE).is_file():
            output = output.model_copy(update={"artifact_paths": [PHOTOMETRY_FILE]})
        return output

    def to_tool_spec(self) -> ToolSpec:
        """Expose the falsifier as an offline ``ToolSpec``."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_model=SedInput,
            output_model=FalsifierOutput,
            handler=fit_sed_grid_bic,
            network_required=False,
        )
