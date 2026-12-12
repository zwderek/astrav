"""Grid-BIC SED falsifier: is a mid-infrared excess statistically required?

Model 1 (photosphere): one Planck component ``a * B_nu(T_star)``  (k = 2).
Model 2 (photosphere + warm excess): ``a * B_nu(T_star) + b * B_nu(T_dust)``  (k = 4).

Both models are fit by exact weighted linear least squares over a fixed temperature grid,
so the result is deterministic and has no optimiser state. The Bayesian Information
Criterion ``BIC = chi2 + k ln(n)`` decides if the excess is required:
``delta_bic = BIC_1 - BIC_2``. A candidate survives (``passed=True``) only if the excess
is required and the best excess temperature is inside the waste-heat window.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from astrav.core.schemas import CandidateRecord, FalsifierOutput
from astrav.core.tools import ToolSpec
from astrav.guardrails import PHOTOMETRY_FILE

FloatArray = npt.NDArray[np.float64]

HC_OVER_K_UM_K = 14387.768775039337
"""Second radiation constant ``h c / k`` in micrometre kelvin."""

T_STAR_GRID_K: FloatArray = np.arange(2500.0, 12000.0 + 1.0, 100.0, dtype=np.float64)
T_DUST_GRID_K: FloatArray = np.arange(50.0, 1500.0 + 1.0, 25.0, dtype=np.float64)
MIN_BANDS_FOR_EXCESS_FIT = 5


class PhotometryPoint(BaseModel):
    """One broadband flux density measurement."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    band: str = Field(min_length=1, max_length=32)
    wavelength_um: float = Field(gt=0.1, le=1000.0)
    flux_mjy: float
    flux_err_mjy: float = Field(gt=0.0)


class SedInput(BaseModel):
    """Tool input for ``sed_grid_bic``."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    candidate_id: str = Field(min_length=1)
    photometry: list[PhotometryPoint] = Field(min_length=3, max_length=64)
    delta_bic_threshold: float = Field(default=10.0, gt=0.0, le=1000.0)
    waste_heat_t_min_k: float = Field(default=100.0, gt=0.0)
    waste_heat_t_max_k: float = Field(default=700.0, gt=0.0)

    @model_validator(mode="after")
    def _check_window(self) -> SedInput:
        if self.waste_heat_t_min_k >= self.waste_heat_t_max_k:
            msg = "waste_heat_t_min_k must be below waste_heat_t_max_k."
            raise ValueError(msg)
        return self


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


def _normalised_templates(
    wavelength_um: FloatArray, grid_k: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return ``(templates[n_band, n_temp] / column_max, column_max)``."""
    raw = planck_shape(wavelength_um[:, None], grid_k[None, :])
    peak = raw.max(axis=0)
    safe = np.where(peak > 0.0, peak, 1.0)
    return raw / safe, safe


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


def _load_photometry(candidate: CandidateRecord, artifact_dir: Path) -> list[Any] | None:
    path = artifact_dir / PHOTOMETRY_FILE
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return [{"invalid": True}]
        if isinstance(raw, dict):
            raw = raw.get("photometry")
        return raw if isinstance(raw, list) else None
    meta = candidate.metadata.get("photometry")
    return meta if isinstance(meta, list) else None


class GridBicSedFalsifier:
    """``astrav.falsifiers`` entry point ``sed_grid_bic``."""

    name: str = "sed_grid_bic"
    description: str = (
        "Grid-BIC SED test: fits a single Planck photosphere and a photosphere plus warm "
        "excess by exact weighted least squares; returns delta_BIC and excess temperature."
    )

    def run(self, candidate: CandidateRecord, artifact_dir: Path) -> FalsifierOutput:
        """Read ``photometry.json`` (or ``candidate.metadata['photometry']``) and fit."""
        raw = _load_photometry(candidate, artifact_dir)
        if raw is None:
            return FalsifierOutput(
                falsifier_name=self.name,
                candidate_id=candidate.candidate_id,
                passed=False,
                flags=["NO_PHOTOMETRY"],
                summary="No photometry was found.",
            )
        try:
            inp = SedInput(candidate_id=candidate.candidate_id, photometry=raw)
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
