"""Proper-motion epoch propagation and Bailer-Jones distance prior helpers for Plane B.

All calculations run strictly offline with deterministic numerical quadrature and
``astropy.coordinates.SkyCoord.apply_space_motion``.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Literal

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from erfa import ErfaWarning
from pydantic import BaseModel, ConfigDict, Field, model_validator

from astrav.core.schemas import CandidateRecord
from astrav.guardrails import ASTROMETRY_FILE

PARALLAX_SNR_DIRECT_THRESHOLD = 5.0
DEFAULT_BAILER_JONES_LENGTH_SCALE_PC = 1350.0
_QUADRATURE_GRID_SIZE = 4096

DistanceMethod = Literal[
    "direct_inversion",
    "bailer_jones_edsd",
    "bailer_jones_catalog_geo",
    "bailer_jones_catalog_photogeo",
]


class EpochPropagationInput(BaseModel):
    """Input for deterministic proper-motion epoch propagation."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    ra_deg: float = Field(ge=0.0, lt=360.0)
    dec_deg: float = Field(ge=-90.0, le=90.0)
    epoch_jyear: float = Field(default=2016.0, ge=1900.0, le=2100.0)
    target_epoch_jyear: float = Field(ge=1900.0, le=2100.0)
    pmra_mas_yr: float = Field(default=0.0, ge=-20000.0, le=20000.0)
    pmdec_mas_yr: float = Field(default=0.0, ge=-20000.0, le=20000.0)
    distance_pc: float | None = Field(default=None, gt=0.0, le=1.0e8)
    radial_velocity_km_s: float | None = Field(default=None, ge=-5000.0, le=5000.0)


class EpochPropagationOutput(BaseModel):
    """Result of ``SkyCoord.apply_space_motion`` epoch propagation."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    ra_deg: float = Field(ge=0.0, lt=360.0)
    dec_deg: float = Field(ge=-90.0, le=90.0)
    epoch_jyear: float
    target_epoch_jyear: float
    delta_epoch_yr: float
    separation_arcsec: float = Field(ge=0.0)


class BailerJonesInput(BaseModel):
    """Input for parallax-to-distance conversion with Bailer-Jones EDSD prior."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    parallax_mas: float = Field(ge=-1000.0, le=1000.0)
    parallax_error_mas: float = Field(gt=0.0, le=1000.0)
    parallax_zp_mas: float = Field(default=0.0, ge=-1.0, le=1.0)
    length_scale_pc: float = Field(
        default=DEFAULT_BAILER_JONES_LENGTH_SCALE_PC,
        gt=10.0,
        le=50000.0,
    )
    snr_threshold: float = Field(default=PARALLAX_SNR_DIRECT_THRESHOLD, gt=0.0, le=100.0)
    r_med_geo_pc: float | None = Field(default=None, gt=0.0)
    r_lo_geo_pc: float | None = Field(default=None, gt=0.0)
    r_hi_geo_pc: float | None = Field(default=None, gt=0.0)
    r_med_photogeo_pc: float | None = Field(default=None, gt=0.0)
    r_lo_photogeo_pc: float | None = Field(default=None, gt=0.0)
    r_hi_photogeo_pc: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _check_catalog_bounds(self) -> BailerJonesInput:
        if (
            self.r_lo_geo_pc is not None
            and self.r_med_geo_pc is not None
            and self.r_lo_geo_pc > self.r_med_geo_pc
        ):
            msg = "r_lo_geo_pc must be <= r_med_geo_pc."
            raise ValueError(msg)
        if (
            self.r_hi_geo_pc is not None
            and self.r_med_geo_pc is not None
            and self.r_hi_geo_pc < self.r_med_geo_pc
        ):
            msg = "r_hi_geo_pc must be >= r_med_geo_pc."
            raise ValueError(msg)
        if (
            self.r_lo_photogeo_pc is not None
            and self.r_med_photogeo_pc is not None
            and self.r_lo_photogeo_pc > self.r_med_photogeo_pc
        ):
            msg = "r_lo_photogeo_pc must be <= r_med_photogeo_pc."
            raise ValueError(msg)
        if (
            self.r_hi_photogeo_pc is not None
            and self.r_med_photogeo_pc is not None
            and self.r_hi_photogeo_pc < self.r_med_photogeo_pc
        ):
            msg = "r_hi_photogeo_pc must be >= r_med_photogeo_pc."
            raise ValueError(msg)
        return self


class DistanceEstimate(BaseModel):
    """Deterministic distance estimate from direct inversion or Bailer-Jones prior."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    distance_pc: float = Field(gt=0.0)
    distance_mode_pc: float = Field(gt=0.0)
    distance_lo_pc: float = Field(gt=0.0)
    distance_hi_pc: float = Field(gt=0.0)
    parallax_corrected_mas: float
    parallax_snr: float
    used_bailer_jones_prior: bool
    method: DistanceMethod
    length_scale_pc: float = Field(gt=0.0)
    flags: list[str] = Field(default_factory=list)


class AstrometryPayload(BaseModel):
    """Optional ``astrometry.json`` input schema staged by Plane A for Plane B."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    epoch_jyear: float = Field(default=2016.0, ge=1900.0, le=2100.0)
    target_epoch_jyear: float | None = Field(default=None, ge=1900.0, le=2100.0)
    pmra_mas_yr: float | None = Field(default=None, ge=-20000.0, le=20000.0)
    pmdec_mas_yr: float | None = Field(default=None, ge=-20000.0, le=20000.0)
    radial_velocity_km_s: float | None = Field(default=None, ge=-5000.0, le=5000.0)
    parallax_mas: float | None = Field(default=None, ge=-1000.0, le=1000.0)
    parallax_error_mas: float | None = Field(default=None, gt=0.0, le=1000.0)
    parallax_zp_mas: float = Field(default=0.0, ge=-1.0, le=1.0)
    bailer_jones_length_scale_pc: float = Field(
        default=DEFAULT_BAILER_JONES_LENGTH_SCALE_PC,
        gt=10.0,
        le=50000.0,
    )
    r_med_geo_pc: float | None = Field(default=None, gt=0.0)
    r_lo_geo_pc: float | None = Field(default=None, gt=0.0)
    r_hi_geo_pc: float | None = Field(default=None, gt=0.0)
    r_med_photogeo_pc: float | None = Field(default=None, gt=0.0)
    r_lo_photogeo_pc: float | None = Field(default=None, gt=0.0)
    r_hi_photogeo_pc: float | None = Field(default=None, gt=0.0)


def propagate_epoch(inp: EpochPropagationInput) -> EpochPropagationOutput:
    """Propagate ICRS sky coordinates across Julian epochs with ``SkyCoord.apply_space_motion``."""
    kwargs: dict[str, object] = {
        "ra": inp.ra_deg * u.deg,
        "dec": inp.dec_deg * u.deg,
        "pm_ra_cosdec": inp.pmra_mas_yr * u.mas / u.yr,
        "pm_dec": inp.pmdec_mas_yr * u.mas / u.yr,
        "obstime": Time(inp.epoch_jyear, format="jyear"),
    }
    if inp.distance_pc is not None:
        kwargs["distance"] = inp.distance_pc * u.pc
    if inp.radial_velocity_km_s is not None:
        kwargs["radial_velocity"] = inp.radial_velocity_km_s * u.km / u.s

    coord = SkyCoord(**kwargs)
    target_time = Time(inp.target_epoch_jyear, format="jyear")
    with warnings.catch_warnings():
        if inp.distance_pc is None:
            warnings.simplefilter("ignore", category=ErfaWarning)
        propagated = coord.apply_space_motion(new_obstime=target_time)

    ra_out = float(propagated.ra.deg) % 360.0
    if ra_out >= 360.0 or math.isclose(ra_out, 360.0, rel_tol=0.0, abs_tol=1e-12):
        ra_out = 0.0
    dec_out = max(-90.0, min(90.0, float(propagated.dec.deg)))
    sep_arcsec = float(coord.separation(propagated).arcsec)
    return EpochPropagationOutput(
        ra_deg=ra_out,
        dec_deg=dec_out,
        epoch_jyear=inp.epoch_jyear,
        target_epoch_jyear=inp.target_epoch_jyear,
        delta_epoch_yr=inp.target_epoch_jyear - inp.epoch_jyear,
        separation_arcsec=max(0.0, sep_arcsec),
    )


def propagate_candidate_epoch(
    candidate: CandidateRecord,
    target_epoch_jyear: float,
    *,
    distance_pc: float | None = None,
    radial_velocity_km_s: float | None = None,
) -> EpochPropagationOutput:
    """Propagate a ``CandidateRecord`` to ``target_epoch_jyear`` using its proper motion."""
    return propagate_epoch(
        EpochPropagationInput(
            ra_deg=candidate.ra_deg,
            dec_deg=candidate.dec_deg,
            epoch_jyear=candidate.epoch_jyear,
            target_epoch_jyear=target_epoch_jyear,
            pmra_mas_yr=candidate.pmra_mas_yr or 0.0,
            pmdec_mas_yr=candidate.pmdec_mas_yr or 0.0,
            distance_pc=distance_pc,
            radial_velocity_km_s=radial_velocity_km_s,
        )
    )


def _edsd_log_posterior(
    r_pc: np.ndarray,
    varpi_arcsec: float,
    sigma_arcsec: float,
    length_scale_pc: float,
) -> np.ndarray:
    """Return unnormalized Bailer-Jones (2015) EDSD log-posterior evaluated at ``r_pc``."""
    return (
        2.0 * np.log(r_pc)
        - r_pc / length_scale_pc
        - 0.5 * ((varpi_arcsec - 1.0 / r_pc) / sigma_arcsec) ** 2
    )


def _edsd_mode_pc(varpi_arcsec: float, sigma_arcsec: float, length_scale_pc: float) -> float:
    """Solve the Bailer-Jones (2015) cubic for the positive global posterior mode."""
    inv_var = 1.0 / (sigma_arcsec * sigma_arcsec)
    coeffs = np.array([1.0 / length_scale_pc, -2.0, varpi_arcsec * inv_var, -inv_var])
    roots = np.roots(coeffs)
    real_pos = [
        float(root.real)
        for root in roots
        if abs(root.imag) < 1e-8 and root.real > 0.0 and math.isfinite(float(root.real))
    ]
    if not real_pos:
        return 2.0 * length_scale_pc
    arr = np.asarray(real_pos, dtype=np.float64)
    log_vals = _edsd_log_posterior(arr, varpi_arcsec, sigma_arcsec, length_scale_pc)
    return float(arr[int(np.argmax(log_vals))])


def _edsd_quantiles_pc(
    varpi_arcsec: float,
    sigma_arcsec: float,
    length_scale_pc: float,
    mode_pc: float,
) -> tuple[float, float, float]:
    """Compute (16th, 50th, 84th) posterior distance percentiles via deterministic quadrature."""
    r_min = min(0.1, max(1e-4, 1e-3 * mode_pc))
    r_max = max(30.0 * length_scale_pc, 10.0 * mode_pc)
    grid = np.geomspace(r_min, r_max, _QUADRATURE_GRID_SIZE, dtype=np.float64)
    log_p = _edsd_log_posterior(grid, varpi_arcsec, sigma_arcsec, length_scale_pc)
    log_p -= float(np.max(log_p))
    pdf = np.exp(log_p)
    dr = np.diff(grid)
    trapezoids = 0.5 * (pdf[:-1] + pdf[1:]) * dr
    cdf = np.empty_like(grid)
    cdf[0] = 0.0
    np.cumsum(trapezoids, out=cdf[1:])
    total = float(cdf[-1])
    if not math.isfinite(total) or total <= 0.0:
        return mode_pc, mode_pc, mode_pc
    cdf /= total
    q16, q50, q84 = np.interp([0.16, 0.50, 0.84], cdf, grid)
    return float(q16), float(q50), float(q84)


def estimate_distance_bailer_jones(inp: BailerJonesInput) -> DistanceEstimate:
    """Estimate distance, switching to the Bailer-Jones prior when parallax SNR < threshold."""
    parallax_corr = inp.parallax_mas - inp.parallax_zp_mas
    parallax_snr = parallax_corr / inp.parallax_error_mas
    flags: list[str] = []
    if parallax_corr <= 0.0:
        flags.append("NONPOSITIVE_PARALLAX")

    if parallax_snr >= inp.snr_threshold and parallax_corr > 0.0:
        dist = 1000.0 / parallax_corr
        dist_lo = 1000.0 / (parallax_corr + inp.parallax_error_mas)
        denom_hi = parallax_corr - inp.parallax_error_mas
        dist_hi = 1000.0 / denom_hi if denom_hi > 0.0 else dist * 2.0
        return DistanceEstimate(
            distance_pc=dist,
            distance_mode_pc=dist,
            distance_lo_pc=min(dist_lo, dist),
            distance_hi_pc=max(dist_hi, dist),
            parallax_corrected_mas=parallax_corr,
            parallax_snr=parallax_snr,
            used_bailer_jones_prior=False,
            method="direct_inversion",
            length_scale_pc=inp.length_scale_pc,
            flags=sorted(flags),
        )

    flags.append("LOW_PARALLAX_SNR_BAILER_JONES_PRIOR")
    if inp.r_med_photogeo_pc is not None:
        med = inp.r_med_photogeo_pc
        lo = inp.r_lo_photogeo_pc if inp.r_lo_photogeo_pc is not None else med
        hi = inp.r_hi_photogeo_pc if inp.r_hi_photogeo_pc is not None else med
        return DistanceEstimate(
            distance_pc=med,
            distance_mode_pc=med,
            distance_lo_pc=lo,
            distance_hi_pc=hi,
            parallax_corrected_mas=parallax_corr,
            parallax_snr=parallax_snr,
            used_bailer_jones_prior=True,
            method="bailer_jones_catalog_photogeo",
            length_scale_pc=inp.length_scale_pc,
            flags=sorted(flags),
        )

    if inp.r_med_geo_pc is not None:
        med = inp.r_med_geo_pc
        lo = inp.r_lo_geo_pc if inp.r_lo_geo_pc is not None else med
        hi = inp.r_hi_geo_pc if inp.r_hi_geo_pc is not None else med
        return DistanceEstimate(
            distance_pc=med,
            distance_mode_pc=med,
            distance_lo_pc=lo,
            distance_hi_pc=hi,
            parallax_corrected_mas=parallax_corr,
            parallax_snr=parallax_snr,
            used_bailer_jones_prior=True,
            method="bailer_jones_catalog_geo",
            length_scale_pc=inp.length_scale_pc,
            flags=sorted(flags),
        )

    varpi_arcsec = parallax_corr * 1e-3
    sigma_arcsec = inp.parallax_error_mas * 1e-3
    mode_pc = _edsd_mode_pc(varpi_arcsec, sigma_arcsec, inp.length_scale_pc)
    lo_pc, med_pc, hi_pc = _edsd_quantiles_pc(
        varpi_arcsec, sigma_arcsec, inp.length_scale_pc, mode_pc
    )
    return DistanceEstimate(
        distance_pc=med_pc,
        distance_mode_pc=mode_pc,
        distance_lo_pc=lo_pc,
        distance_hi_pc=hi_pc,
        parallax_corrected_mas=parallax_corr,
        parallax_snr=parallax_snr,
        used_bailer_jones_prior=True,
        method="bailer_jones_edsd",
        length_scale_pc=inp.length_scale_pc,
        flags=sorted(flags),
    )


def load_astrometry(artifact_dir: Path) -> AstrometryPayload | None:
    """Load optional ``astrometry.json`` from ``artifact_dir`` when present."""
    path = artifact_dir / ASTROMETRY_FILE
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return AstrometryPayload.model_validate(raw)


__all__ = [
    "ASTROMETRY_FILE",
    "DEFAULT_BAILER_JONES_LENGTH_SCALE_PC",
    "PARALLAX_SNR_DIRECT_THRESHOLD",
    "AstrometryPayload",
    "BailerJonesInput",
    "DistanceEstimate",
    "DistanceMethod",
    "EpochPropagationInput",
    "EpochPropagationOutput",
    "estimate_distance_bailer_jones",
    "load_astrometry",
    "propagate_candidate_epoch",
    "propagate_epoch",
]
