"""Closed-form test helpers for Plane B guardrail tests (no RNG, no network)."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
from astropy.io import fits

from astrav.core.schemas import EvidencePacket

PacketFactory = Callable[..., EvidencePacket]

TESTS_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = TESTS_DIR.parent
SMOKE_DIR = TESTS_DIR / "fixtures" / "artifacts" / "smoke_3star"


def gaussian_image(
    x0: float = 15.5,
    y0: float = 15.5,
    amplitude: float = 1000.0,
    *,
    background: float = 100.0,
    side: int = 32,
    sigma: float = 1.6,
) -> np.ndarray:
    """Return a noiseless circular Gaussian on a flat background."""
    yy, xx = np.indices((side, side), dtype=np.float64)
    return background + amplitude * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2))


def pattern_noise(side: int = 32, seed: int = 0) -> np.ndarray:
    """Return closed-form integer pattern noise in ``[-5, 5]``."""
    ix = np.arange(side)[None, :]
    iy = np.arange(side)[:, None]
    return (((7 * ix + 13 * iy + seed) % 11) - 5).astype(np.float64)


def write_fits_fz(path: Path, data: np.ndarray, compression: str = "GZIP_1") -> Path:
    """Write a tile-compressed ``.fits.fz`` file with an empty primary HDU."""
    comp = fits.CompImageHDU(data=data, compression_type=compression)
    fits.HDUList([fits.PrimaryHDU(), comp]).writeto(path, overwrite=True)
    return path


def planck_flux(wavelength_um: float, temperature_k: float) -> float:
    """Return ``B_nu`` up to a constant (independent of ``astrav.guardrails.sed``)."""
    x = 14387.768775039337 / (wavelength_um * temperature_k)
    return wavelength_um**-3 / math.expm1(x)


WAVELENGTHS_UM: tuple[float, ...] = (
    0.511,
    0.622,
    0.777,
    1.235,
    1.662,
    2.159,
    3.368,
    4.618,
    12.082,
    22.194,
)


def synthetic_photometry(
    t_star_k: float,
    *,
    ks_mjy: float = 30.0,
    t_dust_k: float | None = None,
    w4_dust_mjy: float = 0.0,
    rel_err: float = 0.03,
    wavelengths: tuple[float, ...] = WAVELENGTHS_UM,
) -> list[dict[str, float | str]]:
    """Return exact (noise-free) photometry for a photosphere plus optional dust."""
    points: list[dict[str, float | str]] = []
    for index, lam in enumerate(wavelengths):
        flux = ks_mjy * planck_flux(lam, t_star_k) / planck_flux(2.159, t_star_k)
        if t_dust_k is not None:
            flux += w4_dust_mjy * planck_flux(lam, t_dust_k) / planck_flux(22.194, t_dust_k)
        points.append(
            {
                "band": f"B{index:02d}",
                "wavelength_um": lam,
                "flux_mjy": flux,
                "flux_err_mjy": rel_err * flux + 0.01,
            }
        )
    return points
