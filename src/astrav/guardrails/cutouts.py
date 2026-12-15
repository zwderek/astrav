"""Memory-mapped ``.fits.fz`` cutout metrics, ``photutils`` residual detection, and contact sheets.

Hygiene rules (16 GB host, read-only air-gapped container):

- Open every file with ``fits.open(path, memmap=True, decompress_in_memory=False)``,
  take an immediate ``.copy()`` of the pixel array, and close the file at once.
- Render plots only with the object-oriented ``Figure`` + ``FigureCanvasAgg`` API.
  Never import the global-state plotting module of Matplotlib.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from photutils.detection import DAOStarFinder
from photutils.segmentation import SourceCatalog, detect_sources
from photutils.utils.exceptions import NoDetectionsWarning
from pydantic import BaseModel, ConfigDict, Field, model_validator

from astrav.core.schemas import CandidateRecord, FalsifierOutput
from astrav.core.tools import ToolSpec
from astrav.guardrails import CUTOUT_SUFFIX

FloatArray = npt.NDArray[np.float64]

MAX_CUTOUT_SIDE_PX = 256
DEFAULT_RESIDUAL_SEARCH_RADIUS_PX = 45.0
DEFAULT_RESIDUAL_CORE_MASK_RADIUS_ARCSEC = 1.5
DEFAULT_OPTICAL_OUTER_RADIUS_ARCSEC = 6.0
DEFAULT_OPTICAL_SATURATED_CORE_MASK_ARCSEC = 2.0
DEFAULT_OPTICAL_MIN_FLUX_RATIO = 0.05
DEFAULT_OPTICAL_PIXEL_SCALE_ARCSEC = 0.262
DEFAULT_ZERO_CORE_RADIUS_PX = 3.0
DEFAULT_ZERO_CORE_MIN_FRACTION = 0.80
DEFAULT_BAND_PIXEL_SCALE_ARCSEC: tuple[tuple[str, float], ...] = (
    ("euclid_vis", 0.10),
    ("euclid_ie", 0.10),
    ("ls_dr10", 0.262),
    ("legacy", 0.262),
    ("decaps", 0.262),
    ("panstarrs", 0.25),
    ("ps1", 0.25),
    ("vhs", 0.34),
    ("ukidss", 0.40),
    ("2mass", 1.0),
    ("unwise", 2.75),
    ("wise", 2.75),
)
MAX_CONTACT_SHEET_PX = 1024
DEFAULT_CONTACT_SHEET_WIDTH_PX = 960
DEFAULT_CONTACT_SHEET_HEIGHT_PX = 640
CONTACT_SHEET_PANELS: tuple[str, ...] = (
    "Optical",
    "Residual/NIR",
    "unWISE W1/W2",
    "W3/W4",
    "Radio",
    "SED",
)
MAD_TO_SIGMA = 1.482602218505602
NOISE_FLOOR = 1e-12


class CutoutError(ValueError):
    """Raised when a cutout file is missing, malformed, or too large."""


def band_name(path: Path) -> str:
    """Return the band key of a cutout file (file name without ``.fits.fz``)."""
    name = path.name
    return name[: -len(CUTOUT_SUFFIX)] if name.endswith(CUTOUT_SUFFIX) else path.stem


def find_cutouts(artifact_dir: Path) -> list[Path]:
    """Return all ``*.fits.fz`` files in ``artifact_dir`` sorted by name."""
    if not artifact_dir.is_dir():
        return []
    return sorted(p for p in artifact_dir.glob(f"*{CUTOUT_SUFFIX}") if p.is_file())


def load_cutout(path: Path | str) -> FloatArray:
    """Load the first 2-D image HDU of a FITS file as a detached ``float64`` array.

    The file is memory-mapped, the pixel data is copied immediately, and the file is
    closed before return, so no memmap handle escapes this function.
    """
    file_path = Path(path)
    if not file_path.is_file():
        msg = f"Cutout file not found: {file_path.name}"
        raise CutoutError(msg)
    pixels: np.ndarray | None = None
    with fits.open(file_path, memmap=True, decompress_in_memory=False) as hdul:
        for hdu in hdul:
            data = getattr(hdu, "data", None)
            if data is None:
                continue
            pixels = np.asarray(data).copy()
            del data
            break
    if pixels is None:
        msg = f"No image data in cutout: {file_path.name}"
        raise CutoutError(msg)
    if pixels.ndim != 2:
        msg = f"Cutout {file_path.name} must be 2-D, got ndim={pixels.ndim}"
        raise CutoutError(msg)
    if max(pixels.shape) > MAX_CUTOUT_SIDE_PX:
        msg = f"Cutout {file_path.name} exceeds {MAX_CUTOUT_SIDE_PX} px: {pixels.shape}"
        raise CutoutError(msg)
    return np.ascontiguousarray(pixels, dtype=np.float64)


class CutoutMetricsInput(BaseModel):
    """Tool input for ``cutout_aperture_metrics`` (local read-only file path)."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    path: str = Field(min_length=1, max_length=4096)
    aperture_radius_px: float = Field(default=3.0, gt=0.0, le=32.0)
    annulus_inner_px: float = Field(default=6.0, gt=0.0, le=64.0)
    annulus_outer_px: float = Field(default=10.0, gt=0.0, le=128.0)
    peak_nsigma: float = Field(default=5.0, gt=0.0, le=100.0)

    @model_validator(mode="after")
    def _check_radii(self) -> CutoutMetricsInput:
        if not self.aperture_radius_px < self.annulus_inner_px < self.annulus_outer_px:
            msg = "Require aperture_radius_px < annulus_inner_px < annulus_outer_px."
            raise ValueError(msg)
        return self


class CutoutMetrics(BaseModel):
    """Deterministic aperture photometry and morphology metrics for one cutout."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    shape_y: int = Field(ge=1)
    shape_x: int = Field(ge=1)
    n_nonfinite: int = Field(ge=0)
    peak_value: float
    background_median: float
    background_mad_std: float = Field(ge=0.0)
    aperture_flux: float
    aperture_snr: float
    centroid_x_px: float
    centroid_y_px: float
    centroid_offset_px: float = Field(ge=0.0)
    ellipticity: float = Field(ge=0.0, le=1.0)
    n_secondary_peaks: int = Field(ge=0)

    def as_metric_dict(self, prefix: str = "") -> dict[str, float]:
        """Flatten to ``{prefix + field: float}`` for ``FalsifierOutput.metrics``."""
        return {f"{prefix}{key}": float(value) for key, value in self.model_dump().items()}


class ResidualDetection(BaseModel):
    """One off-source residual detection returned by ``photutils``."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    x_px: float
    y_px: float
    offset_px: float = Field(ge=0.0)
    peak_value: float
    peak_snr: float = Field(ge=0.0)
    detector: Literal["daostarfinder", "segmentation"]


class OffSourceResidualResult(BaseModel):
    """Deterministic ``photutils`` off-source residual detection summary."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    n_off_source_detections: int = Field(ge=0)
    max_off_source_snr: float = Field(ge=0.0)
    min_off_source_offset_px: float | None = Field(default=None, ge=0.0)
    background_median: float
    background_std: float = Field(ge=0.0)
    exclusion_radius_px: float = Field(ge=0.0)
    threshold_nsigma: float = Field(gt=0.0)
    has_off_source_residual: bool
    detections: list[ResidualDetection] = Field(default_factory=list)


class ResidualDipoleMetrics(BaseModel):
    """Bipolar PSF-subtraction dipole ratio and peak amplitude inside a radius."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    pos_peak: float = Field(ge=0.0)
    neg_peak_abs: float = Field(ge=0.0)
    dipole_ratio: float = Field(ge=0.0)
    peak_amplitude: float = Field(ge=0.0)
    peak_snr: float = Field(ge=0.0)
    pos_peak_snr: float = Field(ge=0.0)
    neg_peak_snr: float = Field(ge=0.0)
    background_median: float
    background_std: float = Field(ge=0.0)
    radius_px: float = Field(gt=0.0)
    pixel_scale_arcsec: float = Field(gt=0.0)
    core_mask_radius_arcsec: float = Field(default=DEFAULT_RESIDUAL_CORE_MASK_RADIUS_ARCSEC, ge=0.0)
    is_bipolar_dipole: bool


class OpticalSecondaryPeakResult(BaseModel):
    """Calibrated optical secondary-peak check capped to ``6.0\"`` and ``>= 5%`` flux ratio."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    n_peaks: int = Field(ge=0)
    max_flux_ratio: float = Field(ge=0.0)
    min_offset_arcsec: float | None = Field(default=None, ge=0.0)
    max_peak_snr: float = Field(ge=0.0)
    central_peak: float = Field(ge=0.0)
    outer_radius_px: float = Field(gt=0.0)
    pixel_scale_arcsec: float = Field(gt=0.0)
    saturated_core_masked: bool = False


def read_fits_pixel_scale_arcsec(path: Path | None) -> float | None:
    """Return pixel scale [arcsec/px] from FITS header keywords/WCS, or ``None`` if absent."""
    if path is None or not path.is_file():
        return None
    try:
        with fits.open(path, memmap=True, decompress_in_memory=False) as hdul:
            for hdu in hdul:
                hdr = getattr(hdu, "header", None)
                if hdr is None:
                    continue
                for key in ("PIXSCALE", "SECPIX", "PIXSCAL1"):
                    val = hdr.get(key)
                    if isinstance(val, int | float) and math.isfinite(float(val)) and val > 0.0:
                        return float(val)
                cd11 = hdr.get("CD1_1")
                cd12 = hdr.get("CD1_2", 0.0)
                if isinstance(cd11, int | float) and isinstance(cd12, int | float):
                    scale_deg = math.hypot(float(cd11), float(cd12))
                    if math.isfinite(scale_deg) and scale_deg > 0.0:
                        return scale_deg * 3600.0
                cdelt1 = hdr.get("CDELT1")
                if (
                    isinstance(cdelt1, int | float)
                    and math.isfinite(float(cdelt1))
                    and abs(float(cdelt1)) > 0.0
                ):
                    return abs(float(cdelt1)) * 3600.0
    except OSError:
        pass
    return None


def infer_pixel_scale_arcsec(
    band: str,
    path: Path | None = None,
    *,
    fallback_scale_arcsec: float | None = None,
) -> float:
    """Return pixel scale [arcsec/px], preferring FITS header scale over scalar or band defaults."""
    header_scale = read_fits_pixel_scale_arcsec(path)
    if header_scale is not None:
        return header_scale
    if (
        fallback_scale_arcsec is not None
        and math.isfinite(fallback_scale_arcsec)
        and fallback_scale_arcsec > 0.0
    ):
        return float(fallback_scale_arcsec)
    low = band.strip().lower()
    for token, scale in DEFAULT_BAND_PIXEL_SCALE_ARCSEC:
        if token in low:
            return scale
    return DEFAULT_OPTICAL_PIXEL_SCALE_ARCSEC


def _secondary_peak_mask(
    residual: FloatArray,
    radius: FloatArray,
    threshold: float,
    exclusion_px: float,
    *,
    max_radius_px: float | None = None,
    min_peak_value: float | None = None,
) -> npt.NDArray[np.bool_]:
    """Return boolean mask of strict 3x3 local maxima passing radius and flux thresholds."""
    padded = np.pad(residual, 1, mode="constant", constant_values=-np.inf)
    centre = padded[1:-1, 1:-1]
    effective_thresh = threshold if min_peak_value is None else max(threshold, min_peak_value)
    is_peak = centre > effective_thresh
    ny, nx = residual.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbour = padded[1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
            is_peak &= centre > neighbour
    is_peak &= radius > exclusion_px
    if max_radius_px is not None:
        is_peak &= radius <= max_radius_px
    return np.asarray(is_peak, dtype=np.bool_)


def _count_secondary_peaks(
    residual: FloatArray,
    radius: FloatArray,
    threshold: float,
    exclusion_px: float,
    *,
    max_radius_px: float | None = None,
    min_peak_value: float | None = None,
) -> int:
    """Count strict 3x3 local maxima above ``threshold`` outside ``exclusion_px``."""
    mask = _secondary_peak_mask(
        residual,
        radius,
        threshold,
        exclusion_px,
        max_radius_px=max_radius_px,
        min_peak_value=min_peak_value,
    )
    return int(np.count_nonzero(mask))


def measure_residual_dipole(
    image: npt.ArrayLike,
    *,
    radius_arcsec: float = DEFAULT_OPTICAL_OUTER_RADIUS_ARCSEC,
    pixel_scale_arcsec: float = DEFAULT_OPTICAL_PIXEL_SCALE_ARCSEC,
    radius_px: float | None = None,
    center_xy: tuple[float, float] | None = None,
    core_mask_radius_arcsec: float = DEFAULT_RESIDUAL_CORE_MASK_RADIUS_ARCSEC,
) -> ResidualDipoleMetrics:
    """Measure bipolar dipole ratio ``|neg_peak| / pos_peak`` and amplitude inside ``6\"``."""
    if pixel_scale_arcsec <= 0.0 or not math.isfinite(pixel_scale_arcsec):
        msg = f"pixel_scale_arcsec must be finite and > 0, got {pixel_scale_arcsec!r}"
        raise CutoutError(msg)
    if core_mask_radius_arcsec < 0.0 or not math.isfinite(core_mask_radius_arcsec):
        msg = f"core_mask_radius_arcsec must be finite and >= 0, got {core_mask_radius_arcsec!r}"
        raise CutoutError(msg)
    r_px = float(radius_px) if radius_px is not None else float(radius_arcsec / pixel_scale_arcsec)
    if r_px <= 0.0 or not math.isfinite(r_px):
        msg = f"radius_px must be finite and > 0, got {r_px!r}"
        raise CutoutError(msg)
    core_mask_px = float(core_mask_radius_arcsec / pixel_scale_arcsec)

    data = np.array(image, dtype=np.float64, copy=True)
    if data.ndim != 2 or data.size == 0:
        msg = f"Residual image must be a non-empty 2-D array, got shape {data.shape}"
        raise CutoutError(msg)
    ny, nx = data.shape
    finite = np.isfinite(data)
    if not np.any(finite):
        return ResidualDipoleMetrics(
            pos_peak=0.0,
            neg_peak_abs=0.0,
            dipole_ratio=0.0,
            peak_amplitude=0.0,
            peak_snr=0.0,
            pos_peak_snr=0.0,
            neg_peak_snr=0.0,
            background_median=0.0,
            background_std=0.0,
            radius_px=r_px,
            pixel_scale_arcsec=pixel_scale_arcsec,
            core_mask_radius_arcsec=core_mask_radius_arcsec,
            is_bipolar_dipole=False,
        )
    fill = float(np.median(data[finite]))
    data[~finite] = fill

    _, bg_median_raw, bg_std_raw = sigma_clipped_stats(data, sigma=3.0, maxiters=5)
    bg_median = float(bg_median_raw) if math.isfinite(float(bg_median_raw)) else fill
    mad_std = float(np.median(np.abs(data - bg_median)) * MAD_TO_SIGMA)
    bg_std = float(bg_std_raw) if math.isfinite(float(bg_std_raw)) else mad_std
    noise = bg_std if bg_std > NOISE_FLOOR else mad_std
    residual = data - bg_median

    cx, cy = center_xy if center_xy is not None else ((nx - 1) / 2.0, (ny - 1) / 2.0)
    yy, xx = np.indices(data.shape, dtype=np.float64)
    radius = np.hypot(xx - cx, yy - cy)
    if core_mask_px > 0.0:
        inner = residual[(radius > core_mask_px) & (radius <= r_px)]
        if inner.size == 0:
            inner = residual[radius <= r_px]
    else:
        inner = residual[radius <= r_px]
    if inner.size == 0:
        inner = residual.ravel()

    pos_peak = max(0.0, float(np.max(inner)))
    neg_peak_abs = max(0.0, float(-np.min(inner)))
    peak_amp = max(pos_peak, neg_peak_abs)
    dipole_ratio = (neg_peak_abs / pos_peak) if pos_peak > NOISE_FLOOR else 0.0
    if noise > NOISE_FLOOR:
        pos_snr = pos_peak / noise
        neg_snr = neg_peak_abs / noise
        peak_snr = peak_amp / noise
    else:
        pos_snr = 0.0
        neg_snr = 0.0
        peak_snr = 0.0
    is_bipolar = pos_snr >= 3.0 and neg_snr >= 3.0 and (0.3 <= dipole_ratio <= 3.0)
    return ResidualDipoleMetrics(
        pos_peak=pos_peak,
        neg_peak_abs=neg_peak_abs,
        dipole_ratio=dipole_ratio,
        peak_amplitude=peak_amp,
        peak_snr=peak_snr,
        pos_peak_snr=pos_snr,
        neg_peak_snr=neg_snr,
        background_median=bg_median,
        background_std=max(0.0, noise),
        radius_px=r_px,
        pixel_scale_arcsec=pixel_scale_arcsec,
        core_mask_radius_arcsec=core_mask_radius_arcsec,
        is_bipolar_dipole=is_bipolar,
    )


def _has_saturated_optical_core(
    raw_data: FloatArray,
    finite: npt.NDArray[np.bool_],
    residual: FloatArray,
    radius: FloatArray,
    *,
    pixel_scale_arcsec: float,
    noise: float,
    peak_nsigma: float,
    saturated_core_mask_radius_arcsec: float,
) -> bool:
    """Return True when the central PSF core shows saturation, zero-clipping, or a core crater."""
    core_check_px = max(1.5, 1.5 / pixel_scale_arcsec)
    inner_center_px = max(1.5, 0.5 / pixel_scale_arcsec)
    sat_outer_px = max(core_check_px, saturated_core_mask_radius_arcsec / pixel_scale_arcsec)

    if np.any((~finite) & (radius <= core_check_px)):
        return True

    core_region = radius <= sat_outer_px
    region_peak = max(0.0, float(np.max(residual[core_region]))) if np.any(core_region) else 0.0
    if region_peak <= peak_nsigma * noise:
        return False

    inner_mask = radius <= inner_center_px
    if np.any(inner_mask) and np.any(raw_data[inner_mask] == 0.0):
        return True

    ring_mask = (radius > inner_center_px) & (radius <= sat_outer_px)
    if np.any(inner_mask) and np.any(ring_mask):
        ring_peak = max(0.0, float(np.max(residual[ring_mask])))
        center_median = float(np.median(residual[inner_mask]))
        if ring_peak > 10.0 * noise and center_median < 0.5 * ring_peak:
            return True

    plateau_mask = radius <= core_check_px
    if np.any(plateau_mask) and region_peak > 20.0 * noise:
        plateau_vals = residual[plateau_mask]
        plateau_max = float(np.max(plateau_vals))
        if (
            plateau_max > 20.0 * noise
            and int(np.count_nonzero(plateau_vals >= 0.999 * plateau_max)) >= 5
        ):
            return True
    return False


def has_zero_masked_core(
    image: npt.ArrayLike,
    *,
    core_radius_px: float = DEFAULT_ZERO_CORE_RADIUS_PX,
    min_zero_fraction: float = DEFAULT_ZERO_CORE_MIN_FRACTION,
    center_xy: tuple[float, float] | None = None,
) -> bool:
    """Return True when the central aperture is zero-masked (e.g. a 7x7 literal 0.0 core)."""
    if core_radius_px <= 0.0 or not math.isfinite(core_radius_px):
        msg = f"core_radius_px must be finite and > 0, got {core_radius_px!r}"
        raise CutoutError(msg)
    if not (0.0 < min_zero_fraction <= 1.0) or not math.isfinite(min_zero_fraction):
        msg = f"min_zero_fraction must be in (0, 1], got {min_zero_fraction!r}"
        raise CutoutError(msg)
    data = np.asarray(image, dtype=np.float64)
    if data.ndim != 2 or data.size == 0:
        msg = f"Cutout image must be a non-empty 2-D array, got shape {data.shape}"
        raise CutoutError(msg)
    ny, nx = data.shape
    cx, cy = center_xy if center_xy is not None else ((nx - 1) / 2.0, (ny - 1) / 2.0)
    yy, xx = np.indices(data.shape, dtype=np.float64)
    radius = np.hypot(xx - cx, yy - cy)
    finite = np.isfinite(data)
    core_mask = (radius <= core_radius_px) & finite
    n_core = int(np.count_nonzero(core_mask))
    if n_core == 0:
        return False
    zero_frac = float(np.count_nonzero(data[core_mask] == 0.0)) / float(n_core)
    if zero_frac >= min_zero_fraction:
        return True
    inner_mask = (radius <= min(core_radius_px, 2.0)) & finite
    n_inner = int(np.count_nonzero(inner_mask))
    if n_inner >= 9:
        inner_zero_frac = float(np.count_nonzero(data[inner_mask] == 0.0)) / float(n_inner)
        if inner_zero_frac >= 0.90:
            return True
    return False


def detect_optical_secondary_peaks(
    image: npt.ArrayLike,
    *,
    max_radius_arcsec: float = DEFAULT_OPTICAL_OUTER_RADIUS_ARCSEC,
    pixel_scale_arcsec: float = DEFAULT_OPTICAL_PIXEL_SCALE_ARCSEC,
    min_flux_ratio: float = DEFAULT_OPTICAL_MIN_FLUX_RATIO,
    aperture_radius_px: float = 3.0,
    annulus_inner_px: float = 6.0,
    annulus_outer_px: float = 10.0,
    peak_nsigma: float = 5.0,
    center_xy: tuple[float, float] | None = None,
    saturated_core_mask_radius_arcsec: float = DEFAULT_OPTICAL_SATURATED_CORE_MASK_ARCSEC,
) -> OpticalSecondaryPeakResult:
    """Detect optical secondary peaks capped to ``max_radius_arcsec`` and ``>= min_flux_ratio``."""
    if pixel_scale_arcsec <= 0.0 or not math.isfinite(pixel_scale_arcsec):
        msg = f"pixel_scale_arcsec must be finite and > 0, got {pixel_scale_arcsec!r}"
        raise CutoutError(msg)
    if max_radius_arcsec <= 0.0 or not math.isfinite(max_radius_arcsec):
        msg = f"max_radius_arcsec must be finite and > 0, got {max_radius_arcsec!r}"
        raise CutoutError(msg)
    if min_flux_ratio < 0.0 or not math.isfinite(min_flux_ratio):
        msg = f"min_flux_ratio must be finite and >= 0, got {min_flux_ratio!r}"
        raise CutoutError(msg)
    if saturated_core_mask_radius_arcsec < 0.0 or not math.isfinite(
        saturated_core_mask_radius_arcsec
    ):
        msg = (
            "saturated_core_mask_radius_arcsec must be finite and >= 0, "
            f"got {saturated_core_mask_radius_arcsec!r}"
        )
        raise CutoutError(msg)

    outer_px = float(max_radius_arcsec / pixel_scale_arcsec)
    data = np.array(image, dtype=np.float64, copy=True)
    if data.ndim != 2 or data.size == 0:
        msg = f"Cutout image must be a non-empty 2-D array, got shape {data.shape}"
        raise CutoutError(msg)
    ny, nx = data.shape
    finite = np.isfinite(data)
    if not np.any(finite):
        return OpticalSecondaryPeakResult(
            n_peaks=0,
            max_flux_ratio=0.0,
            min_offset_arcsec=None,
            max_peak_snr=0.0,
            central_peak=0.0,
            outer_radius_px=outer_px,
            pixel_scale_arcsec=pixel_scale_arcsec,
            saturated_core_masked=False,
        )
    raw_data = data.copy()
    fill = float(np.median(data[finite]))
    data[~finite] = fill

    cx, cy = center_xy if center_xy is not None else ((nx - 1) / 2.0, (ny - 1) / 2.0)
    yy, xx = np.indices(data.shape, dtype=np.float64)
    radius = np.hypot(xx - cx, yy - cy)

    annulus = (radius >= annulus_inner_px) & (radius < annulus_outer_px)
    sky = data[annulus] if np.any(annulus) else data[radius >= aperture_radius_px]
    if sky.size == 0:
        sky = data.ravel()
    background = float(np.median(sky))
    mad_std = float(np.median(np.abs(sky - background)) * MAD_TO_SIGMA)
    noise = max(mad_std, NOISE_FLOOR)
    residual = data - background

    exclusion_px = min(2.0 * aperture_radius_px, max(1.0, outer_px * 0.5))
    saturated_core_masked = saturated_core_mask_radius_arcsec > 0.0 and _has_saturated_optical_core(
        raw_data,
        finite,
        residual,
        radius,
        pixel_scale_arcsec=pixel_scale_arcsec,
        noise=noise,
        peak_nsigma=peak_nsigma,
        saturated_core_mask_radius_arcsec=saturated_core_mask_radius_arcsec,
    )
    if saturated_core_masked:
        sat_exclusion_px = float(saturated_core_mask_radius_arcsec / pixel_scale_arcsec)
        exclusion_px = max(exclusion_px, sat_exclusion_px)

    central_mask = radius <= exclusion_px
    central_peak = max(0.0, float(np.max(residual[central_mask]))) if np.any(central_mask) else 0.0
    min_peak_val = (min_flux_ratio * central_peak) if central_peak > NOISE_FLOOR else None

    mask = _secondary_peak_mask(
        residual,
        radius,
        threshold=peak_nsigma * noise,
        exclusion_px=exclusion_px,
        max_radius_px=outer_px,
        min_peak_value=min_peak_val,
    )
    n_peaks = int(np.count_nonzero(mask))
    if n_peaks == 0:
        return OpticalSecondaryPeakResult(
            n_peaks=0,
            max_flux_ratio=0.0,
            min_offset_arcsec=None,
            max_peak_snr=0.0,
            central_peak=central_peak,
            outer_radius_px=outer_px,
            pixel_scale_arcsec=pixel_scale_arcsec,
            saturated_core_masked=saturated_core_masked,
        )
    peak_vals = residual[mask]
    peak_radii_arcsec = radius[mask] * pixel_scale_arcsec
    max_peak = float(np.max(peak_vals))
    max_ratio = (max_peak / central_peak) if central_peak > NOISE_FLOOR else 0.0
    return OpticalSecondaryPeakResult(
        n_peaks=n_peaks,
        max_flux_ratio=max(0.0, max_ratio),
        min_offset_arcsec=float(np.min(peak_radii_arcsec)),
        max_peak_snr=max(0.0, max_peak / noise),
        central_peak=central_peak,
        outer_radius_px=outer_px,
        pixel_scale_arcsec=pixel_scale_arcsec,
        saturated_core_masked=saturated_core_masked,
    )


def compute_cutout_metrics(
    image: npt.ArrayLike,
    *,
    aperture_radius_px: float = 3.0,
    annulus_inner_px: float = 6.0,
    annulus_outer_px: float = 10.0,
    peak_nsigma: float = 5.0,
    center_xy: tuple[float, float] | None = None,
) -> CutoutMetrics:
    """Compute aperture photometry, centroid, ellipticity, and secondary-peak count.

    All operations are pure NumPy and deterministic. Non-finite pixels are counted and
    replaced by the background median before any sum.
    """
    data = np.array(image, dtype=np.float64, copy=True)
    if data.ndim != 2 or data.size == 0:
        msg = f"Cutout image must be a non-empty 2-D array, got shape {data.shape}"
        raise CutoutError(msg)
    ny, nx = data.shape
    finite = np.isfinite(data)
    n_nonfinite = int(data.size - np.count_nonzero(finite))
    fill = float(np.median(data[finite])) if n_nonfinite < data.size else 0.0
    data[~finite] = fill

    cx, cy = center_xy if center_xy is not None else ((nx - 1) / 2.0, (ny - 1) / 2.0)
    yy, xx = np.indices(data.shape, dtype=np.float64)
    radius = np.hypot(xx - cx, yy - cy)

    annulus = (radius >= annulus_inner_px) & (radius < annulus_outer_px)
    sky = data[annulus] if np.any(annulus) else data[radius >= aperture_radius_px]
    if sky.size == 0:
        sky = data.ravel()
    background = float(np.median(sky))
    mad_std = float(np.median(np.abs(sky - background)) * MAD_TO_SIGMA)

    residual = data - background
    aperture = radius <= aperture_radius_px
    n_aperture = int(np.count_nonzero(aperture))
    flux = float(np.sum(residual[aperture]))
    noise = max(mad_std, NOISE_FLOOR) * math.sqrt(max(n_aperture, 1))
    snr = flux / noise

    window = radius <= min(2.0 * aperture_radius_px, annulus_inner_px)
    weights = np.where(window, np.clip(residual, 0.0, None), 0.0)
    total = float(np.sum(weights))
    if total > 0.0:
        centroid_x = float(np.sum(weights * xx) / total)
        centroid_y = float(np.sum(weights * yy) / total)
        mxx = float(np.sum(weights * (xx - centroid_x) ** 2) / total)
        myy = float(np.sum(weights * (yy - centroid_y) ** 2) / total)
        mxy = float(np.sum(weights * (xx - centroid_x) * (yy - centroid_y)) / total)
        trace = mxx + myy
        ellipticity = math.sqrt((mxx - myy) ** 2 + 4.0 * mxy**2) / trace if trace > 0 else 0.0
    else:
        centroid_x, centroid_y, ellipticity = float(cx), float(cy), 0.0

    n_peaks = _count_secondary_peaks(
        residual,
        radius,
        threshold=peak_nsigma * max(mad_std, NOISE_FLOOR),
        exclusion_px=2.0 * aperture_radius_px,
    )
    return CutoutMetrics(
        shape_y=ny,
        shape_x=nx,
        n_nonfinite=n_nonfinite,
        peak_value=float(np.max(data)),
        background_median=background,
        background_mad_std=mad_std,
        aperture_flux=flux,
        aperture_snr=snr,
        centroid_x_px=centroid_x,
        centroid_y_px=centroid_y,
        centroid_offset_px=float(math.hypot(centroid_x - cx, centroid_y - cy)),
        ellipticity=min(max(ellipticity, 0.0), 1.0),
        n_secondary_peaks=n_peaks,
    )


def detect_off_source_residuals(
    image: npt.ArrayLike,
    *,
    fwhm_px: float = 3.0,
    threshold_nsigma: float = 5.0,
    exclusion_radius_px: float = 3.0,
    search_radius_px: float | None = None,
    min_npixels: int = 4,
    center_xy: tuple[float, float] | None = None,
) -> OffSourceResidualResult:
    """Detect off-source residual sources in a 2-D cutout with ``photutils``.

    Combines ``photutils.detection.DAOStarFinder`` (point-like residuals) and
    ``photutils.segmentation.detect_sources`` + ``SourceCatalog`` (extended residuals).
    """
    if fwhm_px <= 0.0:
        msg = f"fwhm_px must be > 0, got {fwhm_px!r}"
        raise CutoutError(msg)
    if threshold_nsigma <= 0.0:
        msg = f"threshold_nsigma must be > 0, got {threshold_nsigma!r}"
        raise CutoutError(msg)
    if exclusion_radius_px < 0.0:
        msg = f"exclusion_radius_px must be >= 0, got {exclusion_radius_px!r}"
        raise CutoutError(msg)

    data = np.array(image, dtype=np.float64, copy=True)
    if data.ndim != 2 or data.size == 0:
        msg = f"Residual image must be a non-empty 2-D array, got shape {data.shape}"
        raise CutoutError(msg)
    ny, nx = data.shape
    finite = np.isfinite(data)
    if not np.any(finite):
        return OffSourceResidualResult(
            n_off_source_detections=0,
            max_off_source_snr=0.0,
            min_off_source_offset_px=None,
            background_median=0.0,
            background_std=0.0,
            exclusion_radius_px=exclusion_radius_px,
            threshold_nsigma=threshold_nsigma,
            has_off_source_residual=False,
        )
    fill = float(np.median(data[finite]))
    data[~finite] = fill

    _, bg_median_raw, bg_std_raw = sigma_clipped_stats(data, sigma=3.0, maxiters=5)
    bg_median = float(bg_median_raw) if math.isfinite(float(bg_median_raw)) else fill
    mad_std = float(np.median(np.abs(data - bg_median)) * MAD_TO_SIGMA)
    bg_std = float(bg_std_raw) if math.isfinite(float(bg_std_raw)) else mad_std
    noise = bg_std if bg_std > NOISE_FLOOR else mad_std
    residual = data - bg_median

    if noise <= NOISE_FLOOR:
        return OffSourceResidualResult(
            n_off_source_detections=0,
            max_off_source_snr=0.0,
            min_off_source_offset_px=None,
            background_median=bg_median,
            background_std=max(0.0, noise),
            exclusion_radius_px=exclusion_radius_px,
            threshold_nsigma=threshold_nsigma,
            has_off_source_residual=False,
        )

    cx, cy = center_xy if center_xy is not None else ((nx - 1) / 2.0, (ny - 1) / 2.0)
    threshold = threshold_nsigma * noise
    detections: list[ResidualDetection] = []

    def _in_annulus(offset: float) -> bool:
        if offset <= exclusion_radius_px:
            return False
        return search_radius_px is None or offset <= search_radius_px

    finder = DAOStarFinder(fwhm=fwhm_px, threshold=threshold, exclude_border=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=NoDetectionsWarning)
        dao_table = finder(residual)
    if dao_table is not None:
        x_col = "x_centroid" if "x_centroid" in dao_table.colnames else "xcentroid"
        y_col = "y_centroid" if "y_centroid" in dao_table.colnames else "ycentroid"
        for row in dao_table:
            x_val = float(row[x_col])
            y_val = float(row[y_col])
            peak_val = float(row["peak"])
            if not (math.isfinite(x_val) and math.isfinite(y_val) and math.isfinite(peak_val)):
                continue
            offset = math.hypot(x_val - cx, y_val - cy)
            if not _in_annulus(offset):
                continue
            peak_snr = max(0.0, peak_val / noise)
            if peak_snr < threshold_nsigma:
                continue
            detections.append(
                ResidualDetection(
                    x_px=x_val,
                    y_px=y_val,
                    offset_px=offset,
                    peak_value=peak_val,
                    peak_snr=peak_snr,
                    detector="daostarfinder",
                )
            )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=NoDetectionsWarning)
        segm = detect_sources(residual, threshold=threshold, n_pixels=max(1, min_npixels))
    if segm is not None:
        catalog = SourceCatalog(residual, segm)
        for src in catalog:
            x_attr = getattr(src, "x_centroid", None)
            y_attr = getattr(src, "y_centroid", None)
            x_val = float(x_attr if x_attr is not None else src.xcentroid)
            y_val = float(y_attr if y_attr is not None else src.ycentroid)
            peak_val = float(src.max_value)
            if not (math.isfinite(x_val) and math.isfinite(y_val) and math.isfinite(peak_val)):
                continue
            offset = math.hypot(x_val - cx, y_val - cy)
            if not _in_annulus(offset):
                continue
            if any(math.hypot(x_val - d.x_px, y_val - d.y_px) <= fwhm_px for d in detections):
                continue
            peak_snr = max(0.0, peak_val / noise)
            if peak_snr < threshold_nsigma:
                continue
            detections.append(
                ResidualDetection(
                    x_px=x_val,
                    y_px=y_val,
                    offset_px=offset,
                    peak_value=peak_val,
                    peak_snr=peak_snr,
                    detector="segmentation",
                )
            )

    detections.sort(key=lambda d: (-d.peak_snr, d.offset_px, d.x_px, d.y_px))
    max_snr = detections[0].peak_snr if detections else 0.0
    min_offset = min((d.offset_px for d in detections), default=None)
    return OffSourceResidualResult(
        n_off_source_detections=len(detections),
        max_off_source_snr=max_snr,
        min_off_source_offset_px=min_offset,
        background_median=bg_median,
        background_std=noise,
        exclusion_radius_px=exclusion_radius_px,
        threshold_nsigma=threshold_nsigma,
        has_off_source_residual=bool(detections),
        detections=detections,
    )


def run_cutout_metrics_tool(inp: CutoutMetricsInput) -> CutoutMetrics:
    """``ToolSpec`` handler for ``cutout_aperture_metrics`` on one local file."""
    return compute_cutout_metrics(
        load_cutout(inp.path),
        aperture_radius_px=inp.aperture_radius_px,
        annulus_inner_px=inp.annulus_inner_px,
        annulus_outer_px=inp.annulus_outer_px,
        peak_nsigma=inp.peak_nsigma,
    )


def _match_panel(
    cutouts: Mapping[str, npt.ArrayLike],
    exact_keys: tuple[str, ...],
    priority_tokens: tuple[str, ...],
    *,
    exclude_tokens: tuple[str, ...] = (),
) -> tuple[str, npt.ArrayLike] | None:
    """Deterministically pick the highest-priority cutout matching a contact-sheet panel."""
    lowered = {k.strip().lower(): k for k in sorted(cutouts)}
    for key in exact_keys:
        if key in lowered:
            orig = lowered[key]
            return orig, cutouts[orig]
    for token in priority_tokens:
        for low_key, orig in lowered.items():
            if any(ex in low_key for ex in exclude_tokens):
                continue
            if token in low_key:
                return orig, cutouts[orig]
    return None


def _select_panel_cutouts(
    cutouts: Mapping[str, npt.ArrayLike],
) -> dict[str, tuple[str, npt.ArrayLike] | None]:
    """Map arbitrary cutout band names into the 5 imaging panels of the 3x2 contact sheet."""
    return {
        "Optical": _match_panel(
            cutouts,
            exact_keys=("optical", "euclid_vis", "euclid_ie", "ls_dr10", "legacy_dr10", "legacy_r"),
            priority_tokens=(
                "euclid_vis",
                "euclid_ie",
                "hst",
                "ls_dr10",
                "legacy",
                "decaps",
                "ps1",
                "panstarrs",
                "sdss",
                "optical",
            ),
            exclude_tokens=("resid",),
        ),
        "Residual/NIR": _match_panel(
            cutouts,
            exact_keys=(
                "residual/nir",
                "ls_dr10_resid",
                "legacy_resid",
                "optical_resid",
                "residual",
                "resid",
                "nir",
            ),
            priority_tokens=(
                "resid",
                "jwst",
                "euclid_nisp",
                "euclid_j",
                "euclid_h",
                "euclid_y",
                "vhs",
                "ukidss",
                "2mass",
                "nir",
            ),
        ),
        "unWISE W1/W2": _match_panel(
            cutouts,
            exact_keys=("unwise w1/w2", "unwise_w1", "unwise_w2", "wise_w1", "wise_w2", "w1", "w2"),
            priority_tokens=(
                "unwise_w1",
                "wise_w1",
                "neowise_w1",
                "unwise_w2",
                "wise_w2",
                "w1",
                "w2",
            ),
        ),
        "W3/W4": _match_panel(
            cutouts,
            exact_keys=("w3/w4", "wise_w4", "wise_w3", "allwise_w4", "allwise_w3", "w4", "w3"),
            priority_tokens=("wise_w4", "allwise_w4", "w4", "wise_w3", "allwise_w3", "w3"),
        ),
        "Radio": _match_panel(
            cutouts,
            exact_keys=("radio", "vlass", "racs", "lotss"),
            priority_tokens=("vlass", "racs", "lotss", "radio", "first", "nvss"),
        ),
    }


def _draw_no_data(axes: Axes, panel_title: str) -> None:
    """Render an explicit ``NO DATA`` placeholder panel."""
    axes.set_facecolor("#eceff4")
    axes.text(
        0.5,
        0.5,
        "NO DATA",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#4c566a",
        transform=axes.transAxes,
    )
    axes.set_title(panel_title, fontsize=9)
    axes.set_xticks([])
    axes.set_yticks([])


def _draw_image_panel(axes: Axes, panel_title: str, band: str, pixels: npt.ArrayLike) -> None:
    """Render one 2-D FITS image panel with percentile stretch and crosshair."""
    image = np.asarray(pixels, dtype=np.float64)
    if image.ndim != 2 or image.size == 0:
        _draw_no_data(axes, panel_title)
        return
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        _draw_no_data(axes, panel_title)
        return
    low = float(np.percentile(finite, 1.0))
    high = float(np.percentile(finite, 99.5))
    if high <= low:
        high = low + 1.0
    axes.imshow(
        image,
        origin="lower",
        cmap="gray",
        vmin=low,
        vmax=high,
        interpolation="nearest",
    )
    ny, nx = image.shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    axes.plot(cx, cy, marker="+", color="#ff4d4f", markersize=7, markeredgewidth=0.9)
    label = (
        panel_title if band.strip().lower() == panel_title.lower() else f"{panel_title} ({band})"
    )
    axes.set_title(label, fontsize=8.5)
    axes.set_xticks([])
    axes.set_yticks([])


def _draw_sed_panel(
    axes: Axes,
    sed_points: Sequence[Mapping[str, Any]] | None,
    sed_models: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None,
) -> None:
    """Render the log-log broadband SED panel or an explicit ``NO DATA`` placeholder."""
    if not sed_points:
        _draw_no_data(axes, "SED")
        return
    lams: list[float] = []
    fluxes: list[float] = []
    errs: list[float] = []
    for pt in sed_points:
        lam_raw = pt.get("wavelength_um")
        flux_raw = pt.get("flux_mjy")
        err_raw = pt.get("flux_err_mjy", 0.0)
        if not isinstance(lam_raw, int | float) or not isinstance(flux_raw, int | float):
            continue
        lam_v = float(lam_raw)
        flux_v = float(flux_raw)
        err_v = float(err_raw) if isinstance(err_raw, int | float) else 0.0
        if not (math.isfinite(lam_v) and math.isfinite(flux_v) and lam_v > 0.0 and flux_v > 0.0):
            continue
        lams.append(lam_v)
        fluxes.append(flux_v)
        errs.append(err_v if (math.isfinite(err_v) and err_v > 0.0) else 0.0)

    if not lams:
        _draw_no_data(axes, "SED")
        return

    order = np.argsort(np.asarray(lams, dtype=np.float64))
    lam_arr = np.asarray(lams, dtype=np.float64)[order]
    flux_arr = np.asarray(fluxes, dtype=np.float64)[order]
    err_arr = np.asarray(errs, dtype=np.float64)[order]
    clipped_err = np.minimum(err_arr, 0.9 * flux_arr)

    axes.set_facecolor("#ffffff")
    axes.errorbar(
        lam_arr,
        flux_arr,
        yerr=clipped_err if np.any(clipped_err > 0.0) else None,
        fmt="o",
        color="#1f77b4",
        markersize=3.5,
        linewidth=0.8,
        capsize=2.0,
        label="Obs",
    )
    if sed_models:
        palette = ("#d62728", "#2ca02c", "#9467bd", "#ff7f0e")
        for idx, (model_name, (m_lam, m_flux)) in enumerate(sorted(sed_models.items())):
            ml = np.asarray(m_lam, dtype=np.float64)
            mf = np.asarray(m_flux, dtype=np.float64)
            valid = np.isfinite(ml) & np.isfinite(mf) & (ml > 0.0) & (mf > 0.0)
            if np.any(valid):
                axes.plot(
                    ml[valid],
                    mf[valid],
                    linewidth=1.0,
                    color=palette[idx % len(palette)],
                    label=model_name,
                )
        axes.legend(fontsize=6, frameon=False, loc="best")
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_title("SED", fontsize=8.5)
    axes.set_xlabel("Wavelength [um]", fontsize=7)
    axes.set_ylabel("Flux [mJy]", fontsize=7)
    axes.tick_params(labelsize=6.5)
    axes.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.6)


def render_contact_sheet(
    cutouts: Mapping[str, npt.ArrayLike],
    out_path: Path,
    *,
    title: str = "",
    dpi: int = 100,
    max_size_px: int = MAX_CONTACT_SHEET_PX,
    sed_points: Sequence[Mapping[str, Any]] | None = None,
    sed_models: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
) -> Path:
    """Render a deterministic ``<= 1024 x 1024`` px 3x2 OO Matplotlib PNG contact sheet.

    Panels (fixed 2x3 layout):
    ``Optical``, ``Residual/NIR``, ``unWISE W1/W2``, ``W3/W4``, ``Radio``, and ``SED``.
    Missing panels render explicit ``NO DATA`` placeholders without raising.
    """
    if dpi <= 0:
        msg = f"dpi must be positive, got {dpi!r}"
        raise CutoutError(msg)
    if max_size_px <= 0 or max_size_px > MAX_CONTACT_SHEET_PX:
        msg = f"max_size_px must be in (0, {MAX_CONTACT_SHEET_PX}], got {max_size_px!r}"
        raise CutoutError(msg)

    width_px = min(DEFAULT_CONTACT_SHEET_WIDTH_PX, max_size_px)
    height_px = min(DEFAULT_CONTACT_SHEET_HEIGHT_PX, max_size_px)
    fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    FigureCanvasAgg(fig)
    axes_grid = fig.subplots(2, 3)

    selected = _select_panel_cutouts(cutouts)
    panel_axes = [
        ("Optical", axes_grid[0, 0]),
        ("Residual/NIR", axes_grid[0, 1]),
        ("unWISE W1/W2", axes_grid[0, 2]),
        ("W3/W4", axes_grid[1, 0]),
        ("Radio", axes_grid[1, 1]),
    ]
    for panel_title, axes in panel_axes:
        match = selected.get(panel_title)
        if match is None:
            _draw_no_data(axes, panel_title)
        else:
            band, pixels = match
            _draw_image_panel(axes, panel_title, band, pixels)

    _draw_sed_panel(axes_grid[1, 2], sed_points, sed_models)

    if title:
        fig.suptitle(title, fontsize=10, fontweight="bold")
        fig.subplots_adjust(left=0.04, right=0.98, bottom=0.08, top=0.89, wspace=0.22, hspace=0.28)
    else:
        fig.subplots_adjust(left=0.04, right=0.98, bottom=0.08, top=0.94, wspace=0.22, hspace=0.28)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="png", dpi=dpi, metadata={"Software": None})
    return out_path


_RADIO_BAND_TOKENS: tuple[str, ...] = ("vlass", "racs", "lotss", "radio", "first", "nvss")


def _is_residual_band(band: str) -> bool:
    return "resid" in band.strip().lower()


def is_radio_band(band: str) -> bool:
    """Return True when ``band`` denotes a radio survey cutout (radio-quiet FGK target)."""
    low = band.strip().lower()
    return any(token in low for token in _RADIO_BAND_TOKENS)


class CutoutApertureFalsifier:
    """Plane B quality gate: every cutout must be finite, centred, and detected."""

    name: str = "cutout_aperture_metrics"
    description: str = (
        "Deterministic aperture photometry, centroid offset, ellipticity, secondary-peak "
        "count, and photutils off-source residual detection on local memory-mapped "
        ".fits.fz cutouts (read-only, offline)."
    )

    def __init__(
        self,
        *,
        min_snr: float = 5.0,
        max_centroid_offset_px: float = 1.5,
        residual_search_radius_px: float = DEFAULT_RESIDUAL_SEARCH_RADIUS_PX,
    ) -> None:
        self.min_snr = min_snr
        self.max_centroid_offset_px = max_centroid_offset_px
        self.residual_search_radius_px = residual_search_radius_px

    def run(self, candidate: CandidateRecord, artifact_dir: Path) -> FalsifierOutput:
        """Measure every ``*.fits.fz`` cutout in ``artifact_dir``."""
        paths = find_cutouts(artifact_dir)
        if not paths:
            return FalsifierOutput(
                falsifier_name=self.name,
                candidate_id=candidate.candidate_id,
                passed=False,
                flags=["NO_CUTOUTS"],
                summary="No .fits.fz cutouts were found.",
            )
        metrics: dict[str, float] = {}
        flags: list[str] = []
        for path in paths:
            band = band_name(path)
            image = load_cutout(path)
            result = compute_cutout_metrics(image)
            metrics.update(result.as_metric_dict(prefix=f"{band}."))
            if result.n_nonfinite:
                flags.append(f"NONFINITE_PIXELS:{band}")
            if _is_residual_band(band):
                res = detect_off_source_residuals(
                    image, search_radius_px=self.residual_search_radius_px
                )
                metrics[f"{band}.off_source_residual_count"] = float(res.n_off_source_detections)
                metrics[f"{band}.off_source_residual_max_snr"] = float(res.max_off_source_snr)
                if res.has_off_source_residual:
                    flags.append(f"OFF_SOURCE_RESIDUAL:{band}")
            elif not is_radio_band(band):
                if has_zero_masked_core(image):
                    flags.append(f"ZERO_MASKED_CORE:{band}")
                    metrics[f"{band}.zero_masked_core"] = 1.0
                if result.aperture_snr < self.min_snr:
                    flags.append(f"LOW_SNR:{band}")
                if result.centroid_offset_px > self.max_centroid_offset_px:
                    flags.append(f"CENTROID_OFFSET:{band}")
                if result.n_secondary_peaks:
                    flags.append(f"SECONDARY_PEAKS:{band}")
        passed = not any(
            f.startswith(
                (
                    "NONFINITE_PIXELS",
                    "ZERO_MASKED_CORE",
                    "LOW_SNR",
                    "CENTROID_OFFSET",
                    "OFF_SOURCE_RESIDUAL",
                )
            )
            for f in flags
        )
        return FalsifierOutput(
            falsifier_name=self.name,
            candidate_id=candidate.candidate_id,
            passed=passed,
            metrics=metrics,
            flags=sorted(flags),
            summary=f"Measured {len(paths)} cutout(s); {len(flags)} flag(s).",
            artifact_paths=[p.name for p in paths],
        )

    def to_tool_spec(self) -> ToolSpec:
        """Expose the single-file metric kernel as an offline ``ToolSpec``."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_model=CutoutMetricsInput,
            output_model=CutoutMetrics,
            handler=run_cutout_metrics_tool,
            network_required=False,
        )
