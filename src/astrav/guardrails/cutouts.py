"""Memory-mapped ``.fits.fz`` cutout metrics and OO Matplotlib contact sheets.

Hygiene rules (16 GB host, read-only air-gapped container):

- Open every file with ``fits.open(path, memmap=True, decompress_in_memory=False)``,
  take an immediate ``.copy()`` of the pixel array, and close the file at once.
- Render plots only with the object-oriented ``Figure`` + ``FigureCanvasAgg`` API.
  Never import the global-state plotting module of Matplotlib.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt
from astropy.io import fits
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from pydantic import BaseModel, ConfigDict, Field, model_validator

from astrav.core.schemas import CandidateRecord, FalsifierOutput
from astrav.core.tools import ToolSpec
from astrav.guardrails import CUTOUT_SUFFIX

FloatArray = npt.NDArray[np.float64]

MAX_CUTOUT_SIDE_PX = 256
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


def _count_secondary_peaks(
    residual: FloatArray,
    radius: FloatArray,
    threshold: float,
    exclusion_px: float,
) -> int:
    """Count strict 3x3 local maxima above ``threshold`` outside ``exclusion_px``."""
    padded = np.pad(residual, 1, mode="constant", constant_values=-np.inf)
    centre = padded[1:-1, 1:-1]
    is_peak = centre > threshold
    ny, nx = residual.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbour = padded[1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
            is_peak &= centre > neighbour
    is_peak &= radius > exclusion_px
    return int(np.count_nonzero(is_peak))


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


def run_cutout_metrics_tool(inp: CutoutMetricsInput) -> CutoutMetrics:
    """``ToolSpec`` handler for ``cutout_aperture_metrics`` on one local file."""
    return compute_cutout_metrics(
        load_cutout(inp.path),
        aperture_radius_px=inp.aperture_radius_px,
        annulus_inner_px=inp.annulus_inner_px,
        annulus_outer_px=inp.annulus_outer_px,
        peak_nsigma=inp.peak_nsigma,
    )


def render_contact_sheet(
    cutouts: Mapping[str, npt.ArrayLike],
    out_path: Path,
    *,
    title: str = "",
    dpi: int = 80,
) -> Path:
    """Render a deterministic PNG contact sheet with ``Figure`` + ``FigureCanvasAgg``."""
    names = sorted(cutouts)
    if not names:
        msg = "At least one cutout is required for a contact sheet."
        raise CutoutError(msg)
    fig = Figure(figsize=(2.0 * len(names), 2.4), dpi=dpi)
    FigureCanvasAgg(fig)
    for index, name in enumerate(names, start=1):
        image = np.asarray(cutouts[name], dtype=np.float64)
        finite = image[np.isfinite(image)]
        low, high = (
            (float(np.percentile(finite, 1.0)), float(np.percentile(finite, 99.5)))
            if finite.size
            else (0.0, 1.0)
        )
        if high <= low:
            high = low + 1.0
        axes = fig.add_subplot(1, len(names), index)
        axes.imshow(
            image,
            origin="lower",
            cmap="gray",
            vmin=low,
            vmax=high,
            interpolation="nearest",
        )
        axes.set_title(name, fontsize=8)
        axes.set_xticks([])
        axes.set_yticks([])
    if title:
        fig.suptitle(title, fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="png", metadata={"Software": None})
    return out_path


class CutoutApertureFalsifier:
    """Plane B quality gate: every cutout must be finite, centred, and detected."""

    name: str = "cutout_aperture_metrics"
    description: str = (
        "Deterministic aperture photometry, centroid offset, ellipticity, and secondary-peak "
        "count on local memory-mapped .fits.fz cutouts (read-only, offline)."
    )

    def __init__(self, *, min_snr: float = 5.0, max_centroid_offset_px: float = 1.5) -> None:
        self.min_snr = min_snr
        self.max_centroid_offset_px = max_centroid_offset_px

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
            result = compute_cutout_metrics(load_cutout(path))
            metrics.update(result.as_metric_dict(prefix=f"{band}."))
            if result.n_nonfinite:
                flags.append(f"NONFINITE_PIXELS:{band}")
            if result.aperture_snr < self.min_snr:
                flags.append(f"LOW_SNR:{band}")
            if result.centroid_offset_px > self.max_centroid_offset_px:
                flags.append(f"CENTROID_OFFSET:{band}")
            if result.n_secondary_peaks:
                flags.append(f"SECONDARY_PEAKS:{band}")
        passed = not any(
            f.startswith(("NONFINITE_PIXELS", "LOW_SNR", "CENTROID_OFFSET")) for f in flags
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
