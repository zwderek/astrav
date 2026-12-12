"""Memory-mapped ``.fits.fz`` cutout metrics and OO Matplotlib contact-sheet tests."""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits
from guardrails_testkit import gaussian_image, pattern_noise, write_fits_fz
from hypothesis import given, settings
from hypothesis import strategies as st

from astrav.core.schemas import CandidateRecord
from astrav.guardrails import cutouts
from astrav.guardrails.cutouts import (
    CutoutApertureFalsifier,
    CutoutError,
    CutoutMetricsInput,
    band_name,
    compute_cutout_metrics,
    load_cutout,
    render_contact_sheet,
    run_cutout_metrics_tool,
)

pytestmark = pytest.mark.unit


def test_load_cutout_uses_memmap_and_returns_detached_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_fits_fz(tmp_path / "w4.fits.fz", np.rint(gaussian_image()).astype(np.int32))
    calls: list[dict[str, Any]] = []
    real_open = fits.open

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return real_open(*args, **kwargs)

    monkeypatch.setattr(cutouts.fits, "open", spy)
    data = load_cutout(path)
    assert calls == [{"memmap": True, "decompress_in_memory": False}]
    assert data.dtype == np.float64
    assert data.shape == (32, 32)
    assert not isinstance(data, np.memmap)
    assert data.flags.owndata or data.base is None
    data[0, 0] = -1.0
    assert load_cutout(path)[0, 0] != -1.0
    path.unlink()
    assert not path.exists()


def test_load_cutout_reads_uncompressed_and_rice_files(tmp_path: Path) -> None:
    image = np.rint(gaussian_image(amplitude=500.0)).astype(np.int32)
    rice = write_fits_fz(tmp_path / "rice.fits.fz", image, compression="RICE_1")
    plain = tmp_path / "plain.fits"
    fits.PrimaryHDU(image).writeto(plain)
    np.testing.assert_array_equal(load_cutout(rice), image.astype(np.float64))
    np.testing.assert_array_equal(load_cutout(plain), image.astype(np.float64))


def test_load_cutout_rejects_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(CutoutError, match="not found"):
        load_cutout(tmp_path / "missing.fits.fz")
    empty = tmp_path / "empty.fits"
    fits.PrimaryHDU().writeto(empty)
    with pytest.raises(CutoutError, match="No image data"):
        load_cutout(empty)
    cube = tmp_path / "cube.fits"
    fits.PrimaryHDU(np.zeros((2, 4, 4), dtype=np.int16)).writeto(cube)
    with pytest.raises(CutoutError, match="2-D"):
        load_cutout(cube)
    big = tmp_path / "big.fits"
    fits.PrimaryHDU(np.zeros((300, 300), dtype=np.int16)).writeto(big)
    with pytest.raises(CutoutError, match="exceeds"):
        load_cutout(big)


def test_metrics_on_centred_star() -> None:
    image = gaussian_image(amplitude=1000.0) + pattern_noise()
    metrics = compute_cutout_metrics(image)
    assert metrics.shape_x == metrics.shape_y == 32
    assert metrics.n_nonfinite == 0
    assert metrics.centroid_offset_px < 0.1
    assert metrics.aperture_snr > 100.0
    assert metrics.n_secondary_peaks == 0
    assert abs(metrics.background_median - 100.0) < 1.0
    assert metrics.ellipticity < 0.05


def test_secondary_peak_and_nonfinite_pixels_are_counted() -> None:
    image = gaussian_image(amplitude=1000.0) + gaussian_image(25.0, 8.0, 400.0, background=0.0)
    image[2, 2] = np.nan
    image[3, 30] = np.inf
    metrics = compute_cutout_metrics(image)
    assert metrics.n_secondary_peaks == 1
    assert metrics.n_nonfinite == 2
    assert math.isfinite(metrics.aperture_flux)


def test_flat_image_has_finite_metrics() -> None:
    metrics = compute_cutout_metrics(np.full((32, 32), 7.0))
    assert metrics.aperture_flux == 0.0
    assert metrics.aperture_snr == 0.0
    assert metrics.centroid_offset_px == 0.0
    assert metrics.n_secondary_peaks == 0


def test_all_nan_image_is_handled() -> None:
    metrics = compute_cutout_metrics(np.full((16, 16), np.nan))
    assert metrics.n_nonfinite == 256
    assert metrics.aperture_flux == 0.0


def test_metrics_reject_non_2d_arrays() -> None:
    with pytest.raises(CutoutError):
        compute_cutout_metrics(np.zeros(10))


def test_tool_input_validates_radii() -> None:
    with pytest.raises(ValueError, match="annulus"):
        CutoutMetricsInput(path="x.fits.fz", aperture_radius_px=7.0, annulus_inner_px=6.0)


def test_tool_handler_reads_file(tmp_path: Path) -> None:
    path = write_fits_fz(tmp_path / "w1.fits.fz", np.rint(gaussian_image()).astype(np.int32))
    out = run_cutout_metrics_tool(CutoutMetricsInput(path=str(path)))
    assert out.centroid_offset_px < 0.05


def test_falsifier_flags_low_snr_and_offsets(tmp_path: Path) -> None:
    cand = CandidateRecord(candidate_id="c1", ra_deg=1.0, dec_deg=1.0)
    plugin = CutoutApertureFalsifier()
    assert plugin.run(cand, tmp_path).flags == ["NO_CUTOUTS"]
    write_fits_fz(tmp_path / "wise_w1.fits.fz", np.rint(gaussian_image()).astype(np.int32))
    faint = gaussian_image(amplitude=2.0) + pattern_noise()
    write_fits_fz(tmp_path / "wise_w4.fits.fz", np.rint(faint).astype(np.int32))
    shifted = gaussian_image(18.5, 15.5, 800.0)
    write_fits_fz(tmp_path / "wise_w3.fits.fz", np.rint(shifted).astype(np.int32))
    out = plugin.run(cand, tmp_path)
    assert not out.passed
    assert "LOW_SNR:wise_w4" in out.flags
    assert "CENTROID_OFFSET:wise_w3" in out.flags
    assert out.artifact_paths == ["wise_w1.fits.fz", "wise_w3.fits.fz", "wise_w4.fits.fz"]
    assert out.metrics["wise_w1.shape_x"] == 32.0
    assert plugin.to_tool_spec().network_required is False


def test_band_name_strips_double_suffix() -> None:
    assert band_name(Path("wise_w4.fits.fz")) == "wise_w4"
    assert band_name(Path("legacy_r.fits")) == "legacy_r"


def test_contact_sheet_is_png_and_deterministic(tmp_path: Path) -> None:
    stamps = {
        "wise_w1": gaussian_image(),
        "wise_w4": gaussian_image(amplitude=50.0) + pattern_noise(),
    }
    first = render_contact_sheet(stamps, tmp_path / "a.png", title="cand")
    second = render_contact_sheet(stamps, tmp_path / "b.png", title="cand")
    data = first.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert data == second.read_bytes()
    assert b"Software" not in data
    with pytest.raises(CutoutError):
        render_contact_sheet({}, tmp_path / "c.png")


def test_cutouts_module_never_uses_pyplot() -> None:
    tree = ast.parse(inspect.getsource(cutouts))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
    assert not any("pyplot" in name for name in imported)
    assert "matplotlib.figure.Figure" in imported
    assert "matplotlib.backends.backend_agg.FigureCanvasAgg" in imported


@settings(max_examples=60, deadline=None)
@given(
    dx=st.floats(min_value=-2.0, max_value=2.0),
    dy=st.floats(min_value=-2.0, max_value=2.0),
    amplitude=st.floats(min_value=200.0, max_value=5000.0),
)
def test_centroid_recovers_true_position(dx: float, dy: float, amplitude: float) -> None:
    metrics = compute_cutout_metrics(gaussian_image(15.5 + dx, 15.5 + dy, amplitude))
    assert abs(metrics.centroid_x_px - (15.5 + dx)) < 0.35
    assert abs(metrics.centroid_y_px - (15.5 + dy)) < 0.35
    assert metrics.aperture_flux > 0.0
    assert 0.0 <= metrics.ellipticity <= 1.0


@settings(max_examples=40, deadline=None)
@given(
    amplitude=st.floats(min_value=50.0, max_value=5000.0),
    background=st.floats(min_value=-500.0, max_value=500.0),
)
def test_flux_is_background_invariant(amplitude: float, background: float) -> None:
    base = compute_cutout_metrics(gaussian_image(amplitude=amplitude, background=0.0))
    shifted = compute_cutout_metrics(gaussian_image(amplitude=amplitude, background=background))
    assert shifted.aperture_flux == pytest.approx(base.aperture_flux, rel=1e-6, abs=1e-6)
    assert shifted.background_median - base.background_median == pytest.approx(background, abs=1e-6)
