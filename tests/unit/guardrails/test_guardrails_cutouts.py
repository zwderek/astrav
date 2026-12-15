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
from PIL import Image

from astrav.core.schemas import CandidateRecord
from astrav.guardrails import cutouts
from astrav.guardrails.cutouts import (
    CONTACT_SHEET_PANELS,
    MAX_CONTACT_SHEET_PX,
    CutoutApertureFalsifier,
    CutoutError,
    CutoutMetricsInput,
    band_name,
    compute_cutout_metrics,
    detect_off_source_residuals,
    detect_optical_secondary_peaks,
    has_zero_masked_core,
    infer_pixel_scale_arcsec,
    load_cutout,
    measure_residual_dipole,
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


def test_contact_sheet_is_png_deterministic_and_within_1024px(tmp_path: Path) -> None:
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
    with Image.open(first) as img:
        width, height = img.size
        assert width <= MAX_CONTACT_SHEET_PX
        assert height <= MAX_CONTACT_SHEET_PX
        assert width == 960
        assert height == 640

    # Missing all panels must render 6 explicit NO DATA placeholders without crashing.
    empty = render_contact_sheet(
        {}, tmp_path / "empty.png", title="no_data_cand", dpi=60, max_size_px=480
    )
    assert empty.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(empty) as img:
        assert img.size[0] <= MAX_CONTACT_SHEET_PX
        assert img.size[1] <= MAX_CONTACT_SHEET_PX

    with pytest.raises(CutoutError, match="max_size_px"):
        render_contact_sheet(stamps, tmp_path / "too_big.png", max_size_px=2048)
    with pytest.raises(CutoutError, match="dpi"):
        render_contact_sheet(stamps, tmp_path / "bad_dpi.png", dpi=0)


def test_contact_sheet_full_six_panels_and_missing_sed_handling(tmp_path: Path) -> None:
    assert CONTACT_SHEET_PANELS == (
        "Optical",
        "Residual/NIR",
        "unWISE W1/W2",
        "W3/W4",
        "Radio",
        "SED",
    )
    stamps = {
        "legacy_r": gaussian_image(amplitude=1200.0),
        "ls_dr10_resid": pattern_noise() + gaussian_image(24.0, 10.0, 200.0, background=0.0),
        "unwise_w1": gaussian_image(amplitude=900.0),
        "wise_w4": gaussian_image(amplitude=400.0),
        "vlass": gaussian_image(amplitude=50.0, background=0.0) + pattern_noise() * 0.2,
    }
    sed_points = [
        {"band": "GAIA_G", "wavelength_um": 0.622, "flux_mjy": 100.0, "flux_err_mjy": 3.0},
        {"band": "2MASS_KS", "wavelength_um": 2.159, "flux_mjy": 30.0, "flux_err_mjy": 1.0},
        {"band": "WISE_W4", "wavelength_um": 22.194, "flux_mjy": 5.0, "flux_err_mjy": 0.3},
    ]
    sed_models = {"Star+Disk": ([0.622, 2.159, 22.194], [99.0, 30.5, 5.1])}
    out = render_contact_sheet(
        stamps,
        tmp_path / "full.png",
        title="full_6panel",
        max_size_px=800,
        sed_points=sed_points,
        sed_models=sed_models,
    )
    with Image.open(out) as img:
        assert img.size[0] <= 800
        assert img.size[1] <= 800

    # All-NaN panel and non-positive SED points degrade cleanly to NO DATA.
    degraded = render_contact_sheet(
        {"optical": np.full((16, 16), np.nan)},
        tmp_path / "degraded.png",
        dpi=60,
        max_size_px=480,
        sed_points=[{"wavelength_um": 22.0, "flux_mjy": -1.0, "flux_err_mjy": 0.1}],
    )
    assert degraded.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_photutils_off_source_residual_detection_and_falsifier(tmp_path: Path) -> None:
    # Clean noise-only residual stamp has zero off-source detections.
    clean = pattern_noise(side=48, seed=1)
    clean_res = detect_off_source_residuals(clean)
    assert clean_res.has_off_source_residual is False
    assert clean_res.n_off_source_detections == 0
    assert clean_res.min_off_source_offset_px is None

    # Central residual inside exclusion radius is ignored.
    central_only = clean + gaussian_image(23.5, 23.5, 120.0, background=0.0, side=48)
    central_res = detect_off_source_residuals(central_only, exclusion_radius_px=4.0)
    assert central_res.has_off_source_residual is False

    # Off-source point residual is detected accurately.
    off_src = clean + gaussian_image(35.0, 14.0, 150.0, background=0.0, side=48)
    det_res = detect_off_source_residuals(off_src, exclusion_radius_px=4.0)
    assert det_res.has_off_source_residual is True
    assert det_res.n_off_source_detections >= 1
    assert det_res.max_off_source_snr > 10.0
    assert det_res.min_off_source_offset_px is not None
    assert abs(det_res.detections[0].x_px - 35.0) < 0.7
    assert abs(det_res.detections[0].y_px - 14.0) < 0.7

    # Extended flat-top off-source blob is caught by segmentation detector.
    extended = clean.copy()
    extended[6:13, 6:13] += 80.0
    ext_res = detect_off_source_residuals(extended, exclusion_radius_px=4.0)
    assert ext_res.has_off_source_residual is True

    # Flat and all-NaN residual stamps never crash.
    assert detect_off_source_residuals(np.zeros((24, 24))).has_off_source_residual is False
    assert detect_off_source_residuals(np.full((24, 24), np.nan)).has_off_source_residual is False

    # Falsifier integrates off-source residual detection on *resid*.fits.fz stamps.
    cand = CandidateRecord(candidate_id="resid_test", ra_deg=1.0, dec_deg=1.0)
    write_fits_fz(tmp_path / "legacy_resid.fits.fz", np.rint(off_src).astype(np.int32))
    out = CutoutApertureFalsifier().run(cand, tmp_path)
    assert not out.passed
    assert "OFF_SOURCE_RESIDUAL:legacy_resid" in out.flags
    assert out.metrics["legacy_resid.off_source_residual_count"] >= 1.0
    assert out.metrics["legacy_resid.off_source_residual_max_snr"] > 10.0


def test_radio_cutout_skips_target_detection_flags_but_keeps_metrics(tmp_path: Path) -> None:
    cand = CandidateRecord(candidate_id="radio_quiet_star", ra_deg=10.0, dec_deg=20.0)
    # Radio-quiet noise stamp with an off-center background source.
    noise_radio = pattern_noise(side=32, seed=2) + gaussian_image(
        26.0, 6.0, 200.0, background=0.0, side=32
    )
    write_fits_fz(tmp_path / "vlass.fits.fz", np.rint(noise_radio).astype(np.int32))
    out = CutoutApertureFalsifier().run(cand, tmp_path)
    assert out.passed is True
    assert out.flags == []
    assert "vlass.aperture_snr" in out.metrics

    # Non-finite pixels in radio cutouts are still flagged.
    bad_radio = np.zeros((32, 32), dtype=np.float32)
    bad_radio[0, 0] = np.nan
    write_fits_fz(tmp_path / "racs.fits.fz", bad_radio)
    out_nan = CutoutApertureFalsifier().run(cand, tmp_path)
    assert out_nan.passed is False
    assert out_nan.flags == ["NONFINITE_PIXELS:racs"]


def test_falsifier_bounds_off_source_residual_search_radius(tmp_path: Path) -> None:
    cand = CandidateRecord(candidate_id="bounded_resid", ra_deg=10.0, dec_deg=20.0)
    # 128x128 stamp (center ~63.5, 63.5): source at corner (10, 10) is ~75.7 px (> 45 px).
    far_resid = pattern_noise(side=128, seed=3) + gaussian_image(
        10.0, 10.0, 200.0, background=0.0, side=128
    )
    write_fits_fz(tmp_path / "ls_dr10_resid.fits.fz", np.rint(far_resid).astype(np.int32))
    out_far = CutoutApertureFalsifier().run(cand, tmp_path)
    assert out_far.passed is True
    assert out_far.flags == []
    assert out_far.metrics["ls_dr10_resid.off_source_residual_count"] == 0.0

    # Source inside 45 px radius (~20 px from center) IS detected.
    near_resid = far_resid + gaussian_image(83.5, 63.5, 200.0, background=0.0, side=128)
    write_fits_fz(tmp_path / "ls_dr10_resid.fits.fz", np.rint(near_resid).astype(np.int32))
    out_near = CutoutApertureFalsifier().run(cand, tmp_path)
    assert out_near.passed is False
    assert "OFF_SOURCE_RESIDUAL:ls_dr10_resid" in out_near.flags
    assert out_near.metrics["ls_dr10_resid.off_source_residual_count"] >= 1.0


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


@settings(max_examples=20, deadline=None)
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


@settings(max_examples=15, deadline=None)
@given(
    amplitude=st.floats(min_value=50.0, max_value=5000.0),
    background=st.floats(min_value=-500.0, max_value=500.0),
)
def test_flux_is_background_invariant(amplitude: float, background: float) -> None:
    base = compute_cutout_metrics(gaussian_image(amplitude=amplitude, background=0.0))
    shifted = compute_cutout_metrics(gaussian_image(amplitude=amplitude, background=background))
    assert shifted.aperture_flux == pytest.approx(base.aperture_flux, rel=1e-6, abs=1e-6)
    assert shifted.background_median - base.background_median == pytest.approx(background, abs=1e-6)


def test_measure_residual_dipole_bipolar_vs_one_sided_and_radius_cap() -> None:
    # 64x64 at 0.262"/px: 6.0" = 22.9 px around (31.5, 31.5), core mask 1.5" = 5.7 px.
    noise = pattern_noise(side=64, seed=4)
    bipolar = (
        noise
        + gaussian_image(39.5, 31.5, 120.0, background=0.0, side=64, sigma=1.4)
        - gaussian_image(23.5, 31.5, 110.0, background=0.0, side=64, sigma=1.4)
    )
    dip = measure_residual_dipole(bipolar, radius_arcsec=6.0, pixel_scale_arcsec=0.262)
    assert dip.is_bipolar_dipole is True
    assert dip.core_mask_radius_arcsec == pytest.approx(1.5)
    assert 0.7 <= dip.dipole_ratio <= 1.2
    assert dip.peak_amplitude > 90.0
    assert dip.peak_snr > 20.0

    # Pure positive off-source companion inside 6" has small dipole_ratio (not bipolar).
    one_sided = noise + gaussian_image(42.0, 31.5, 150.0, background=0.0, side=64, sigma=1.4)
    mono = measure_residual_dipole(one_sided, radius_arcsec=6.0, pixel_scale_arcsec=0.262)
    assert mono.is_bipolar_dipole is False
    assert mono.dipole_ratio < 0.2
    assert mono.pos_peak > 120.0

    # Feature outside 6.0" (e.g. corner at (5, 5), ~37.5 px = 9.8") is excluded by the 6" cap.
    far_only = noise + gaussian_image(5.0, 5.0, 400.0, background=0.0, side=64, sigma=1.4)
    far_dip = measure_residual_dipole(far_only, radius_arcsec=6.0, pixel_scale_arcsec=0.262)
    assert far_dip.peak_amplitude < 20.0


def test_detect_optical_secondary_peaks_enforces_6arcsec_cap_and_5pct_ratio(tmp_path: Path) -> None:
    # 96x96 stamp at 0.262"/px -> center (47.5, 47.5), 6.0" = 22.9 px.
    base = gaussian_image(47.5, 47.5, 1000.0, background=100.0, side=96) + pattern_noise(
        side=96, seed=7
    )
    # 1. Companion at 3.9" (15 px) with 10% flux ratio -> detected.
    near_bright = base + gaussian_image(62.5, 47.5, 100.0, background=0.0, side=96)
    res_ok = detect_optical_secondary_peaks(
        near_bright, max_radius_arcsec=6.0, pixel_scale_arcsec=0.262, min_flux_ratio=0.05
    )
    assert res_ok.n_peaks == 1
    assert res_ok.max_flux_ratio >= 0.08
    assert res_ok.min_offset_arcsec is not None and res_ok.min_offset_arcsec <= 6.0

    # 2. Faint companion at 3.9" with 2% flux ratio (< 5% cap) -> rejected.
    near_faint = base + gaussian_image(62.5, 47.5, 20.0, background=0.0, side=96)
    res_faint = detect_optical_secondary_peaks(
        near_faint, max_radius_arcsec=6.0, pixel_scale_arcsec=0.262, min_flux_ratio=0.05
    )
    assert res_faint.n_peaks == 0

    # 3. Bright companion at 9.2" (35 px > 22.9 px) -> rejected by 6.0" outer radius cap.
    far_bright = base + gaussian_image(82.5, 47.5, 500.0, background=0.0, side=96)
    res_far = detect_optical_secondary_peaks(
        far_bright, max_radius_arcsec=6.0, pixel_scale_arcsec=0.262, min_flux_ratio=0.05
    )
    assert res_far.n_peaks == 0

    # Pixel-scale inference reads WCS header or falls back to band defaults.
    assert infer_pixel_scale_arcsec("euclid_vis") == pytest.approx(0.10)
    assert infer_pixel_scale_arcsec("ls_dr10") == pytest.approx(0.262)
    hdr = fits.Header({"CD1_1": -0.10 / 3600.0, "CD1_2": 0.0})
    hdu = fits.CompImageHDU(data=np.zeros((16, 16), dtype=np.int32), header=hdr)
    fits_path = tmp_path / "custom_opt.fits.fz"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(fits_path, overwrite=True)
    assert infer_pixel_scale_arcsec("custom_opt", fits_path) == pytest.approx(0.10, rel=1e-6)
    # FITS header scale takes precedence over scalar fallback_scale_arcsec.
    assert infer_pixel_scale_arcsec(
        "custom_opt", fits_path, fallback_scale_arcsec=0.50
    ) == pytest.approx(0.10, rel=1e-6)
    assert infer_pixel_scale_arcsec(
        "custom_opt", None, fallback_scale_arcsec=0.50
    ) == pytest.approx(0.50, rel=1e-6)


def test_measure_residual_dipole_masks_central_saturated_core() -> None:
    noise = pattern_noise(side=64, seed=9)
    # Huge negative saturation crater inside r <= 1.5" (5.7 px at 0.262"/px).
    crater = noise - gaussian_image(31.5, 31.5, 10000.0, background=0.0, side=64, sigma=1.0)
    masked = measure_residual_dipole(crater, radius_arcsec=6.0, pixel_scale_arcsec=0.262)
    assert masked.peak_snr < 10.0
    assert masked.is_bipolar_dipole is False

    # Legacy unmasked call (core_mask_radius_arcsec=0.0) still sees the central crater.
    unmasked = measure_residual_dipole(
        crater, radius_arcsec=6.0, pixel_scale_arcsec=0.262, core_mask_radius_arcsec=0.0
    )
    assert unmasked.peak_snr > 500.0
    assert unmasked.is_bipolar_dipole is False

    # Real off-core bipolar dipole at ~2.5" (~9.5 px) is detected despite central crater.
    crater_plus_dipole = (
        crater
        + gaussian_image(41.0, 31.5, 150.0, background=0.0, side=64, sigma=1.4)
        - gaussian_image(22.0, 31.5, 140.0, background=0.0, side=64, sigma=1.4)
    )
    detected = measure_residual_dipole(
        crater_plus_dipole, radius_arcsec=6.0, pixel_scale_arcsec=0.262
    )
    assert detected.is_bipolar_dipole is True
    assert detected.peak_snr > 25.0


def test_detect_optical_secondary_peaks_masks_saturated_core_rings() -> None:
    noise = pattern_noise(side=96, seed=11)
    # 1. Zero-clipped saturated center with DECam i-band ring at 1.75" (6.68 px at 0.262"/px).
    zero_clipped = gaussian_image(47.5, 47.5, 4000.0, background=100.0, side=96, sigma=2.5) + noise
    zero_clipped += gaussian_image(54.2, 47.5, 600.0, background=0.0, side=96, sigma=1.1)
    zero_clipped[46:50, 46:50] = 0.0
    res_zc = detect_optical_secondary_peaks(
        zero_clipped, max_radius_arcsec=6.0, pixel_scale_arcsec=0.262, min_flux_ratio=0.05
    )
    assert res_zc.saturated_core_masked is True
    assert res_zc.n_peaks == 0

    # Real companion at 3.5" (13.4 px) outside the 2.0" saturated mask IS still detected.
    zero_clipped_plus_comp = zero_clipped + gaussian_image(
        60.9, 47.5, 500.0, background=0.0, side=96, sigma=1.2
    )
    res_comp = detect_optical_secondary_peaks(
        zero_clipped_plus_comp, max_radius_arcsec=6.0, pixel_scale_arcsec=0.262, min_flux_ratio=0.05
    )
    assert res_comp.saturated_core_masked is True
    assert res_comp.n_peaks == 1
    assert res_comp.min_offset_arcsec is not None and 3.0 <= res_comp.min_offset_arcsec <= 4.0

    # 2. Flat-top clipped saturation plateau + ring peak at 1.75".
    flat_top = (
        np.minimum(
            gaussian_image(47.5, 47.5, 80000.0, background=100.0, side=96, sigma=2.5),
            30000.0,
        )
        + gaussian_image(54.2, 47.5, 4000.0, background=0.0, side=96, sigma=1.0)
        + noise
    )
    res_ft = detect_optical_secondary_peaks(
        flat_top, max_radius_arcsec=6.0, pixel_scale_arcsec=0.262, min_flux_ratio=0.05
    )
    assert res_ft.saturated_core_masked is True
    assert res_ft.n_peaks == 0

    # 3. Unsaturated star is NOT flagged as saturated_core_masked.
    clean_star = gaussian_image(47.5, 47.5, 1000.0, background=100.0, side=96) + noise
    res_clean = detect_optical_secondary_peaks(
        clean_star, max_radius_arcsec=6.0, pixel_scale_arcsec=0.262, min_flux_ratio=0.05
    )
    assert res_clean.saturated_core_masked is False


def test_zero_masked_core_detection_and_falsifier_flag(tmp_path: Path) -> None:
    # CH24_44-like Euclid VIS stamp with 7x7 literal 0.0 core surrounded by star wings.
    euclid = gaussian_image(
        31.5, 31.5, 1200.0, background=50.0, side=64, sigma=3.5
    ) + pattern_noise(side=64, seed=5)
    euclid[28:35, 28:35] = 0.0
    assert has_zero_masked_core(euclid) is True

    # Normal star and all-NaN cutouts do not trigger zero-masked core.
    normal = gaussian_image(31.5, 31.5, 1200.0, background=50.0, side=64) + pattern_noise(
        side=64, seed=5
    )
    assert has_zero_masked_core(normal) is False
    assert has_zero_masked_core(np.full((32, 32), np.nan)) is False

    cand = CandidateRecord(candidate_id="ch24_44_like", ra_deg=12.0, dec_deg=-30.0)
    write_fits_fz(tmp_path / "euclid_vis.fits.fz", np.rint(euclid).astype(np.int32))
    out = CutoutApertureFalsifier().run(cand, tmp_path)
    assert out.passed is False
    assert "ZERO_MASKED_CORE:euclid_vis" in out.flags
    assert out.metrics["euclid_vis.zero_masked_core"] == 1.0
