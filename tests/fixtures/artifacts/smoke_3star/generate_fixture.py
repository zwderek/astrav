"""Regenerate the deterministic ``smoke_3star`` Plane B fixture.

Run from the repository root::

    uv run python tests/fixtures/artifacts/smoke_3star/generate_fixture.py

The script uses no random-number generator: every pixel and flux comes from closed-form
expressions, so regenerated files are byte-identical for a fixed astropy version.

Stars:

- ``star_a``: clean 5800 K photosphere, no infrared excess (SED falsifier rejects it).
- ``star_b``: 5200 K photosphere plus 300 K warm excess, isolated (survives all checks).
- ``star_c``: 5000 K photosphere plus 350 K excess, but blended: centroid offset, Gaia
  neighbour, and a secondary W4 peak (blend falsifier flags a mimic).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
SIDE_PX = 32
PSF_SIGMA_PX = 1.6
SKY_ADU = 100.0
HC_OVER_K_UM_K = 14387.768775039337
BANDS_UM: dict[str, float] = {
    "GAIA_BP": 0.511,
    "GAIA_G": 0.622,
    "GAIA_RP": 0.777,
    "2MASS_J": 1.235,
    "2MASS_H": 1.662,
    "2MASS_KS": 2.159,
    "WISE_W1": 3.368,
    "WISE_W2": 4.618,
    "WISE_W3": 12.082,
    "WISE_W4": 22.194,
}
PERTURB_SIGMA = (0.4, -0.3, 0.2, -0.4, 0.3, -0.2, 0.1, -0.1, 0.3, -0.3)


@dataclass(frozen=True)
class Secondary:
    """A second point source added to one cutout band."""

    band: str
    x: float
    y: float
    amplitude: float


@dataclass(frozen=True)
class StarSpec:
    """Closed-form description of one fixture star."""

    ra_deg: float
    dec_deg: float
    gaia_source_id: int
    label: str
    t_star_k: float
    ks_mjy: float
    t_dust_k: float | None
    w4_dust_mjy: float
    amplitudes: dict[str, float]
    blend: dict[str, float | int]
    secondary: Secondary | None = None


STARS: dict[str, StarSpec] = {
    "star_a": StarSpec(
        ra_deg=150.1,
        dec_deg=2.2,
        gaia_source_id=3837181118100001,
        label="clean_photosphere",
        t_star_k=5800.0,
        ks_mjy=40.0,
        t_dust_k=None,
        w4_dust_mjy=0.0,
        amplitudes={"wise_w1": 2000.0, "wise_w3": 150.0, "wise_w4": 60.0},
        blend={
            "excess_flux_mjy": 0.25,
            "beam_fwhm_arcsec": 12.0,
            "centroid_offset_arcsec": 0.2,
            "astrometric_sigma_arcsec": 0.8,
            "n_gaia_neighbors": 0,
        },
    ),
    "star_b": StarSpec(
        ra_deg=210.5,
        dec_deg=-12.3,
        gaia_source_id=3837181118100002,
        label="isolated_warm_excess",
        t_star_k=5200.0,
        ks_mjy=30.0,
        t_dust_k=300.0,
        w4_dust_mjy=5.0,
        amplitudes={"wise_w1": 1800.0, "wise_w3": 800.0, "wise_w4": 500.0},
        blend={
            "excess_flux_mjy": 5.0,
            "beam_fwhm_arcsec": 12.0,
            "centroid_offset_arcsec": 0.3,
            "astrometric_sigma_arcsec": 0.8,
            "n_gaia_neighbors": 0,
        },
    ),
    "star_c": StarSpec(
        ra_deg=280.75,
        dec_deg=45.6,
        gaia_source_id=3837181118100003,
        label="blended_warm_excess",
        t_star_k=5000.0,
        ks_mjy=25.0,
        t_dust_k=350.0,
        w4_dust_mjy=5.0,
        amplitudes={"wise_w1": 1600.0, "wise_w3": 700.0, "wise_w4": 450.0},
        blend={
            "excess_flux_mjy": 5.0,
            "beam_fwhm_arcsec": 12.0,
            "centroid_offset_arcsec": 4.0,
            "astrometric_sigma_arcsec": 0.8,
            "n_gaia_neighbors": 1,
        },
        secondary=Secondary(band="wise_w4", x=25.0, y=8.0, amplitude=400.0),
    ),
}


def planck_shape(wavelength_um: float, temperature_k: float) -> float:
    """Return ``B_nu`` up to a constant factor."""
    x = HC_OVER_K_UM_K / (wavelength_um * temperature_k)
    return wavelength_um**-3 / math.expm1(x)


def photometry(spec: StarSpec) -> list[dict[str, float | str]]:
    """Return deterministic photometry for one star."""
    ks_lam = BANDS_UM["2MASS_KS"]
    w4_lam = BANDS_UM["WISE_W4"]
    points: list[dict[str, float | str]] = []
    for index, (band, lam) in enumerate(BANDS_UM.items()):
        flux = spec.ks_mjy * planck_shape(lam, spec.t_star_k) / planck_shape(ks_lam, spec.t_star_k)
        if spec.t_dust_k is not None:
            td = spec.t_dust_k
            flux += spec.w4_dust_mjy * planck_shape(lam, td) / planck_shape(w4_lam, td)
        err = 0.03 * flux + 0.02
        flux += PERTURB_SIGMA[index] * err
        points.append(
            {
                "band": band,
                "wavelength_um": lam,
                "flux_mjy": float(f"{flux:.6g}"),
                "flux_err_mjy": float(f"{err:.4g}"),
            }
        )
    return points


def gaussian(x0: float, y0: float, amplitude: float) -> np.ndarray:
    """Return a 32x32 circular Gaussian PSF image."""
    yy, xx = np.indices((SIDE_PX, SIDE_PX), dtype=np.float64)
    return amplitude * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * PSF_SIGMA_PX**2))


def cutout(amplitude: float, seed: int, secondary: Secondary | None) -> np.ndarray:
    """Return a 32x32 int32 image: Gaussian PSF + flat sky + closed-form pattern noise."""
    centre = (SIDE_PX - 1) / 2.0
    image = SKY_ADU + gaussian(centre, centre, amplitude)
    if secondary is not None:
        image += gaussian(secondary.x, secondary.y, secondary.amplitude)
    ix = np.arange(SIDE_PX)[None, :]
    iy = np.arange(SIDE_PX)[:, None]
    pattern = ((7 * ix + 13 * iy + seed) % 11) - 5
    return np.rint(image + pattern).astype(np.int32)


def write_fits_fz(path: Path, data: np.ndarray, band: str, candidate_id: str) -> None:
    """Write a GZIP_1 tile-compressed ``.fits.fz`` file."""
    header = fits.Header()
    header["BUNIT"] = "adu"
    header["BAND"] = band
    header["CANDID"] = candidate_id
    comp = fits.CompImageHDU(data=data, header=header, compression_type="GZIP_1")
    fits.HDUList([fits.PrimaryHDU(), comp]).writeto(path, overwrite=True, checksum=False)


def write_json(path: Path, payload: object) -> None:
    """Write canonical JSON with sorted keys and LF line endings."""
    text = json.dumps(payload, allow_nan=False, sort_keys=True, indent=2) + "\n"
    path.write_bytes(text.encode("utf-8"))


def candidate_record(cid: str, spec: StarSpec) -> dict[str, object]:
    """Return a ``CandidateRecord`` JSON payload."""
    return {
        "schema_major": 1,
        "schema_version": "1.0",
        "candidate_id": cid,
        "ra_deg": spec.ra_deg,
        "dec_deg": spec.dec_deg,
        "source_catalog": "smoke_3star",
        "gaia_source_id": spec.gaia_source_id,
        "epoch_jyear": 2016.0,
        "pmra_mas_yr": None,
        "pmdec_mas_yr": None,
        "metadata": {"label": spec.label},
    }


def main() -> None:
    """Regenerate every fixture file and ``manifest.sha256``."""
    candidates: list[dict[str, object]] = []
    for star_index, (cid, spec) in enumerate(sorted(STARS.items())):
        star_dir = HERE / cid
        star_dir.mkdir(parents=True, exist_ok=True)
        for band_index, (band, amplitude) in enumerate(sorted(spec.amplitudes.items())):
            secondary = spec.secondary
            extra = secondary if secondary is not None and secondary.band == band else None
            data = cutout(amplitude, 3 * star_index + band_index, extra)
            write_fits_fz(star_dir / f"{band}.fits.fz", data, band, cid)
        write_json(star_dir / "photometry.json", {"photometry": photometry(spec)})
        write_json(star_dir / "blend.json", spec.blend)
        candidates.append(candidate_record(cid, spec))
    write_json(
        HERE / "batch.json",
        {
            "schema_major": 1,
            "schema_version": "1.0",
            "run_id": "smoke_3star",
            "candidates": candidates,
            "input_dir": ".",
            "output_dir": "/outputs",
            "falsifiers": ["cutout_aperture_metrics", "sed_grid_bic", "hotdog_blend_prior"],
        },
    )
    files = sorted(
        p for p in HERE.rglob("*") if p.is_file() and p.name.endswith((".json", ".fits.fz"))
    )
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE).as_posix()}\n"
        for p in files
    ]
    (HERE / "manifest.sha256").write_bytes("".join(lines).encode("utf-8"))


if __name__ == "__main__":
    main()
