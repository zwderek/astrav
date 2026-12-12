"""Plane A -> Plane B batch staging and execution helpers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from astrav.core.ports import ArtifactStore, SandboxRunner
from astrav.core.schemas import CandidateRecord, EvidencePacket, SandboxBatchRequest
from astrav.guardrails import (
    BATCH_MANIFEST_FILE,
    BLEND_FILE,
    CUTOUT_SUFFIX,
    PHOTOMETRY_FILE,
)
from astrav.stores.artifacts import LocalArtifactStore

# Zero-point flux densities (mJy) for Vega/AB magnitudes when synthesizing photometry.json.
_BAND_SPECS: dict[str, tuple[str, float, float]] = {
    "phot_g_mean_mag": ("GAIA_G", 0.622, 3.229e6),
    "phot_bp_mean_mag": ("GAIA_BP", 0.511, 3.552e6),
    "phot_rp_mean_mag": ("GAIA_RP", 0.777, 2.555e6),
    "w1mpro": ("WISE_W1", 3.368, 3.095e5),
    "w2mpro": ("WISE_W2", 4.618, 1.718e5),
    "w3mpro": ("WISE_W3", 12.082, 3.167e4),
    "w4mpro": ("WISE_W4", 22.194, 8.363e3),
}


def _mag_to_mjy(mag: float, f0_mjy: float) -> float:
    return float(f0_mjy * (10.0 ** (-0.4 * mag)))


def _read_raw_payload(
    artifact_store: ArtifactStore,
    run_id: str,
    candidate_id: str,
    plugin_name: str,
) -> dict[str, Any] | None:
    rel = f"{candidate_id}/raw/{plugin_name}.json"
    uri = (
        artifact_store.resolve_uri(run_id, rel)
        if isinstance(artifact_store, LocalArtifactStore)
        else f"{run_id}/{rel}"
    )
    if not artifact_store.exists(uri):
        return None
    return artifact_store.read_json(uri)


def _extract_photometry(raw_payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    points: list[dict[str, Any]] = []
    for payload in raw_payloads:
        records = payload.get("records", [])
        if not isinstance(records, list):
            continue
        for rec in records:
            if not isinstance(rec, dict):
                continue
            for col, (band, wav_um, f0_mjy) in _BAND_SPECS.items():
                val = rec.get(col)
                if band in seen or not isinstance(val, int | float) or isinstance(val, bool):
                    continue
                flux = _mag_to_mjy(float(val), f0_mjy)
                if flux > 0.0:
                    points.append(
                        {
                            "band": band,
                            "wavelength_um": wav_um,
                            "flux_mjy": round(flux, 6),
                            "flux_err_mjy": round(max(1e-6, flux * 0.05), 6),
                        }
                    )
                    seen.add(band)
    return points


def stage_plane_b_batch(
    *,
    run_id: str,
    candidates: list[CandidateRecord],
    artifact_store: ArtifactStore,
    input_dir: Path,
    output_dir: Path,
    falsifiers: list[str] | None = None,
) -> SandboxBatchRequest:
    """Convert harvested Plane A raw artifacts into the Plane B ``astrav-sandbox`` layout."""
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    for cand in candidates:
        cand_in = input_dir / cand.candidate_id
        cand_in.mkdir(parents=True, exist_ok=True)

        raw_payloads: list[dict[str, Any]] = []
        n_gaia_neighbors = 0
        for plugin in ("gaia_dr4", "neowise", "legacy_dr10", "radio_cutout"):
            payload = _read_raw_payload(artifact_store, run_id, cand.candidate_id, plugin)
            if payload is None:
                continue
            raw_payloads.append(payload)
            if plugin == "gaia_dr4":
                recs = payload.get("records", [])
                if isinstance(recs, list):
                    n_gaia_neighbors = max(0, len(recs) - 1)
            artifacts = payload.get("artifacts", {})
            if isinstance(artifacts, dict):
                for art_name, art_path in artifacts.items():
                    src = Path(str(art_path))
                    if src.is_file() and str(art_name).endswith(CUTOUT_SUFFIX):
                        shutil.copy2(src, cand_in / Path(str(art_name)).name)

        # Preserve any pre-staged cutouts in runs/<run_id>/<cand>/raw/*.fits.fz.
        if isinstance(artifact_store, LocalArtifactStore):
            raw_dir = artifact_store.root / run_id / cand.candidate_id / "raw"
            if raw_dir.is_dir():
                for fz in sorted(raw_dir.glob(f"*{CUTOUT_SUFFIX}")):
                    shutil.copy2(fz, cand_in / fz.name)

        phot_path = cand_in / PHOTOMETRY_FILE
        if not phot_path.exists():
            phot_points = _extract_photometry(raw_payloads)
            if phot_points:
                phot_path.write_text(
                    json.dumps(
                        {"photometry": phot_points}, allow_nan=False, sort_keys=True, indent=2
                    )
                    + "\n",
                    encoding="utf-8",
                )

        blend_path = cand_in / BLEND_FILE
        if not blend_path.exists():
            blend_payload = {
                "excess_flux_mjy": float(cand.metadata.get("excess_flux_mjy", 0.25)),
                "beam_fwhm_arcsec": 12.0,
                "centroid_offset_arcsec": float(cand.metadata.get("centroid_offset_arcsec", 0.0)),
                "astrometric_sigma_arcsec": 1.0,
                "n_gaia_neighbors": n_gaia_neighbors,
            }
            blend_path.write_text(
                json.dumps(blend_payload, allow_nan=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )

    request = SandboxBatchRequest(
        run_id=run_id,
        candidates=candidates,
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        falsifiers=list(falsifiers or []),
    )
    (input_dir / BATCH_MANIFEST_FILE).write_text(request.to_strict_json() + "\n", encoding="utf-8")
    return request


def execute_plane_b_batch(
    request: SandboxBatchRequest,
    runner: SandboxRunner,
) -> tuple[dict[str, EvidencePacket], str]:
    """Run a Plane B batch via ``SandboxRunner`` and return ``(packet_map, metrics_sha256)``."""
    result = runner.run_batch(request)
    packets = {pkt.candidate.candidate_id: pkt for pkt in result.packets}
    return packets, result.metrics_sha256
