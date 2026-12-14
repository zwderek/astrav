"""``astrav-sandbox``: air-gapped Plane B batch entry point (stdlib ``argparse`` ONLY).

Subcommands::

    astrav-sandbox run-batch <manifest_json> <output_dir> [--no-contact-sheets]
    astrav-sandbox verify-handoff <packet_json> <dossier_json> <output_json>
    astrav-sandbox check-ast <script_path>
    astrav-sandbox list-tools

``run-batch`` reads a ``SandboxBatchRequest`` JSON manifest and writes, below
``output_dir``: canonical ``metrics.json``, one ``evidence_packets/<id>.json`` per
candidate, ``result.json`` (``SandboxBatchResult``), optional PNG contact sheets, and a
``sha256sum -c`` compatible ``SHA256SUMS``. Output bytes depend only on input bytes.

Exit codes: 0 success, 1 verification rejected, 2 invalid input or usage.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from astrav.core.plugins import FalsifierPlugin
from astrav.core.schemas import (
    CandidateRecord,
    EvidencePacket,
    FalsifierOutput,
    FetchStatus,
    ForensicDossier,
    SandboxBatchRequest,
    SandboxBatchResult,
)
from astrav.guardrails import (
    ASTROMETRY_FILE,
    CONTACT_SHEETS_DIR,
    METRICS_FILE,
    PACKETS_DIR,
    PHOTOMETRY_FILE,
    RESULT_FILE,
    VARIABILITY_FILE,
)
from astrav.guardrails.ast_guard import check_source
from astrav.guardrails.astrometry import (
    BailerJonesInput,
    EpochPropagationInput,
    estimate_distance_bailer_jones,
    load_astrometry,
    propagate_epoch,
)
from astrav.guardrails.canonical import (
    canonical_json,
    canonical_metrics,
    sha256_bytes,
    sha256_file,
    write_canonical_json,
    write_sha256sums,
)
from astrav.guardrails.cutouts import band_name, find_cutouts, load_cutout, render_contact_sheet
from astrav.guardrails.provenance import ProvenanceLockError, mint_verified_handoff
from astrav.guardrails.registry import (
    DEFAULT_BATCH_FALSIFIERS,
    FALSIFIER_PLUGINS,
    OFFLINE_GUARDRAIL_TOOLS,
)
from astrav.guardrails.variability import evaluate_variability, load_variability

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_INVALID = 2

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class BatchInputError(ValueError):
    """Raised when a batch manifest or its inputs are invalid."""


@dataclass(frozen=True, slots=True)
class BatchOutcome:
    """Summary of one ``run-batch`` execution."""

    run_id: str
    n_candidates: int
    metrics_sha256: str
    output_dir: Path


def _resolve_input_dir(manifest_path: Path, request: SandboxBatchRequest) -> Path:
    input_dir = Path(request.input_dir)
    if not input_dir.is_absolute():
        input_dir = manifest_path.parent / input_dir
    if not input_dir.is_dir():
        msg = f"input_dir does not exist: {request.input_dir!r}"
        raise BatchInputError(msg)
    return input_dir


def _resolve_falsifiers(names: Sequence[str]) -> list[FalsifierPlugin]:
    selected = list(names) if names else list(DEFAULT_BATCH_FALSIFIERS)
    unknown = sorted(set(selected) - set(FALSIFIER_PLUGINS))
    if unknown:
        msg = f"Unknown falsifier(s): {unknown}; known: {sorted(FALSIFIER_PLUGINS)}"
        raise BatchInputError(msg)
    if len(set(selected)) != len(selected):
        msg = f"Duplicate falsifier names in request: {selected}"
        raise BatchInputError(msg)
    return [FALSIFIER_PLUGINS[name] for name in selected]


def canonical_sha(payload: object) -> str:
    """Return the SHA-256 of the canonical JSON form of ``payload``."""
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def _artifact_manifest(cand_dir: Path) -> tuple[str, dict[str, str]]:
    """Return ``(sha256 of canonical file manifest, {name: relative_path})``."""
    if not cand_dir.is_dir():
        return canonical_sha({}), {}
    files = sorted(
        (p for p in cand_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(cand_dir).as_posix(),
    )
    manifest = {p.relative_to(cand_dir).as_posix(): sha256_file(p) for p in files}
    uris = {rel: f"{cand_dir.name}/{rel}" for rel in manifest}
    return canonical_sha(manifest), uris


def _canonical_output(output: FalsifierOutput) -> FalsifierOutput:
    return output.model_copy(
        update={
            "metrics": canonical_metrics(output.metrics),
            "flags": sorted(output.flags),
            "artifact_paths": sorted(output.artifact_paths),
        }
    )


_VALID_FETCH_STATUSES: frozenset[str] = frozenset(s.value for s in FetchStatus)


def _resolve_survey_statuses(candidate: CandidateRecord, cand_dir: Path) -> dict[str, FetchStatus]:
    """Preserve quad-state ``survey_statuses`` from candidate metadata when provided."""
    raw = candidate.metadata.get("survey_statuses")
    if isinstance(raw, Mapping):
        parsed: dict[str, FetchStatus] = {}
        for key in sorted(raw):
            val = raw[key]
            if isinstance(val, FetchStatus):
                parsed[str(key)] = val
            elif isinstance(val, str) and val in _VALID_FETCH_STATUSES:
                parsed[str(key)] = FetchStatus(val)
        if parsed:
            return parsed
    return {band_name(p): FetchStatus.OK for p in find_cutouts(cand_dir)}


def _evaluate_astrometry(
    candidate: CandidateRecord, cand_dir: Path
) -> tuple[dict[str, float], list[str]]:
    """Consume optional ``astrometry.json`` for Bailer-Jones distance and epoch propagation."""
    if not (cand_dir / ASTROMETRY_FILE).is_file():
        return {}, []
    try:
        payload = load_astrometry(cand_dir)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValidationError):
        return {}, ["astrometry:INVALID_ASTROMETRY"]
    if payload is None:
        return {}, []

    metrics: dict[str, float] = {}
    flags: list[str] = []
    distance_pc: float | None = None

    if payload.parallax_mas is not None and payload.parallax_error_mas is not None:
        est = estimate_distance_bailer_jones(
            BailerJonesInput(
                parallax_mas=payload.parallax_mas,
                parallax_error_mas=payload.parallax_error_mas,
                parallax_zp_mas=payload.parallax_zp_mas,
                length_scale_pc=payload.bailer_jones_length_scale_pc,
                r_med_geo_pc=payload.r_med_geo_pc,
                r_lo_geo_pc=payload.r_lo_geo_pc,
                r_hi_geo_pc=payload.r_hi_geo_pc,
                r_med_photogeo_pc=payload.r_med_photogeo_pc,
                r_lo_photogeo_pc=payload.r_lo_photogeo_pc,
                r_hi_photogeo_pc=payload.r_hi_photogeo_pc,
            )
        )
        distance_pc = est.distance_pc
        metrics.update(
            {
                "astrometry.distance_pc": est.distance_pc,
                "astrometry.distance_mode_pc": est.distance_mode_pc,
                "astrometry.distance_lo_pc": est.distance_lo_pc,
                "astrometry.distance_hi_pc": est.distance_hi_pc,
                "astrometry.parallax_corrected_mas": est.parallax_corrected_mas,
                "astrometry.parallax_snr": est.parallax_snr,
                "astrometry.used_bailer_jones_prior": 1.0 if est.used_bailer_jones_prior else 0.0,
            }
        )
        flags.extend(f"astrometry:{flag}" for flag in est.flags)

    if payload.target_epoch_jyear is not None:
        prop = propagate_epoch(
            EpochPropagationInput(
                ra_deg=candidate.ra_deg,
                dec_deg=candidate.dec_deg,
                epoch_jyear=payload.epoch_jyear,
                target_epoch_jyear=payload.target_epoch_jyear,
                pmra_mas_yr=(
                    payload.pmra_mas_yr
                    if payload.pmra_mas_yr is not None
                    else (candidate.pmra_mas_yr or 0.0)
                ),
                pmdec_mas_yr=(
                    payload.pmdec_mas_yr
                    if payload.pmdec_mas_yr is not None
                    else (candidate.pmdec_mas_yr or 0.0)
                ),
                distance_pc=distance_pc,
                radial_velocity_km_s=payload.radial_velocity_km_s,
            )
        )
        metrics.update(
            {
                "astrometry.propagated_ra_deg": prop.ra_deg,
                "astrometry.propagated_dec_deg": prop.dec_deg,
                "astrometry.epoch_separation_arcsec": prop.separation_arcsec,
            }
        )

    return metrics, flags


def _evaluate_variability(cand_dir: Path) -> tuple[dict[str, float], list[str]]:
    """Consume optional ``variability.json`` for NEOWISE Stetson J and empirical slope ranks."""
    if not (cand_dir / VARIABILITY_FILE).is_file():
        return {}, []
    try:
        payload = load_variability(cand_dir)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValidationError):
        return {}, ["variability:INVALID_VARIABILITY"]
    if payload is None:
        return {}, []

    result = evaluate_variability(payload)
    metrics = {f"variability.{k}": v for k, v in result.metrics.items()}
    flags = [f"variability:{flag}" for flag in result.flags]
    return metrics, flags


def _evaluate_candidate(
    request: SandboxBatchRequest,
    candidate: CandidateRecord,
    cand_dir: Path,
    plugins: Sequence[FalsifierPlugin],
) -> EvidencePacket:
    results = [_canonical_output(plugin.run(candidate, cand_dir)) for plugin in plugins]
    flat: dict[str, float] = {}
    flags: set[str] = set()
    for result in results:
        flat.update({f"{result.falsifier_name}.{k}": v for k, v in result.metrics.items()})
        flags.update(f"{result.falsifier_name}:{flag}" for flag in result.flags)
    astro_metrics, astro_flags = _evaluate_astrometry(candidate, cand_dir)
    flat.update(astro_metrics)
    flags.update(astro_flags)
    var_metrics, var_flags = _evaluate_variability(cand_dir)
    flat.update(var_metrics)
    flags.update(var_flags)
    manifest_sha, uris = _artifact_manifest(cand_dir)
    statuses = _resolve_survey_statuses(candidate, cand_dir)
    metrics = canonical_metrics(flat)
    return EvidencePacket(
        candidate=candidate,
        run_id=request.run_id,
        survey_statuses=statuses,
        metrics=metrics,
        falsifier_results=results,
        artifact_manifest_sha256=manifest_sha,
        artifact_uris=uris,
        provenance_numbers=metrics,
        flags=sorted(flags),
    )


def _metrics_payload(
    request: SandboxBatchRequest,
    falsifier_names: Sequence[str],
    packets: Sequence[EvidencePacket],
) -> dict[str, object]:
    candidates: dict[str, object] = {}
    for packet in packets:
        candidates[packet.candidate.candidate_id] = {
            "artifact_manifest_sha256": packet.artifact_manifest_sha256,
            "flags": packet.flags,
            "metrics": packet.metrics,
            "passed": {r.falsifier_name: r.passed for r in packet.falsifier_results},
            "triggered_mimic": {
                r.falsifier_name: r.triggered_mimic for r in packet.falsifier_results
            },
        }
    return {
        "schema_major": 1,
        "schema_version": "1.0",
        "run_id": request.run_id,
        "falsifiers": list(falsifier_names),
        "n_candidates": len(packets),
        "candidates": candidates,
    }


def _load_sed_points_for_sheet(cand_dir: Path) -> list[dict[str, object]] | None:
    path = cand_dir / PHOTOMETRY_FILE
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    points = raw.get("photometry") if isinstance(raw, dict) else raw
    if not isinstance(points, list):
        return None
    return [pt for pt in points if isinstance(pt, dict)]


def run_batch(
    manifest_path: Path,
    output_dir: Path,
    *,
    contact_sheets: bool = True,
) -> BatchOutcome:
    """Run every requested falsifier on every candidate and write deterministic outputs."""
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"Cannot read manifest {manifest_path.name}: {exc}"
        raise BatchInputError(msg) from exc
    try:
        request = SandboxBatchRequest.model_validate(raw)
    except ValidationError as exc:
        msg = f"Manifest is not a valid SandboxBatchRequest ({exc.error_count()} error(s))"
        raise BatchInputError(msg) from exc

    input_dir = _resolve_input_dir(manifest_path, request)
    plugins = _resolve_falsifiers(request.falsifiers)
    candidates = sorted(request.candidates, key=lambda c: c.candidate_id)
    ids = [c.candidate_id for c in candidates]
    if len(set(ids)) != len(ids):
        msg = "Duplicate candidate_id values in manifest."
        raise BatchInputError(msg)
    for cid in ids:
        if not SAFE_ID_RE.match(cid):
            msg = f"Unsafe candidate_id for a path component: {cid!r}"
            raise BatchInputError(msg)

    output_dir.mkdir(parents=True, exist_ok=True)
    packets: list[EvidencePacket] = []
    for candidate in candidates:
        cand_dir = input_dir / candidate.candidate_id
        packet = _evaluate_candidate(request, candidate, cand_dir, plugins)
        packets.append(packet)
        write_canonical_json(
            output_dir / PACKETS_DIR / f"{candidate.candidate_id}.json",
            packet.model_dump(mode="json"),
        )
        cutout_paths = find_cutouts(cand_dir)
        sed_points = _load_sed_points_for_sheet(cand_dir)
        if contact_sheets and (cutout_paths or sed_points):
            render_contact_sheet(
                {band_name(p): load_cutout(p) for p in cutout_paths},
                output_dir / CONTACT_SHEETS_DIR / f"{candidate.candidate_id}.png",
                title=candidate.candidate_id,
                sed_points=sed_points,
            )

    names = [plugin.name for plugin in plugins]
    metrics_sha = write_canonical_json(
        output_dir / METRICS_FILE, _metrics_payload(request, names, packets)
    )
    result = SandboxBatchResult(run_id=request.run_id, packets=packets, metrics_sha256=metrics_sha)
    write_canonical_json(output_dir / RESULT_FILE, result.model_dump(mode="json"))
    write_sha256sums(output_dir)
    return BatchOutcome(
        run_id=request.run_id,
        n_candidates=len(packets),
        metrics_sha256=metrics_sha,
        output_dir=output_dir,
    )


def _cmd_run_batch(args: argparse.Namespace) -> int:
    outcome = run_batch(
        Path(args.manifest_json),
        Path(args.output_dir),
        contact_sheets=not args.no_contact_sheets,
    )
    summary = {
        "metrics_sha256": outcome.metrics_sha256,
        "n_candidates": outcome.n_candidates,
        "run_id": outcome.run_id,
    }
    sys.stdout.write(json.dumps(summary, sort_keys=True, allow_nan=False) + "\n")
    return EXIT_OK


def _cmd_verify_handoff(args: argparse.Namespace) -> int:
    try:
        packet = EvidencePacket.model_validate_json(Path(args.packet_json).read_bytes())
        dossier = ForensicDossier.model_validate_json(Path(args.dossier_json).read_bytes())
    except (OSError, ValidationError) as exc:
        msg = f"Invalid verify-handoff input: {exc}"
        raise BatchInputError(msg) from exc
    try:
        handoff = mint_verified_handoff(packet, dossier)
    except ProvenanceLockError as exc:
        sys.stderr.write(canonical_json(exc.report.model_dump(mode="json")))
        return EXIT_REJECTED
    write_canonical_json(Path(args.output_json), handoff.model_dump(mode="json"))
    sys.stdout.write(json.dumps({"provenance_sha256": handoff.provenance_sha256}) + "\n")
    return EXIT_OK


def _cmd_check_ast(args: argparse.Namespace) -> int:
    path = Path(args.script_path)
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"Cannot read script {path.name}: {exc}"
        raise BatchInputError(msg) from exc
    report = check_source(source, filename=path.name)
    sys.stdout.write(canonical_json(report.model_dump(mode="json")))
    return EXIT_OK if report.passed else EXIT_REJECTED


def _cmd_list_tools(_args: argparse.Namespace) -> int:
    listing = {
        name: {
            "description": spec.description,
            "network_required": spec.network_required,
            "read_only": spec.read_only,
        }
        for name, spec in OFFLINE_GUARDRAIL_TOOLS.items()
    }
    sys.stdout.write(canonical_json(listing))
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    """Build the stdlib ``argparse`` parser for ``astrav-sandbox``."""
    parser = argparse.ArgumentParser(
        prog="astrav-sandbox",
        description="ASTRA-V air-gapped Plane B physics and verification sandbox.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    batch = sub.add_parser("run-batch", help="Run offline falsifiers on a batch manifest.")
    batch.add_argument("manifest_json", help="SandboxBatchRequest JSON manifest.")
    batch.add_argument("output_dir", help="Directory for metrics.json and checksums.")
    batch.add_argument("--no-contact-sheets", action="store_true", help="Skip PNG contact sheets.")
    batch.set_defaults(func=_cmd_run_batch)

    verify = sub.add_parser("verify-handoff", help="Tier-2.5 ProvenanceNumberLock.")
    verify.add_argument("packet_json", help="EvidencePacket JSON.")
    verify.add_argument("dossier_json", help="ForensicDossier JSON.")
    verify.add_argument("output_json", help="Path for the VerifiedRefereeHandoff JSON.")
    verify.set_defaults(func=_cmd_verify_handoff)

    ast_cmd = sub.add_parser("check-ast", help="Static AST / No-RNG guard for a script.")
    ast_cmd.add_argument("script_path", help="Python source file to check.")
    ast_cmd.set_defaults(func=_cmd_check_ast)

    tools = sub.add_parser("list-tools", help="List OFFLINE_GUARDRAIL_TOOLS.")
    tools.set_defaults(func=_cmd_list_tools)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``astrav-sandbox``. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"astrav-sandbox: error: {exc}\n")
        return EXIT_INVALID


if __name__ == "__main__":
    raise SystemExit(main())
