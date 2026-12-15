"""Read-only SQLite/EvidencePacket loaders and append-only human-decision logger for Tier-4 UI."""

from __future__ import annotations

import json
import math
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from astrav.guardrails import CONTACT_SHEETS_DIR, EVIDENCE_PACKET_FILE, PACKETS_DIR

HUMAN_DECISIONS_SUBDIR = "human_decisions"
HUMAN_DECISIONS_FILE = "decisions.jsonl"
DEFAULT_DECISION_LABELS: tuple[str, ...] = (
    "clean_edd",
    "variable_edd",
    "agn_galaxy_blend",
    "stellar_binary",
    "wise_artifact",
    "needs_followup",
    "uncertain",
)


class HumanDecisionRecord(BaseModel):
    """Append-only human triage decision record for ``runs/human_decisions/decisions.jsonl``."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    candidate_id: str = Field(min_length=1, max_length=128)
    label: str = Field(min_length=1, max_length=128)
    reason: str = Field(default="", max_length=4096)
    elapsed_minutes: float = Field(ge=0.0, le=10080.0)
    recorded_utc: str = Field(min_length=1, max_length=64)


def resolve_decisions_log_path(
    runs_dir: str | Path = "./runs",
    *,
    decisions_path: str | Path | None = None,
) -> Path:
    """Resolve ``runs/human_decisions/decisions.jsonl`` (or ``/decisions`` bind-mount in Docker)."""
    if decisions_path is not None:
        return Path(decisions_path)
    env_dir = os.getenv("ASTRAV_DECISIONS_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / HUMAN_DECISIONS_FILE
    base = Path(runs_dir)
    default_target = base / HUMAN_DECISIONS_SUBDIR / HUMAN_DECISIONS_FILE
    docker_decisions = Path("/decisions")
    if (
        base.resolve() == Path("/runs")
        and not os.access(base, os.W_OK)
        and docker_decisions.is_dir()
        and os.access(docker_decisions, os.W_OK)
    ):
        return docker_decisions / HUMAN_DECISIONS_FILE
    return default_target


def append_human_decision(
    *,
    candidate_id: str,
    label: str,
    reason: str,
    elapsed_minutes: float,
    runs_dir: str | Path = "./runs",
    decisions_path: str | Path | None = None,
    recorded_utc: str | None = None,
) -> HumanDecisionRecord:
    """Append one validated ``HumanDecisionRecord`` JSONL line without mutating run artifacts."""
    clean_cid = candidate_id.strip()
    clean_label = label.strip()
    clean_reason = reason.strip()
    if not clean_cid:
        msg = "candidate_id must be a non-empty string."
        raise ValueError(msg)
    if not clean_label:
        msg = "label must be a non-empty string."
        raise ValueError(msg)
    if isinstance(elapsed_minutes, bool) or not math.isfinite(float(elapsed_minutes)):
        msg = f"elapsed_minutes must be finite, got {elapsed_minutes!r}."
        raise ValueError(msg)
    ts = (
        recorded_utc.strip()
        if isinstance(recorded_utc, str) and recorded_utc.strip()
        else datetime.now(UTC).isoformat().replace("+00:00", "Z")
    )
    record = HumanDecisionRecord(
        candidate_id=clean_cid,
        label=clean_label,
        reason=clean_reason,
        elapsed_minutes=round(float(elapsed_minutes), 4),
        recorded_utc=ts,
    )
    log_path = resolve_decisions_log_path(runs_dir, decisions_path=decisions_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record.model_dump(mode="json"), allow_nan=False) + "\n"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
    return record


def load_human_decisions(
    runs_dir: str | Path = "./runs",
    *,
    decisions_path: str | Path | None = None,
) -> list[HumanDecisionRecord]:
    """Read logged human decisions from ``runs/human_decisions/decisions.jsonl`` (read-only)."""
    log_path = resolve_decisions_log_path(runs_dir, decisions_path=decisions_path)
    if not log_path.is_file():
        fallback = Path(runs_dir) / HUMAN_DECISIONS_SUBDIR / HUMAN_DECISIONS_FILE
        if not fallback.is_file():
            return []
        log_path = fallback
    records: list[HumanDecisionRecord] = []
    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        records.append(HumanDecisionRecord.model_validate(parsed))
    return records


def build_readonly_sqlite_uri(db_path: str | Path) -> str:
    """Return a strict SQLite URI opening ``astrav.db`` via ``?mode=ro&immutable=1``."""
    resolved = Path(db_path).resolve().as_posix()
    return f"file:{resolved}?mode=ro&immutable=1"


def open_immutable_sqlite(db_path: str | Path) -> sqlite3.Connection:
    """Open an archived ``astrav.db`` strictly read-only and immutable (safe on ``:ro`` mounts)."""
    return sqlite3.connect(build_readonly_sqlite_uri(db_path), uri=True)


def find_contact_sheet_path(
    runs_dir: str | Path,
    run_id: str,
    candidate_id: str,
) -> Path | None:
    """Locate a candidate's 3x2 contact-sheet PNG under ``runs_dir`` (read-only)."""
    base = Path(runs_dir)
    candidates = (
        base / run_id / "sandbox_out" / CONTACT_SHEETS_DIR / f"{candidate_id}.png",
        base / run_id / CONTACT_SHEETS_DIR / f"{candidate_id}.png",
        base / CONTACT_SHEETS_DIR / f"{candidate_id}.png",
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_candidate_evidence_packet(
    runs_dir: str | Path,
    run_id: str,
    candidate_id: str,
) -> dict[str, Any] | None:
    """Load a candidate's Tier-1.5B ``EvidencePacket`` JSON strictly read-only."""
    base = Path(runs_dir)
    candidates = (
        base / run_id / candidate_id / "tier15_physics" / EVIDENCE_PACKET_FILE,
        base / run_id / "sandbox_out" / PACKETS_DIR / f"{candidate_id}.json",
        base / PACKETS_DIR / f"{candidate_id}.json",
    )
    for path in candidates:
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(loaded, dict):
                return loaded
    return None


def _as_dict(val: Any) -> dict[str, Any]:
    return dict(val) if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    return list(val) if isinstance(val, list) else []


def summarize_falsification_packet(
    packet: dict[str, Any],
    *,
    contact_sheet_path: Path | None = None,
) -> dict[str, Any]:
    """Extract Tier-1.5B falsification metrics and flags for workbench display."""
    cand = _as_dict(packet.get("candidate"))
    metrics = _as_dict(packet.get("metrics"))
    flags = [str(f) for f in _as_list(packet.get("flags"))]
    falsifiers = _as_list(packet.get("falsifier_results"))
    triggered_mimic = any(
        isinstance(res, dict) and bool(res.get("triggered_mimic")) for res in falsifiers
    )
    all_passed = bool(falsifiers) and all(
        isinstance(res, dict) and bool(res.get("passed")) for res in falsifiers
    )
    return {
        "run_id": str(packet.get("run_id", "")),
        "candidate_id": str(cand.get("candidate_id", "")),
        "ra_deg": cand.get("ra_deg"),
        "dec_deg": cand.get("dec_deg"),
        "all_passed": all_passed,
        "triggered_mimic": triggered_mimic,
        "delta_bic": metrics.get("sed_grid_bic.delta_bic"),
        "best_t_star_k": metrics.get("sed_grid_bic.best_t_star_k"),
        "best_t_dust_k": metrics.get("sed_grid_bic.best_t_dust_k"),
        "best_t_disk_opt_k": metrics.get("sed_grid_bic.best_t_disk_opt_k"),
        "excess_only_t_dust_k": metrics.get("sed_grid_bic.excess_only_t_dust_k"),
        "l_ir_over_l_star": metrics.get("sed_grid_bic.l_ir_over_l_star"),
        "p_chance_blend": metrics.get("hotdog_blend_prior.p_chance_blend"),
        "p_blend_psf": metrics.get("hotdog_blend_prior.p_blend_psf"),
        "deblending_resolution_arcsec": metrics.get(
            "hotdog_blend_prior.deblending_resolution_arcsec"
        ),
        "gaia_ruwe": metrics.get("hotdog_blend_prior.gaia_ruwe"),
        "radio_peak_snr": metrics.get("hotdog_blend_prior.radio_peak_snr"),
        "flags": flags,
        "contact_sheet": str(contact_sheet_path) if contact_sheet_path is not None else None,
    }


def load_review_summary(runs_dir: str | Path = "./runs") -> dict[str, Any]:
    """Read exported JSONL/Parquet artifacts, contact sheets, and immutable ``astrav.db``."""
    base = Path(runs_dir)
    jobs: list[dict[str, Any]] = []
    db_file = base / "astrav.db"
    if db_file.is_file():
        conn = open_immutable_sqlite(db_file)
        try:
            rows = conn.execute(
                """
                SELECT run_id, candidate_id, status, stage, attempt, artifact_manifest_sha256
                FROM candidate_jobs
                ORDER BY run_id, candidate_id
                """
            ).fetchall()
            jobs = [
                {
                    "run_id": str(r[0]),
                    "candidate_id": str(r[1]),
                    "status": str(r[2]),
                    "stage": str(r[3]),
                    "attempt": int(r[4]),
                    "artifact_manifest_sha256": str(r[5]),
                }
                for r in rows
            ]
        finally:
            conn.close()

    parquet_files = sorted(str(p) for p in base.rglob("*.parquet")) if base.exists() else []
    jsonl_files = sorted(str(p) for p in base.rglob("*.jsonl")) if base.exists() else []
    contact_sheets = (
        sorted(str(p) for p in base.rglob(f"{CONTACT_SHEETS_DIR}/*.png")) if base.exists() else []
    )

    falsification_rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for job in jobs:
        pair = (job["run_id"], job["candidate_id"])
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        pkt = load_candidate_evidence_packet(base, pair[0], pair[1])
        if pkt is not None:
            sheet = find_contact_sheet_path(base, pair[0], pair[1])
            falsification_rows.append(summarize_falsification_packet(pkt, contact_sheet_path=sheet))

    if not falsification_rows and base.exists():
        for pkt_path in sorted(base.rglob(f"{PACKETS_DIR}/*.json")):
            try:
                pkt = json.loads(pkt_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(pkt, dict):
                continue
            run_id = str(pkt.get("run_id", ""))
            cand = _as_dict(pkt.get("candidate"))
            cid = str(cand.get("candidate_id") or pkt_path.stem)
            if (run_id, cid) in seen_pairs:
                continue
            seen_pairs.add((run_id, cid))
            sheet = find_contact_sheet_path(base, run_id, cid)
            if sheet is None:
                sibling_sheet = pkt_path.parent.parent / CONTACT_SHEETS_DIR / f"{cid}.png"
                sheet = sibling_sheet if sibling_sheet.is_file() else None
            falsification_rows.append(summarize_falsification_packet(pkt, contact_sheet_path=sheet))

    return {
        "runs_dir": str(base),
        "jobs": jobs,
        "parquet_files": parquet_files,
        "jsonl_files": jsonl_files,
        "contact_sheets": contact_sheets,
        "falsification_rows": falsification_rows,
        "human_decisions": [d.model_dump(mode="json") for d in load_human_decisions(base)],
    }
