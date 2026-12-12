"""Thin Marimo Tier-4 forensic review workbench (strictly read-only immutable SQLite/Parquet)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import marimo

from astrav.guardrails import CONTACT_SHEETS_DIR, EVIDENCE_PACKET_FILE, PACKETS_DIR

app = marimo.App(width="medium")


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
    }


@app.cell
def _():
    import os

    runs_root = Path(os.getenv("ASTRAV_RUNS_DIR", "./runs"))
    summary = load_review_summary(runs_root)
    options = {
        f"{row['run_id']} :: {row['candidate_id']}": (row["run_id"], row["candidate_id"])
        for row in summary["falsification_rows"]
    }
    default_key = next(iter(options), None)
    selector = (
        marimo.ui.dropdown(
            options=options,
            value=default_key,
            label="Select candidate packet",
        )
        if options
        else None
    )
    return runs_root, selector, summary


@app.cell
def _(selector, summary):
    header = marimo.md(
        f"""# ASTRA-V Tier-4 Forensic Review Workbench

- **Runs directory (read-only):** `{summary["runs_dir"]}`
- **Candidate jobs loaded:** `{len(summary["jobs"])}`
- **Tier-1.5B evidence packets:** `{len(summary["falsification_rows"])}`
- **3x2 contact sheets rendered:** `{len(summary["contact_sheets"])}`
- **Exported Parquet tables:** `{len(summary["parquet_files"])}`
- **Trace JSONL logs:** `{len(summary["jsonl_files"])}`
"""
    )
    table_view = (
        marimo.ui.table(summary["falsification_rows"][:250], selection=None)
        if summary["falsification_rows"]
        else marimo.md("_No Tier-1.5B falsification packets found yet._")
    )
    controls = [header, table_view]
    if selector is not None:
        controls.append(selector)
    marimo.vstack(controls)


@app.cell
def _(runs_root, selector):
    if selector is None or selector.value is None:
        items = [
            marimo.md("_Select a candidate above to inspect its 3x2 contact sheet and metrics._")
        ]
    else:
        sel_run_id, sel_cid = selector.value
        packet = load_candidate_evidence_packet(runs_root, sel_run_id, sel_cid)
        sheet_path = find_contact_sheet_path(runs_root, sel_run_id, sel_cid)
        items = [marimo.md(f"## Candidate `{sel_cid}` (Run `{sel_run_id}`)")]
        if sheet_path is not None:
            items.append(
                marimo.image(
                    src=sheet_path,
                    alt=f"3x2 contact sheet for {sel_cid}",
                    width=960,
                )
            )
        else:
            items.append(marimo.md("_No 3x2 contact sheet PNG available for this candidate._"))
        if packet is not None:
            falsifier_summaries = [
                {
                    "falsifier": r.get("falsifier_name"),
                    "passed": r.get("passed"),
                    "triggered_mimic": r.get("triggered_mimic"),
                    "flags": ", ".join(r.get("flags", [])),
                    "summary": r.get("summary"),
                }
                for r in packet.get("falsifier_results", [])
                if isinstance(r, dict)
            ]
            manifest_sha = packet.get("artifact_manifest_sha256", "")
            metrics_json = json.dumps(packet.get("metrics", {}), indent=2, sort_keys=True)
            items.append(marimo.md("### Tier-1.5B Falsifier Results"))
            items.append(marimo.ui.table(falsifier_summaries, selection=None))
            items.append(
                marimo.md(
                    "### Locked Provenance Metrics & Flags\n"
                    f"- **Flags:** `{packet.get('flags', [])}`\n"
                    f"- **Artifact Manifest SHA-256:** `{manifest_sha}`\n"
                    f"```json\n{metrics_json}\n```"
                )
            )
    marimo.vstack(items)


if __name__ == "__main__":
    app.run()
