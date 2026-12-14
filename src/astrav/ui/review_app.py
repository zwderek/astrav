"""Thin Marimo Tier-4 forensic review workbench (strictly read-only immutable SQLite/Parquet)."""

from __future__ import annotations

import json
from pathlib import Path

import marimo

from astrav.ui.data import (
    DEFAULT_DECISION_LABELS,
    HUMAN_DECISIONS_FILE,
    HUMAN_DECISIONS_SUBDIR,
    HumanDecisionRecord,
    append_human_decision,
    build_readonly_sqlite_uri,
    find_contact_sheet_path,
    load_candidate_evidence_packet,
    load_human_decisions,
    load_review_summary,
    open_immutable_sqlite,
    resolve_decisions_log_path,
    summarize_falsification_packet,
)

__all__ = [
    "DEFAULT_DECISION_LABELS",
    "HUMAN_DECISIONS_FILE",
    "HUMAN_DECISIONS_SUBDIR",
    "HumanDecisionRecord",
    "app",
    "append_human_decision",
    "build_readonly_sqlite_uri",
    "find_contact_sheet_path",
    "load_candidate_evidence_packet",
    "load_human_decisions",
    "load_review_summary",
    "open_immutable_sqlite",
    "resolve_decisions_log_path",
    "summarize_falsification_packet",
]

app = marimo.App(width="medium")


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
- **Logged human decisions:** `{len(summary.get("human_decisions", []))}`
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


@app.cell
def _(selector):
    decision_form = None
    if selector is not None and selector.value is not None:
        _, form_cid = selector.value
        decision_form = (
            marimo.md(
                f"### Record Human Triage Decision for `{form_cid}`\n"
                "- **Disposition label:** {label}\n"
                "- **Elapsed review time (minutes):** {elapsed_minutes}\n"
                "- **Scientific rationale:** {reason}"
            )
            .batch(
                label=marimo.ui.dropdown(
                    options=list(DEFAULT_DECISION_LABELS),
                    value=DEFAULT_DECISION_LABELS[0],
                    label="Disposition",
                ),
                elapsed_minutes=marimo.ui.number(
                    start=0.0,
                    stop=1440.0,
                    step=0.5,
                    value=1.0,
                    label="Minutes",
                ),
                reason=marimo.ui.text_area(
                    placeholder="Record archival vetting rationale...",
                    label="Reason",
                ),
            )
            .form(submit_button_label="Append Decision to JSONL")
        )
        marimo.vstack([decision_form])
    return (decision_form,)


@app.cell
def _(decision_form, runs_root, selector):
    status_views = []
    if selector is not None and selector.value is not None:
        _, active_cid = selector.value
        if decision_form is not None and decision_form.value is not None:
            submitted = decision_form.value
            saved = append_human_decision(
                candidate_id=active_cid,
                label=str(submitted["label"]),
                reason=str(submitted["reason"]),
                elapsed_minutes=float(submitted["elapsed_minutes"]),
                runs_dir=runs_root,
            )
            status_views.append(
                marimo.md(
                    f"Recorded decision `{saved.label}` for `{saved.candidate_id}` "
                    f"at `{saved.recorded_utc}`."
                )
            )
        prior = [
            d.model_dump(mode="json")
            for d in load_human_decisions(runs_root)
            if d.candidate_id == active_cid
        ]
        if prior:
            status_views.append(marimo.md(f"#### Prior Logged Decisions for `{active_cid}`"))
            status_views.append(marimo.ui.table(prior, selection=None))
    if status_views:
        marimo.vstack(status_views)


if __name__ == "__main__":
    app.run()
