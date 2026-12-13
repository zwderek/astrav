"""Zero-daemon Rich inspector over ``astrav.db`` and ``runs/<run_id>/traces.jsonl``."""

from __future__ import annotations

import json
import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from astrav.stores.ledgers import TrialLedger


def open_readonly_db(db_path: Path, *, immutable: bool = False) -> sqlite3.Connection:
    """Open ``astrav.db`` in read-only mode (optional ``immutable=1`` for ``:ro`` mounts)."""
    resolved = db_path.resolve().as_posix()
    suffix = "?mode=ro&immutable=1" if immutable else "?mode=ro"
    return sqlite3.connect(f"file:{resolved}{suffix}", uri=True)


def collect_run_inspection(
    db_path: Path,
    *,
    traces_path: Path | None = None,
    immutable: bool = False,
) -> dict[str, Any]:
    """Collect run summary, job counts, USD spend, trial-chain status, and recent OTel spans."""
    summary: dict[str, Any] = {
        "db_path": str(db_path),
        "runs": [],
        "job_counts": {},
        "total_cost_usd": "0",
        "trial_chain_valid": True,
        "trial_rows": 0,
        "sub_source_health": {},
        "recent_spans": [],
    }
    if db_path.is_file():
        conn = open_readonly_db(db_path, immutable=immutable)
        try:
            runs = conn.execute(
                "SELECT run_id, plane_b_container_digest, status, created_utc "
                "FROM runs ORDER BY created_utc DESC"
            ).fetchall()
            summary["runs"] = [
                {
                    "run_id": str(r[0]),
                    "plane_b_container_digest": str(r[1]),
                    "status": str(r[2]),
                    "created_utc": str(r[3]),
                }
                for r in runs
            ]
            for run_row in summary["runs"]:
                health_path = db_path.parent / str(run_row["run_id"]) / "sub_source_health.json"
                if health_path.is_file():
                    summary["sub_source_health"][str(run_row["run_id"])] = json.loads(
                        health_path.read_text(encoding="utf-8")
                    )
            counts = conn.execute(
                "SELECT status, COUNT(*) FROM candidate_jobs GROUP BY status ORDER BY status"
            ).fetchall()
            summary["job_counts"] = {str(r[0]): int(r[1]) for r in counts}
            costs = conn.execute("SELECT cost_usd FROM llm_cost_ledger").fetchall()
            total_cost = sum((Decimal(str(r[0])) for r in costs), Decimal("0"))
            summary["total_cost_usd"] = str(total_cost)
            valid, count = TrialLedger(conn).verify_chain()
            summary["trial_chain_valid"] = valid
            summary["trial_rows"] = count
        finally:
            conn.close()

    if traces_path is not None and traces_path.is_file():
        lines = traces_path.read_text(encoding="utf-8").splitlines()[-20:]
        summary["recent_spans"] = [json.loads(line) for line in lines if line.strip()]
    return summary


def render_run_inspection(
    db_path: Path,
    *,
    traces_path: Path | None = None,
    immutable: bool = False,
    console: Console | None = None,
) -> dict[str, Any]:
    """Render a zero-daemon Rich summary over ``astrav.db`` and ``traces.jsonl``."""
    out = console or Console()
    data = collect_run_inspection(db_path, traces_path=traces_path, immutable=immutable)

    table = Table(title="ASTRA-V Run Inspection")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Database", data["db_path"])
    table.add_row("Runs", str(len(data["runs"])))
    table.add_row("Job Counts", json.dumps(data["job_counts"], sort_keys=True))
    table.add_row("Total LLM Spend (USD)", f"${data['total_cost_usd']}")
    table.add_row(
        "Trial Ledger Chain",
        f"{'VALID' if data['trial_chain_valid'] else 'CORRUPT'} ({data['trial_rows']} rows)",
    )
    table.add_row("Recent Spans", str(len(data["recent_spans"])))
    out.print(table)
    return data
