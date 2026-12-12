"""Thin Marimo Tier-4 forensic review workbench (strictly read-only immutable SQLite/Parquet)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import marimo

app = marimo.App(width="medium")


def build_readonly_sqlite_uri(db_path: str | Path) -> str:
    """Return a strict SQLite URI opening ``astrav.db`` via ``?mode=ro&immutable=1``."""
    resolved = Path(db_path).resolve().as_posix()
    return f"file:{resolved}?mode=ro&immutable=1"


def open_immutable_sqlite(db_path: str | Path) -> sqlite3.Connection:
    """Open an archived ``astrav.db`` strictly read-only and immutable (safe on ``:ro`` mounts)."""
    return sqlite3.connect(build_readonly_sqlite_uri(db_path), uri=True)


def load_review_summary(runs_dir: str | Path = "./runs") -> dict[str, Any]:
    """Read exported JSONL/Parquet artifacts or read-only immutable ``astrav.db``."""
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
    return {
        "runs_dir": str(base),
        "jobs": jobs,
        "parquet_files": parquet_files,
        "jsonl_files": jsonl_files,
    }


@app.cell
def _():
    import os

    runs_root = Path(os.getenv("ASTRAV_RUNS_DIR", "./runs"))
    summary = load_review_summary(runs_root)
    return runs_root, summary


@app.cell
def _(summary):
    marimo.md(
        f"""# ASTRA-V Tier-4 Forensic Review Workbench

- **Runs directory (read-only):** `{summary["runs_dir"]}`
- **Candidate jobs loaded:** `{len(summary["jobs"])}`
- **Exported Parquet tables:** `{len(summary["parquet_files"])}`
- **Trace JSONL logs:** `{len(summary["jsonl_files"])}`

```json
{json.dumps(summary["jobs"][:20], indent=2)}
```
"""
    )


if __name__ == "__main__":
    app.run()
