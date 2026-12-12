"""Cold-case table SourcePlugin reading CSV, JSON, or Parquet target lists."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from astrav.core.schemas import CandidateRecord, SelectionManifest


def _row_to_candidate(row: dict[str, Any], default_catalog: str) -> CandidateRecord:
    known = {
        "candidate_id",
        "ra_deg",
        "dec_deg",
        "source_catalog",
        "gaia_source_id",
        "epoch_jyear",
        "pmra_mas_yr",
        "pmdec_mas_yr",
        "metadata",
    }
    extra = {k: v for k, v in row.items() if k not in known and v not in ("", None)}
    raw_meta = row.get("metadata")
    meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
    meta.update(extra)
    gaia_raw = row.get("gaia_source_id")
    return CandidateRecord(
        candidate_id=str(row["candidate_id"]),
        ra_deg=float(row["ra_deg"]),
        dec_deg=float(row["dec_deg"]),
        source_catalog=str(row.get("source_catalog") or default_catalog),
        gaia_source_id=int(gaia_raw) if gaia_raw not in (None, "") else None,
        epoch_jyear=(
            float(row["epoch_jyear"]) if row.get("epoch_jyear") not in (None, "") else 2016.0
        ),
        pmra_mas_yr=float(row["pmra_mas_yr"]) if row.get("pmra_mas_yr") not in (None, "") else None,
        pmdec_mas_yr=(
            float(row["pmdec_mas_yr"]) if row.get("pmdec_mas_yr") not in (None, "") else None
        ),
        metadata=meta,
    )


class ColdCaseTableSource:
    """``astrav.sources`` plugin yielding ``CandidateRecord`` rows from tabular cold-case files."""

    name: str = "coldcase_table"

    def __init__(self, table_path: str | Path | None = None) -> None:
        self._table_path = Path(table_path) if table_path is not None else None

    def iter_candidates(self, manifest: SelectionManifest) -> Iterator[CandidateRecord]:
        """Yield validated ``CandidateRecord`` rows from CSV, JSON, or Parquet cold-case files."""
        raw_path = self._table_path or manifest.cuts.get("table_path")
        if raw_path is None:
            return
        path = Path(str(raw_path))
        suffix = path.suffix.lower()
        if suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            rows = data.get("candidates", []) if isinstance(data, dict) else data
            for row in rows:
                yield _row_to_candidate(dict(row), manifest.manifest_id)
        elif suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    yield _row_to_candidate(dict(row), manifest.manifest_id)
        elif suffix == ".parquet":
            import polars as pl

            df = pl.read_parquet(path)
            for row in df.iter_rows(named=True):
                yield _row_to_candidate(dict(row), manifest.manifest_id)
        else:
            msg = f"Unsupported cold-case table format: {path.suffix!r}"
            raise ValueError(msg)
