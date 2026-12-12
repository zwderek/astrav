"""Out-of-core DuckDB pre-registered sweep SourcePlugin with strict RAM ceiling."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb

from astrav.core.schemas import CandidateRecord, SelectionManifest


class PreRegisteredSweepSource:
    """Out-of-core Parquet sweep source using DuckDB ``memory_limit`` and ``union_by_name=true``."""

    name: str = "preregistered_sweep"

    def __init__(
        self,
        parquet_glob: str | Path | None = None,
        *,
        memory_limit: str = "2GB",
    ) -> None:
        self._parquet_glob = str(parquet_glob) if parquet_glob is not None else None
        self.memory_limit = memory_limit

    def iter_candidates(self, manifest: SelectionManifest) -> Iterator[CandidateRecord]:
        """Yield ``CandidateRecord`` rows from Parquet shards using DuckDB ``union_by_name``."""
        glob_pattern = self._parquet_glob or manifest.cuts.get("parquet_glob")
        if not glob_pattern:
            return
        limit_rows = int(manifest.cuts.get("limit", 10_000))
        # Never pass read_only=True on :memory: DuckDB connections.
        con = duckdb.connect(":memory:")
        try:
            con.execute(f"SET memory_limit = '{self.memory_limit}'")
            con.execute("SET threads = 4")
            query = f"SELECT * FROM read_parquet(?, union_by_name=true) LIMIT {max(1, limit_rows)}"
            cursor = con.execute(query, [str(glob_pattern)])
            columns = [desc[0] for desc in (cursor.description or [])]
            for row in cursor.fetchall():
                rec: dict[str, Any] = dict(zip(columns, row, strict=True))
                gaia_raw = rec.get("gaia_source_id")
                reserved = {
                    "candidate_id",
                    "ra_deg",
                    "dec_deg",
                    "source_catalog",
                    "gaia_source_id",
                }
                yield CandidateRecord(
                    candidate_id=str(rec["candidate_id"]),
                    ra_deg=float(rec["ra_deg"]),
                    dec_deg=float(rec["dec_deg"]),
                    source_catalog=str(rec.get("source_catalog") or manifest.manifest_id),
                    gaia_source_id=int(gaia_raw) if gaia_raw is not None else None,
                    metadata={k: v for k, v in rec.items() if k not in reserved and v is not None},
                )
        finally:
            con.close()
