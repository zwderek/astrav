"""Unit tests for stores, SQLite triggers, hash chains, POLARS_MAX_THREADS, sources, and UI URI."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

from astrav.core.schemas import (
    CandidateRecord,
    JobStatus,
    PipelineStage,
    SelectionManifest,
    TurnUsage,
)
from astrav.sources.coldcase import ColdCaseTableSource
from astrav.sources.sweep import PreRegisteredSweepSource
from astrav.stores.artifacts import LocalArtifactStore
from astrav.stores.ledgers import (
    CostLedger,
    DailyBudgetExceededError,
    StageExecutionLog,
    TrialLedger,
)
from astrav.stores.migrator import (
    MigrationError,
    apply_sqlite_migrations,
    verify_sqlite_trial_ledger_triggers,
)
from astrav.stores.state_postgres import ACQUIRE_LEASE_SQL, CLAIM_NEXT_CANDIDATE_SQL
from astrav.stores.state_slurm import SlurmShardStateStore
from astrav.stores.state_sqlite import SqliteStateStore
from astrav.stores.telemetry import JsonlSpanWriter
from astrav.ui.data import build_readonly_sqlite_uri, open_immutable_sqlite


@pytest.mark.unit
def test_polars_max_threads_set_before_import() -> None:
    """Importing ``astrav`` must set ``POLARS_MAX_THREADS=4`` before ``polars`` loads."""
    env = dict(os.environ)
    env.pop("POLARS_MAX_THREADS", None)
    code = (
        "import os, sys; import astrav; "
        "assert 'polars' not in sys.modules; "
        "assert os.environ.get('POLARS_MAX_THREADS') == '4'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.unit
def test_sqlite_trial_ledger_triggers_and_boot_assertion(tmp_path: Path) -> None:
    """SQLite must block UPDATE/DELETE on ``trial_ledger`` and assert triggers on boot."""
    db_path = tmp_path / "astrav.db"
    store = SqliteStateStore(db_path, run_id="run_trig")
    store.initialize()
    try:
        ledger = TrialLedger(store.connection)
        e1 = ledger.append(
            run_id="run_trig",
            candidate_id="star_001",
            test_name="sed_grid_bic",
            p_value=0.01,
            n_effective_trials=10,
        )
        e2 = ledger.append(
            run_id="run_trig",
            candidate_id="star_002",
            test_name="sed_grid_bic",
            p_value=0.02,
            n_effective_trials=10,
        )
        assert e2.prev_hash == e1.row_hash
        valid, count = ledger.verify_chain()
        assert valid is True
        assert count == 2

        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            store.connection.execute("UPDATE trial_ledger SET p_value = 0.5 WHERE seq = 1")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            store.connection.execute("DELETE FROM trial_ledger WHERE seq = 1")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            store.connection.execute(
                """
                INSERT OR REPLACE INTO trial_ledger (
                    seq, run_id, candidate_id, test_name, p_value,
                    n_effective_trials, prev_hash, row_hash, created_utc
                ) VALUES (1, 'run_trig', 'evil', 'tamper', 0.9, 1, '0', '0', '2026-01-01T00:00:00Z')
                """
            )

        # Int p_values (0 and 1) must coerce to float before hashing so verify_chain stays valid.
        ledger.append(
            run_id="run_trig",
            candidate_id="star_int0",
            test_name="exact_zero",
            p_value=0,
            n_effective_trials=1,
        )
        ledger.append(
            run_id="run_trig",
            candidate_id="star_int1",
            test_name="exact_one",
            p_value=1,
            n_effective_trials=1,
        )
        assert ledger.verify_chain() == (True, 4)

        with pytest.raises(TypeError):
            ledger.append(
                run_id="run_trig",
                candidate_id="star_bool",
                test_name="bad",
                p_value=True,
                n_effective_trials=1,
            )
        with pytest.raises(ValueError, match="finite"):
            ledger.append(
                run_id="run_trig",
                candidate_id="star_nan",
                test_name="bad",
                p_value=float("nan"),
                n_effective_trials=1,
            )

        # Dropping a trigger must cause boot-time verification to fail loudly.
        store.connection.execute("DROP TRIGGER trg_trial_ledger_no_delete")
        store.connection.commit()
        with pytest.raises(MigrationError, match="trg_trial_ledger_no_delete"):
            verify_sqlite_trial_ledger_triggers(store.connection)
        with pytest.raises(MigrationError, match="trg_trial_ledger_no_delete"):
            apply_sqlite_migrations(store.connection)
    finally:
        store.close()


@pytest.mark.unit
def test_cost_ledger_fallback_and_daily_budget_breaker(tmp_path: Path) -> None:
    """``CostLedger`` computes fallback prices and trips ``DailyBudgetExceededError``."""
    db_path = tmp_path / "cost.db"
    store = SqliteStateStore(db_path, run_id="run_cost")
    store.initialize()
    try:
        ledger = CostLedger(store.connection, daily_budget_usd=Decimal("0.05"))
        recorded = ledger.record(
            run_id="run_cost",
            candidate_id="star_a",
            stage="tier3_referee",
            attempt=0,
            usage=TurnUsage(
                model_id="anthropic:claude-sonnet-4-6",
                input_tokens=10_000,
                cached_input_tokens=5_000,
                output_tokens=2_000,
            ),
        )
        assert recorded.cost_usd > Decimal("0")
        assert recorded.cost_source in ("genai-prices", "fallback_table")
        assert ledger.daily_spend_usd() == recorded.cost_usd

        # Push spend over $0.05 cap -> circuit breaker must trip.
        with pytest.raises(DailyBudgetExceededError):
            ledger.record_and_check(
                run_id="run_cost",
                candidate_id="star_b",
                stage="tier3_referee",
                attempt=0,
                usage=TurnUsage(
                    model_id="anthropic:claude-sonnet-4-6",
                    input_tokens=1_000,
                    output_tokens=1_000,
                    cost_usd=Decimal("0.06"),
                    cost_source="manual",
                ),
            )
    finally:
        store.close()


@pytest.mark.unit
def test_local_artifact_store_manifest_and_nan_rejection(tmp_path: Path) -> None:
    """``LocalArtifactStore`` rejects NaN JSON and computes canonical ``manifest.json``."""
    art = LocalArtifactStore(tmp_path / "runs")
    uri = art.write_json("run1", "cand1/raw/meta.json", {"flux": 1.25})
    assert art.exists(uri)
    assert art.read_json(uri) == {"flux": 1.25}

    with pytest.raises(ValueError, match="nan"):
        art.write_json("run1", "cand1/raw/bad.json", {"flux": float("nan")})

    manifest_uri, sha1 = art.write_manifest("run1", "cand1")
    _, sha2 = art.write_manifest("run1", "cand1")
    assert art.exists(manifest_uri)
    assert sha1 == sha2
    assert len(sha1) == 64


@pytest.mark.unit
def test_sqlite_state_store_wal_claim_and_readonly_ui_uri(tmp_path: Path) -> None:
    """Verify WAL mode, candidate claiming, StageExecutionLog, and UI ``immutable=1`` URI."""
    db_path = tmp_path / "runs" / "astrav.db"
    store = SqliteStateStore(db_path, run_id="run_wal")
    store.initialize()
    try:
        mode = store.connection.execute("PRAGMA journal_mode").fetchone()
        assert mode is not None and str(mode[0]).lower() == "wal"

        cand = CandidateRecord(candidate_id="cand_01", ra_deg=180.0, dec_deg=12.5)
        store.enqueue_candidate("run_wal", cand, status=JobStatus.READY_PLANE_B)
        claimed = store.claim_next_candidate("run_wal", worker_id="w1")
        assert claimed is not None and claimed.candidate_id == "cand_01"
        assert store.claim_next_candidate("run_wal", worker_id="w2") is None

        store.update_status("run_wal", "cand_01", JobStatus.COMPLETED, PipelineStage.REFEREE)
        StageExecutionLog(store.connection).record(
            run_id="run_wal",
            candidate_id="cand_01",
            stage="tier25_verify",
            attempt=0,
            status="COMPLETED",
            input_sha256="a" * 64,
            output_sha256="b" * 64,
        )
        rows = StageExecutionLog(store.connection).list_for_candidate("run_wal", "cand_01")
        assert len(rows) == 1
        assert rows[0].stage == "tier25_verify"
    finally:
        store.close()

    uri = build_readonly_sqlite_uri(db_path)
    assert uri.endswith("?mode=ro&immutable=1")
    ro_conn = open_immutable_sqlite(db_path)
    try:
        job_count = ro_conn.execute("SELECT COUNT(*) FROM candidate_jobs").fetchone()
        assert job_count is not None and int(job_count[0]) == 1
    finally:
        ro_conn.close()


@pytest.mark.unit
def test_telemetry_jsonl_and_postgres_sql_and_slurm_shards(tmp_path: Path) -> None:
    """Verify OTel JSONL spans, Postgres ``SKIP LOCKED`` SQL, and SLURM shard partitioning."""
    traces = tmp_path / "traces.jsonl"
    writer = JsonlSpanWriter(traces, run_id="run_t")
    with writer.span("tier15_physics", {"candidate_id": "s1"}):
        pass
    lines = traces.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    span = json.loads(lines[0])
    assert span["name"] == "tier15_physics"
    assert span["status"] == "OK"

    assert "FOR UPDATE SKIP LOCKED" in CLAIM_NEXT_CANDIDATE_SQL
    assert "FOR UPDATE SKIP LOCKED" in ACQUIRE_LEASE_SQL

    shard_file = tmp_path / "shard.json"
    shard_file.write_text(
        json.dumps(
            {
                "candidates": [
                    {"candidate_id": f"c{i}", "ra_deg": float(i), "dec_deg": 0.0} for i in range(4)
                ]
            }
        ),
        encoding="utf-8",
    )
    s0 = SlurmShardStateStore(shard_file, run_id="r", task_id=0, task_count=2)
    s1 = SlurmShardStateStore(shard_file, run_id="r", task_id=1, task_count=2)
    s0.initialize()
    s1.initialize()
    ids0 = [c.candidate_id for c in iter(lambda: s0.claim_next_candidate("r", "w0"), None)]
    ids1 = [c.candidate_id for c in iter(lambda: s1.claim_next_candidate("r", "w1"), None)]
    assert sorted(ids0 + ids1) == ["c0", "c1", "c2", "c3"]


@pytest.mark.unit
def test_sources_coldcase_and_preregistered_duckdb_sweep(tmp_path: Path) -> None:
    """Verify ColdCaseTableSource and DuckDB ``union_by_name=true`` sweep source."""
    csv_path = tmp_path / "cold.csv"
    csv_path.write_text("candidate_id,ra_deg,dec_deg\ncold_1,10.5,-5.2\n", encoding="utf-8")
    manifest = SelectionManifest(manifest_id="m_cold", cuts={"table_path": str(csv_path)})
    cands = list(ColdCaseTableSource().iter_candidates(manifest))
    assert len(cands) == 1
    assert cands[0].candidate_id == "cold_1"

    p1 = tmp_path / "part1.parquet"
    p2 = tmp_path / "part2.parquet"
    pl.DataFrame({"candidate_id": ["s1"], "ra_deg": [12.0], "dec_deg": [1.0]}).write_parquet(p1)
    pl.DataFrame(
        {"candidate_id": ["s2"], "ra_deg": [13.0], "dec_deg": [2.0], "extra_col": [42]}
    ).write_parquet(p2)

    sweep_manifest = SelectionManifest(
        manifest_id="m_sweep",
        cuts={"parquet_glob": str(tmp_path / "part*.parquet")},
    )
    swept = list(PreRegisteredSweepSource(memory_limit="2GB").iter_candidates(sweep_manifest))
    assert sorted(c.candidate_id for c in swept) == ["s1", "s2"]


@pytest.mark.unit
def test_runtime_composition_and_plane_b_staging_e2e(tmp_path: Path) -> None:
    """Verify ``build_runtime`` backend routing and ``stage_plane_b_batch`` -> Plane B execution."""
    from astrav.core.schemas import SandboxBatchRequest, SandboxBatchResult
    from astrav.core.settings import AstraSettings, ComputeSettings, StorageSettings
    from astrav.guardrails.cli import run_batch as run_plane_b_batch
    from astrav.pipeline.runtime import build_runtime
    from astrav.pipeline.staging import execute_plane_b_batch, stage_plane_b_batch
    from astrav.sandbox.runners import ApptainerHpcSandboxRunner, LocalVenvSandboxRunner
    from astrav.stores.ledgers import InMemoryCostLedger
    from astrav.stores.state_slurm import SlurmShardStateStore

    class _FastRunner:
        def run_batch(self, request: SandboxBatchRequest) -> SandboxBatchResult:
            out_dir = Path(request.output_dir).resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            manifest = out_dir / "_request" / "batch.json"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(request.to_strict_json() + "\n", encoding="utf-8")
            run_plane_b_batch(manifest, out_dir, contact_sheets=False)
            return SandboxBatchResult.model_validate_json(
                (out_dir / "result.json").read_text(encoding="utf-8")
            )

        def container_digest(self) -> str:
            return "in-process:fast"

    hpc_settings = AstraSettings(profile="hpc_slurm")
    hpc_rt = build_runtime(hpc_settings, run_id="hpc_test", initialize_store=False)
    assert isinstance(hpc_rt.state_store, SlurmShardStateStore)
    assert isinstance(hpc_rt.sandbox_runner, ApptainerHpcSandboxRunner)
    assert isinstance(hpc_rt.cost_ledger, InMemoryCostLedger)
    apptainer_cmd = hpc_rt.sandbox_runner.build_command(tmp_path / "in", tmp_path / "out")
    assert "/usr/local/bin/sandbox-entrypoint.sh" in apptainer_cmd
    env_idx = apptainer_cmd.index("--env") + 1
    for expected_env in (
        "MKL_NUM_THREADS=1",
        "MPLCONFIGDIR=/tmp/mpl",
        "ASTROPY_CONFIG_DIR=/opt/astrav/config/astropy",
        "ASTROPY_CACHE_DIR=/tmp/astropy_cache",
        "HOME=/tmp",
    ):
        assert expected_env in apptainer_cmd[env_idx]
    hpc_rt.close()

    local_settings = AstraSettings(
        storage=StorageSettings(
            artifact_uri=f"file://{(tmp_path / 'runs').resolve().as_posix()}",
            state_backend="sqlite",
            sqlite_path=str((tmp_path / "runs" / "astrav.db").resolve()),
        ),
        compute=ComputeSettings(sandbox_backend="local_venv"),
    )
    rt = build_runtime(local_settings, run_id="stage_e2e")
    try:
        assert isinstance(rt.sandbox_runner, LocalVenvSandboxRunner)
        assert "astrav.guardrails.cli" in rt.sandbox_runner.build_command(
            tmp_path / "batch.json", tmp_path / "out"
        )
        cand = CandidateRecord(candidate_id="staged_star", ra_deg=180.0, dec_deg=10.0)
        rt.artifact_store.write_json(
            "stage_e2e",
            "staged_star/raw/gaia_dr4.json",
            {
                "records": [
                    {
                        "phot_g_mean_mag": 10.0,
                        "phot_bp_mean_mag": 10.3,
                        "phot_rp_mean_mag": 9.6,
                    }
                ]
            },
        )
        rt.artifact_store.write_json(
            "stage_e2e",
            "staged_star/raw/neowise.json",
            {"records": [{"w1mpro": 8.5, "w2mpro": 8.4, "w3mpro": 6.5, "w4mpro": 4.5}]},
        )
        req = stage_plane_b_batch(
            run_id="stage_e2e",
            candidates=[cand],
            artifact_store=rt.artifact_store,
            input_dir=tmp_path / "runs" / "stage_e2e" / "sandbox_in",
            output_dir=tmp_path / "runs" / "stage_e2e" / "sandbox_out",
            falsifiers=["sed_grid_bic", "hotdog_blend_prior"],
        )
        packets, metrics_sha = execute_plane_b_batch(req, _FastRunner())
        assert "staged_star" in packets
        assert len(metrics_sha) == 64
    finally:
        rt.close()
