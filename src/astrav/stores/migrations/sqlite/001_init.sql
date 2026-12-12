-- ASTRA-V SQLite initial schema (001_init.sql)
-- Preserves append-only trial_ledger via BEFORE UPDATE / BEFORE DELETE triggers.

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    applied_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    config_sha256 TEXT NOT NULL,
    plane_b_container_digest TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidate_jobs (
    run_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    candidate_json TEXT NOT NULL,
    status TEXT NOT NULL,
    stage TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    worker_id TEXT,
    lease_expires_at TEXT,
    artifact_manifest_sha256 TEXT NOT NULL DEFAULT '',
    updated_utc TEXT NOT NULL,
    PRIMARY KEY (run_id, candidate_id)
);

CREATE INDEX IF NOT EXISTS idx_candidate_jobs_run_status
    ON candidate_jobs (run_id, status, candidate_id);

CREATE TABLE IF NOT EXISTS trial_ledger (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    test_name TEXT NOT NULL,
    p_value REAL NOT NULL,
    n_effective_trials INTEGER NOT NULL,
    prev_hash TEXT NOT NULL,
    row_hash TEXT NOT NULL,
    created_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_trial_ledger_run_cand
    ON trial_ledger (run_id, candidate_id);

CREATE TRIGGER IF NOT EXISTS trg_trial_ledger_no_update
BEFORE UPDATE ON trial_ledger
BEGIN
    SELECT RAISE(ABORT, 'trial_ledger is append-only: UPDATE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_trial_ledger_no_delete
BEFORE DELETE ON trial_ledger
BEGIN
    SELECT RAISE(ABORT, 'trial_ledger is append-only: DELETE is forbidden');
END;

CREATE TABLE IF NOT EXISTS llm_cost_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    model_id TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd TEXT NOT NULL,
    cost_source TEXT NOT NULL,
    cache_hit_ratio REAL NOT NULL DEFAULT 0.0,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    created_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_llm_cost_ledger_created
    ON llm_cost_ledger (created_utc);

CREATE TABLE IF NOT EXISTS stage_executions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    input_sha256 TEXT NOT NULL,
    output_sha256 TEXT NOT NULL,
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    started_utc TEXT NOT NULL,
    finished_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_stage_executions_run_cand
    ON stage_executions (run_id, candidate_id, id);
