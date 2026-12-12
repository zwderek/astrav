-- ASTRA-V PostgreSQL initial schema (001_init.sql)
-- Includes distributed archive_leases and append-only trial_ledger triggers.

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    applied_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    config_sha256 TEXT NOT NULL,
    plane_b_container_digest TEXT NOT NULL,
    created_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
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
    lease_expires_at TIMESTAMPTZ,
    artifact_manifest_sha256 TEXT NOT NULL DEFAULT '',
    updated_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (run_id, candidate_id)
);

CREATE INDEX IF NOT EXISTS idx_candidate_jobs_claim
    ON candidate_jobs (run_id, status, lease_expires_at, candidate_id);

CREATE TABLE IF NOT EXISTS trial_ledger (
    seq BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    test_name TEXT NOT NULL,
    p_value DOUBLE PRECISION NOT NULL,
    n_effective_trials INTEGER NOT NULL,
    prev_hash TEXT NOT NULL,
    row_hash TEXT NOT NULL,
    created_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_trial_ledger_run_cand
    ON trial_ledger (run_id, candidate_id);

CREATE OR REPLACE FUNCTION astrav_trial_ledger_append_only()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'trial_ledger is append-only: % is forbidden', TG_OP;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_trial_ledger_no_update ON trial_ledger;
CREATE TRIGGER trg_trial_ledger_no_update
BEFORE UPDATE ON trial_ledger
FOR EACH ROW EXECUTE FUNCTION astrav_trial_ledger_append_only();

DROP TRIGGER IF EXISTS trg_trial_ledger_no_delete ON trial_ledger;
CREATE TRIGGER trg_trial_ledger_no_delete
BEFORE DELETE ON trial_ledger
FOR EACH ROW EXECUTE FUNCTION astrav_trial_ledger_append_only();

CREATE TABLE IF NOT EXISTS llm_cost_ledger (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    model_id TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd NUMERIC(18, 8) NOT NULL,
    cost_source TEXT NOT NULL,
    cache_hit_ratio DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_llm_cost_ledger_created
    ON llm_cost_ledger (created_utc);

CREATE TABLE IF NOT EXISTS stage_executions (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    input_sha256 TEXT NOT NULL,
    output_sha256 TEXT NOT NULL,
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    started_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_stage_executions_run_cand
    ON stage_executions (run_id, candidate_id, id);

CREATE TABLE IF NOT EXISTS archive_leases (
    host TEXT NOT NULL,
    slot_id INTEGER NOT NULL,
    holder_id TEXT,
    expires_at TIMESTAMPTZ,
    PRIMARY KEY (host, slot_id)
);

-- Pre-seed 3 global slots for ESA Gaia DR4 (safely below ESA's 5-active-job hard cap).
INSERT INTO archive_leases (host, slot_id, holder_id, expires_at)
VALUES
    ('gea.esac.esa.int', 1, NULL, NULL),
    ('gea.esac.esa.int', 2, NULL, NULL),
    ('gea.esac.esa.int', 3, NULL, NULL)
ON CONFLICT (host, slot_id) DO NOTHING;
