"""Layer 4 persistence: artifacts, SQL migrations, state stores, ledgers, and OTel JSONL."""

from astrav.stores.artifacts import FsspecS3ArtifactStore, LocalArtifactStore
from astrav.stores.ledgers import (
    GENESIS_HASH,
    CostLedger,
    CostLedgerProtocol,
    DailyBudgetExceededError,
    InMemoryCostLedger,
    PostgresCostLedger,
    StageExecutionLog,
    StageExecutionRecord,
    TrialEntry,
    TrialLedger,
    estimate_turn_cost,
)
from astrav.stores.migrator import (
    REQUIRED_TRIAL_LEDGER_TRIGGERS,
    MigrationError,
    apply_postgres_migrations,
    apply_sqlite_migrations,
    verify_postgres_trial_ledger_triggers,
    verify_sqlite_trial_ledger_triggers,
)
from astrav.stores.state_postgres import (
    ACQUIRE_LEASE_SQL,
    CLAIM_NEXT_CANDIDATE_SQL,
    PostgresRateLimitLease,
    PostgresStateStore,
)
from astrav.stores.state_slurm import SlurmShardStateStore
from astrav.stores.state_sqlite import InProcessRateLimitLease, SqliteStateStore
from astrav.stores.telemetry import JsonlSpanWriter, build_otel_jsonl_exporter

__all__ = [
    "ACQUIRE_LEASE_SQL",
    "CLAIM_NEXT_CANDIDATE_SQL",
    "GENESIS_HASH",
    "REQUIRED_TRIAL_LEDGER_TRIGGERS",
    "CostLedger",
    "CostLedgerProtocol",
    "DailyBudgetExceededError",
    "FsspecS3ArtifactStore",
    "InMemoryCostLedger",
    "InProcessRateLimitLease",
    "JsonlSpanWriter",
    "LocalArtifactStore",
    "MigrationError",
    "PostgresCostLedger",
    "PostgresRateLimitLease",
    "PostgresStateStore",
    "SlurmShardStateStore",
    "SqliteStateStore",
    "StageExecutionLog",
    "StageExecutionRecord",
    "TrialEntry",
    "TrialLedger",
    "apply_postgres_migrations",
    "apply_sqlite_migrations",
    "build_otel_jsonl_exporter",
    "estimate_turn_cost",
    "verify_postgres_trial_ledger_triggers",
    "verify_sqlite_trial_ledger_triggers",
]
