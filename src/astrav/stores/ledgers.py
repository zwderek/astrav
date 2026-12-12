"""Append-only TrialLedger, synchronous CostLedger, and StageExecutionLog."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable

from astrav.core.schemas import TurnUsage

GENESIS_HASH = "0" * 64

# Hardcoded USD per 1M tokens fallback table used when genai-prices lacks a model or offline.
FALLBACK_PRICE_TABLE_PER_1M: dict[str, tuple[Decimal, Decimal, Decimal]] = {
    # model_substring: (input_usd_per_1m, cached_input_usd_per_1m, output_usd_per_1m)
    "gemini-2.5-flash": (Decimal("0.15"), Decimal("0.0375"), Decimal("0.60")),
    "gemini-3-flash": (Decimal("0.20"), Decimal("0.05"), Decimal("0.80")),
    "gemini-4-flash": (Decimal("0.20"), Decimal("0.05"), Decimal("0.80")),
    "claude-sonnet-4-6": (Decimal("3.00"), Decimal("0.30"), Decimal("15.00")),
    "claude-sonnet-4": (Decimal("3.00"), Decimal("0.30"), Decimal("15.00")),
    "function": (Decimal("0.00"), Decimal("0.00"), Decimal("0.00")),
    "deterministic": (Decimal("0.00"), Decimal("0.00"), Decimal("0.00")),
}
DEFAULT_FALLBACK_RATES: tuple[Decimal, Decimal, Decimal] = (
    Decimal("1.00"),
    Decimal("0.10"),
    Decimal("5.00"),
)
_ONE_MILLION = Decimal("1000000")


class DailyBudgetExceededError(RuntimeError):
    """Raised when synchronous daily USD spend reaches or exceeds the configured cap."""


@runtime_checkable
class CostLedgerProtocol(Protocol):
    """Backend-neutral cost ledger contract for SQLite, Postgres, and air-gapped SLURM."""

    def daily_spend_usd(self, day_utc: str | None = None) -> Decimal: ...

    def assert_within_daily_budget(self) -> Decimal: ...

    def record_and_check(
        self,
        *,
        run_id: str,
        candidate_id: str,
        stage: str,
        attempt: int,
        usage: TurnUsage,
    ) -> TurnUsage: ...


class InMemoryCostLedger:
    """Zero-DB cost ledger for air-gapped SLURM shards and deterministic offline runs."""

    def __init__(self, *, daily_budget_usd: Decimal = Decimal("10.00")) -> None:
        self.daily_budget_usd = daily_budget_usd
        self._daily_spend: dict[str, Decimal] = {}

    def daily_spend_usd(self, day_utc: str | None = None) -> Decimal:
        prefix = day_utc or datetime.now(UTC).strftime("%Y-%m-%d")
        return self._daily_spend.get(prefix, Decimal("0"))

    def assert_within_daily_budget(self) -> Decimal:
        spent = self.daily_spend_usd()
        if spent >= self.daily_budget_usd:
            msg = (
                f"Daily LLM budget circuit breaker tripped: "
                f"spent=${spent:.6f} >= limit=${self.daily_budget_usd:.2f}"
            )
            raise DailyBudgetExceededError(msg)
        return spent

    def record_and_check(
        self,
        *,
        run_id: str,
        candidate_id: str,
        stage: str,
        attempt: int,
        usage: TurnUsage,
    ) -> TurnUsage:
        _ = (run_id, candidate_id, stage, attempt)
        cost_usd = usage.cost_usd
        cost_source = usage.cost_source
        if cost_source in ("", "none") and (usage.input_tokens > 0 or usage.output_tokens > 0):
            cost_usd, cost_source = estimate_turn_cost(
                model_id=usage.model_id,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cached_input_tokens=usage.cached_input_tokens,
            )
        enriched = usage.model_copy(update={"cost_usd": cost_usd, "cost_source": cost_source})
        day = datetime.now(UTC).strftime("%Y-%m-%d")
        self._daily_spend[day] = self._daily_spend.get(day, Decimal("0")) + enriched.cost_usd
        self.assert_within_daily_budget()
        return enriched


class PostgresCostLedger:
    """PostgreSQL implementation of ``CostLedgerProtocol`` backed by ``llm_cost_ledger``."""

    def __init__(
        self,
        database_url: str,
        *,
        daily_budget_usd: Decimal = Decimal("10.00"),
    ) -> None:
        self.database_url = database_url
        self.daily_budget_usd = daily_budget_usd

    def _connect(self) -> Any:
        try:
            import psycopg  # ty: ignore[import-not-found]
        except ImportError as exc:
            msg = "PostgreSQL ledger requires optional extra: uv pip install 'astrav[cloud]'"
            raise RuntimeError(msg) from exc
        return psycopg.connect(self.database_url)

    def daily_spend_usd(self, day_utc: str | None = None) -> Decimal:
        prefix = day_utc or datetime.now(UTC).strftime("%Y-%m-%d")
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT COALESCE(SUM(cost_usd), 0)
                FROM llm_cost_ledger
                WHERE TO_CHAR(created_utc AT TIME ZONE 'UTC', 'YYYY-MM-DD') = %s
                """,
                (prefix,),
            )
            row = cur.fetchone()
        return Decimal(str(row[0])) if row is not None else Decimal("0")

    def assert_within_daily_budget(self) -> Decimal:
        spent = self.daily_spend_usd()
        if spent >= self.daily_budget_usd:
            msg = (
                f"Daily LLM budget circuit breaker tripped: "
                f"spent=${spent:.6f} >= limit=${self.daily_budget_usd:.2f}"
            )
            raise DailyBudgetExceededError(msg)
        return spent

    def record_and_check(
        self,
        *,
        run_id: str,
        candidate_id: str,
        stage: str,
        attempt: int,
        usage: TurnUsage,
    ) -> TurnUsage:
        cost_usd = usage.cost_usd
        cost_source = usage.cost_source
        if cost_source in ("", "none") and (usage.input_tokens > 0 or usage.output_tokens > 0):
            cost_usd, cost_source = estimate_turn_cost(
                model_id=usage.model_id,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cached_input_tokens=usage.cached_input_tokens,
            )
        ratio = (
            usage.cached_input_tokens / usage.input_tokens
            if usage.input_tokens > 0 and usage.cache_hit_ratio == 0.0
            else usage.cache_hit_ratio
        )
        enriched = usage.model_copy(
            update={
                "cost_usd": cost_usd,
                "cost_source": cost_source,
                "cache_hit_ratio": min(1.0, max(0.0, ratio)),
            }
        )
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO llm_cost_ledger (
                    run_id, candidate_id, stage, attempt, model_id,
                    input_tokens, cached_input_tokens, output_tokens, reasoning_tokens,
                    cost_usd, cost_source, cache_hit_ratio, latency_ms
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    run_id,
                    candidate_id,
                    stage,
                    attempt,
                    enriched.model_id,
                    enriched.input_tokens,
                    enriched.cached_input_tokens,
                    enriched.output_tokens,
                    enriched.reasoning_tokens,
                    enriched.cost_usd,
                    enriched.cost_source,
                    enriched.cache_hit_ratio,
                    enriched.latency_ms,
                ),
            )
            conn.commit()
        self.assert_within_daily_budget()
        return enriched


def _trial_row_hash(
    *,
    run_id: str,
    candidate_id: str,
    test_name: str,
    p_value: float,
    n_effective_trials: int,
    prev_hash: str,
    created_utc: str,
) -> str:
    payload = {
        "run_id": run_id,
        "candidate_id": candidate_id,
        "test_name": test_name,
        "p_value": p_value,
        "n_effective_trials": n_effective_trials,
        "prev_hash": prev_hash,
        "created_utc": created_utc,
    }
    canonical = json.dumps(payload, allow_nan=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class TrialEntry:
    """Single immutable row from ``trial_ledger``."""

    seq: int
    run_id: str
    candidate_id: str
    test_name: str
    p_value: float
    n_effective_trials: int
    prev_hash: str
    row_hash: str
    created_utc: str


class TrialLedger:
    """Append-only SHA-256 hash-chained statistical trial ledger."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def append(
        self,
        *,
        run_id: str,
        candidate_id: str,
        test_name: str,
        p_value: float,
        n_effective_trials: int,
        created_utc: str | None = None,
    ) -> TrialEntry:
        """Append a trial entry chained to the previous row's SHA-256 hash."""
        if isinstance(p_value, bool) or not isinstance(p_value, int | float):
            msg = f"p_value must be a finite real number, got {p_value!r}"
            raise TypeError(msg)
        p_val = float(p_value)
        if not math.isfinite(p_val) or not (0.0 <= p_val <= 1.0):
            msg = f"p_value must be finite and lie in [0, 1], got {p_value!r}"
            raise ValueError(msg)
        if isinstance(n_effective_trials, bool) or n_effective_trials < 1:
            msg = f"n_effective_trials must be >= 1, got {n_effective_trials!r}"
            raise ValueError(msg)
        ts = created_utc or datetime.now(UTC).isoformat()
        started_tx = not self._conn.in_transaction
        if started_tx:
            self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._conn.execute(
                "SELECT row_hash FROM trial_ledger ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(row[0]) if row is not None else GENESIS_HASH
            row_hash = _trial_row_hash(
                run_id=run_id,
                candidate_id=candidate_id,
                test_name=test_name,
                p_value=p_val,
                n_effective_trials=n_effective_trials,
                prev_hash=prev_hash,
                created_utc=ts,
            )
            cur = self._conn.execute(
                """
                INSERT INTO trial_ledger (
                    run_id, candidate_id, test_name, p_value,
                    n_effective_trials, prev_hash, row_hash, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    candidate_id,
                    test_name,
                    p_val,
                    n_effective_trials,
                    prev_hash,
                    row_hash,
                    ts,
                ),
            )
            if started_tx:
                self._conn.commit()
        except Exception:
            if started_tx:
                self._conn.rollback()
            raise
        seq = int(cur.lastrowid or 0)
        return TrialEntry(
            seq=seq,
            run_id=run_id,
            candidate_id=candidate_id,
            test_name=test_name,
            p_value=p_val,
            n_effective_trials=n_effective_trials,
            prev_hash=prev_hash,
            row_hash=row_hash,
            created_utc=ts,
        )

    def verify_chain(self) -> tuple[bool, int]:
        """Recompute and verify every SHA-256 link in ``trial_ledger``."""
        rows = self._conn.execute(
            """
            SELECT seq, run_id, candidate_id, test_name, p_value,
                   n_effective_trials, prev_hash, row_hash, created_utc
            FROM trial_ledger
            ORDER BY seq ASC
            """
        ).fetchall()
        expected_prev = GENESIS_HASH
        for row in rows:
            (
                _seq,
                run_id,
                candidate_id,
                test_name,
                p_value,
                n_trials,
                prev_hash,
                row_hash,
                created_utc,
            ) = row
            if str(prev_hash) != expected_prev:
                return False, len(rows)
            recomputed = _trial_row_hash(
                run_id=str(run_id),
                candidate_id=str(candidate_id),
                test_name=str(test_name),
                p_value=float(p_value),
                n_effective_trials=int(n_trials),
                prev_hash=str(prev_hash),
                created_utc=str(created_utc),
            )
            if recomputed != str(row_hash):
                return False, len(rows)
            expected_prev = str(row_hash)
        return True, len(rows)

    @staticmethod
    def bonferroni_threshold(alpha: float, n_effective_trials: int) -> float:
        """Return Bonferroni-corrected significance threshold ``alpha / n_effective_trials``."""
        if not (0.0 < alpha <= 1.0) or n_effective_trials < 1:
            msg = "alpha must be in (0, 1] and n_effective_trials >= 1"
            raise ValueError(msg)
        return alpha / float(n_effective_trials)


def estimate_turn_cost(
    *,
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
) -> tuple[Decimal, str]:
    """Compute USD turn cost via ``genai-prices`` with deterministic fallback table."""
    normalized = model_id.split(":", 1)[-1]
    try:
        from genai_prices import Usage, calc_price

        price_res = calc_price(
            Usage(
                input_tokens=input_tokens,
                cache_read_tokens=cached_input_tokens,
                output_tokens=output_tokens,
            ),
            model_ref=normalized,
        )
        total = Decimal(str(price_res.total_price))
        if total >= Decimal("0"):
            return total, "genai-prices"
    except (ImportError, LookupError, ValueError, TypeError, AttributeError):
        pass

    lower = model_id.lower()
    rates = DEFAULT_FALLBACK_RATES
    for key, candidate_rates in FALLBACK_PRICE_TABLE_PER_1M.items():
        if key in lower:
            rates = candidate_rates
            break
    in_rate, cached_rate, out_rate = rates
    billable_uncached = max(0, input_tokens - cached_input_tokens)
    cost = (
        (Decimal(billable_uncached) * in_rate)
        + (Decimal(cached_input_tokens) * cached_rate)
        + (Decimal(output_tokens) * out_rate)
    ) / _ONE_MILLION
    return cost.quantize(Decimal("0.00000001")), "fallback_table"


class CostLedger:
    """Synchronous post-turn LLM cost ledger and daily USD circuit breaker."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        daily_budget_usd: Decimal = Decimal("10.00"),
    ) -> None:
        self._conn = conn
        self.daily_budget_usd = daily_budget_usd

    def daily_spend_usd(self, day_utc: str | None = None) -> Decimal:
        """Sum recorded USD spend for the UTC calendar day (``YYYY-MM-DD``)."""
        prefix = day_utc or datetime.now(UTC).strftime("%Y-%m-%d")
        rows = self._conn.execute(
            "SELECT cost_usd FROM llm_cost_ledger WHERE created_utc LIKE ?",
            (f"{prefix}%",),
        ).fetchall()
        total = Decimal("0")
        for (raw_cost,) in rows:
            total += Decimal(str(raw_cost))
        return total

    def assert_within_daily_budget(self) -> Decimal:
        """Raise ``DailyBudgetExceededError`` if daily USD spend meets/exceeds cap."""
        spent = self.daily_spend_usd()
        if spent >= self.daily_budget_usd:
            msg = (
                f"Daily LLM budget circuit breaker tripped: "
                f"spent=${spent:.6f} >= limit=${self.daily_budget_usd:.2f}"
            )
            raise DailyBudgetExceededError(msg)
        return spent

    def record(
        self,
        *,
        run_id: str,
        candidate_id: str,
        stage: str,
        attempt: int,
        usage: TurnUsage,
    ) -> TurnUsage:
        """Persist a single turn's token/cost accounting and return enriched ``TurnUsage``."""
        cost_usd = usage.cost_usd
        cost_source = usage.cost_source
        if cost_source in ("", "none") and (usage.input_tokens > 0 or usage.output_tokens > 0):
            cost_usd, cost_source = estimate_turn_cost(
                model_id=usage.model_id,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cached_input_tokens=usage.cached_input_tokens,
            )
        ratio = (
            usage.cached_input_tokens / usage.input_tokens
            if usage.input_tokens > 0 and usage.cache_hit_ratio == 0.0
            else usage.cache_hit_ratio
        )
        enriched = usage.model_copy(
            update={
                "cost_usd": cost_usd,
                "cost_source": cost_source,
                "cache_hit_ratio": min(1.0, max(0.0, ratio)),
            }
        )
        self._conn.execute(
            """
            INSERT INTO llm_cost_ledger (
                run_id, candidate_id, stage, attempt, model_id,
                input_tokens, cached_input_tokens, output_tokens, reasoning_tokens,
                cost_usd, cost_source, cache_hit_ratio, latency_ms, created_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                candidate_id,
                stage,
                attempt,
                enriched.model_id,
                enriched.input_tokens,
                enriched.cached_input_tokens,
                enriched.output_tokens,
                enriched.reasoning_tokens,
                str(enriched.cost_usd),
                enriched.cost_source,
                enriched.cache_hit_ratio,
                enriched.latency_ms,
                datetime.now(UTC).isoformat(),
            ),
        )
        self._conn.commit()
        return enriched

    def record_and_check(
        self,
        *,
        run_id: str,
        candidate_id: str,
        stage: str,
        attempt: int,
        usage: TurnUsage,
    ) -> TurnUsage:
        """Record turn usage synchronously and enforce the daily USD budget cap."""
        recorded = self.record(
            run_id=run_id,
            candidate_id=candidate_id,
            stage=stage,
            attempt=attempt,
            usage=usage,
        )
        self.assert_within_daily_budget()
        return recorded


@dataclass(frozen=True, slots=True)
class StageExecutionRecord:
    """Single trajectory audit record from ``stage_executions``."""

    id: int
    run_id: str
    candidate_id: str
    stage: str
    attempt: int
    status: str
    input_sha256: str
    output_sha256: str
    tool_calls: list[str]
    started_utc: str
    finished_utc: str


class StageExecutionLog:
    """Authoritative stage trajectory log for offline audit and eval checks."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def record(
        self,
        *,
        run_id: str,
        candidate_id: str,
        stage: str,
        attempt: int,
        status: str,
        input_sha256: str,
        output_sha256: str,
        tool_calls: list[str] | None = None,
        started_utc: str | None = None,
        finished_utc: str | None = None,
    ) -> int:
        """Append a stage execution entry and return its row id."""
        now = datetime.now(UTC).isoformat()
        cur = self._conn.execute(
            """
            INSERT INTO stage_executions (
                run_id, candidate_id, stage, attempt, status,
                input_sha256, output_sha256, tool_calls_json,
                started_utc, finished_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                candidate_id,
                stage,
                attempt,
                status,
                input_sha256,
                output_sha256,
                json.dumps(list(tool_calls or []), allow_nan=False),
                started_utc or now,
                finished_utc or now,
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid or 0)

    def list_for_candidate(self, run_id: str, candidate_id: str) -> list[StageExecutionRecord]:
        """Return ordered trajectory records for a candidate."""
        rows = self._conn.execute(
            """
            SELECT id, run_id, candidate_id, stage, attempt, status,
                   input_sha256, output_sha256, tool_calls_json, started_utc, finished_utc
            FROM stage_executions
            WHERE run_id = ? AND candidate_id = ?
            ORDER BY id ASC
            """,
            (run_id, candidate_id),
        ).fetchall()
        results: list[StageExecutionRecord] = []
        for row in rows:
            raw_tools: Any = json.loads(str(row[8]))
            tool_calls = [str(t) for t in raw_tools] if isinstance(raw_tools, list) else []
            results.append(
                StageExecutionRecord(
                    id=int(row[0]),
                    run_id=str(row[1]),
                    candidate_id=str(row[2]),
                    stage=str(row[3]),
                    attempt=int(row[4]),
                    status=str(row[5]),
                    input_sha256=str(row[6]),
                    output_sha256=str(row[7]),
                    tool_calls=tool_calls,
                    started_utc=str(row[9]),
                    finished_utc=str(row[10]),
                )
            )
        return results
