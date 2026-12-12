"""SQLite WAL StateStore and in-process per-host RateLimitLease."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import sqlite3
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from astrav.core.ports import ArtifactStore
from astrav.core.schemas import (
    CandidateRecord,
    EvidencePacket,
    FollowupRequest,
    JobStatus,
    PipelineStage,
)
from astrav.core.upcast import upcast_payload
from astrav.stores.artifacts import LocalArtifactStore
from astrav.stores.ledgers import StageExecutionLog
from astrav.stores.migrator import apply_sqlite_migrations

ModelT = TypeVar("ModelT", bound=BaseModel)

DEFAULT_HOST_LIMITS: dict[str, tuple[int, float]] = {
    # host: (max_concurrent_slots, max_requests_per_second)
    "gea.esac.esa.int": (3, 2.0),
    "irsa.ipac.caltech.edu": (4, 5.0),
    "www.legacysurvey.org": (4, 5.0),
}


class InProcessRateLimitLease:
    """Async semaphore + token-bucket rate limiter implementing ``RateLimitLease``."""

    def __init__(
        self,
        host_limits: dict[str, tuple[int, float]] | None = None,
        *,
        default_slots: int = 4,
        default_rate_per_s: float = 5.0,
    ) -> None:
        self._limits = dict(DEFAULT_HOST_LIMITS)
        if host_limits:
            self._limits.update(host_limits)
        self._default_slots = default_slots
        self._default_rate = default_rate_per_s
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._limiters: dict[str, Any] = {}

    def _get_controls(self, host: str) -> tuple[asyncio.Semaphore, Any]:
        slots, rate = self._limits.get(host, (self._default_slots, self._default_rate))
        if host not in self._semaphores:
            self._semaphores[host] = asyncio.Semaphore(slots)
        if host not in self._limiters:
            try:
                from aiolimiter import AsyncLimiter

                self._limiters[host] = AsyncLimiter(max_rate=rate, time_period=1.0)
            except ImportError:
                self._limiters[host] = None
        return self._semaphores[host], self._limiters[host]

    @asynccontextmanager
    async def acquire(self, host: str, ttl_s: float = 60.0) -> AsyncGenerator[str, None]:
        """Acquire a concurrency slot and rate token for ``host``."""
        _ = ttl_s
        sem, limiter = self._get_controls(host)
        token = f"local:{host}:{uuid.uuid4().hex[:12]}"
        async with sem:
            if limiter is not None:
                async with limiter:
                    yield token
            else:
                yield token


class SqliteStateStore:
    """SQLite WAL implementation of ``StateStore`` with stage-boundary artifact caching."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        run_id: str = "default",
        artifact_store: ArtifactStore | None = None,
        followup_handler: Callable[
            [CandidateRecord, EvidencePacket, FollowupRequest | None],
            EvidencePacket | Awaitable[EvidencePacket],
        ]
        | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.run_id = run_id
        self.artifact_store: ArtifactStore = artifact_store or LocalArtifactStore(
            self.db_path.parent
        )
        self._followup_handler = followup_handler
        self._conn: sqlite3.Connection | None = None

    @property
    def connection(self) -> sqlite3.Connection:
        """Return the open SQLite connection, initializing the DB on first access."""
        if self._conn is None:
            self.initialize()
        if self._conn is None:
            msg = "SQLite connection failed to initialize."
            raise RuntimeError(msg)
        return self._conn

    def initialize(self) -> None:
        """Open SQLite in WAL mode, apply checksummed migrations, and verify triggers."""
        if self._conn is not None:
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA recursive_triggers = ON")
        apply_sqlite_migrations(conn)
        self._conn = conn

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def register_run(
        self,
        run_id: str,
        *,
        config_sha256: str,
        plane_b_container_digest: str,
        status: str = "RUNNING",
    ) -> None:
        """Insert or update a run provenance record."""
        self.connection.execute(
            """
            INSERT INTO runs (run_id, config_sha256, plane_b_container_digest, created_utc, status)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET status = excluded.status
            """,
            (
                run_id,
                config_sha256,
                plane_b_container_digest,
                datetime.now(UTC).isoformat(),
                status,
            ),
        )
        self.connection.commit()

    def enqueue_candidate(
        self,
        run_id: str,
        candidate: CandidateRecord,
        status: JobStatus = JobStatus.PENDING_HARVEST,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        stage = (
            PipelineStage.HARVEST.value
            if status == JobStatus.PENDING_HARVEST
            else PipelineStage.PHYSICS.value
        )
        self.connection.execute(
            """
            INSERT INTO candidate_jobs (
                run_id, candidate_id, candidate_json, status, stage,
                attempt, worker_id, lease_expires_at, artifact_manifest_sha256, updated_utc
            ) VALUES (?, ?, ?, ?, ?, 0, NULL, NULL, '', ?)
            ON CONFLICT(run_id, candidate_id) DO NOTHING
            """,
            (run_id, candidate.candidate_id, candidate.to_strict_json(), status.value, stage, now),
        )
        self.connection.commit()

    def claim_next_candidate(
        self,
        run_id: str,
        worker_id: str,
        lease_ttl_s: int = 300,
    ) -> CandidateRecord | None:
        now = datetime.now(UTC)
        now_iso = now.isoformat()
        lease_until = (now + timedelta(seconds=lease_ttl_s)).isoformat()
        conn = self.connection
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                """
                SELECT candidate_id, candidate_json
                FROM candidate_jobs
                WHERE run_id = ?
                  AND (
                    status = ?
                    OR (status = ? AND lease_expires_at IS NOT NULL AND lease_expires_at <= ?)
                  )
                ORDER BY candidate_id ASC
                LIMIT 1
                """,
                (run_id, JobStatus.READY_PLANE_B.value, JobStatus.RUNNING.value, now_iso),
            ).fetchone()
            if row is None:
                conn.rollback()
                return None
            cand_id, cand_json = str(row[0]), str(row[1])
            conn.execute(
                """
                UPDATE candidate_jobs
                SET status = ?, worker_id = ?, lease_expires_at = ?, updated_utc = ?
                WHERE run_id = ? AND candidate_id = ?
                """,
                (JobStatus.RUNNING.value, worker_id, lease_until, now_iso, run_id, cand_id),
            )
            conn.commit()
            return CandidateRecord.model_validate_json(cand_json)
        except Exception:
            conn.rollback()
            raise

    def update_status(
        self,
        run_id: str,
        candidate_id: str,
        status: JobStatus,
        stage: PipelineStage,
        *,
        attempt: int = 0,
        artifact_manifest_sha256: str | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        if artifact_manifest_sha256 is not None:
            self.connection.execute(
                """
                UPDATE candidate_jobs
                SET status = ?, stage = ?, attempt = ?,
                    artifact_manifest_sha256 = ?, updated_utc = ?
                WHERE run_id = ? AND candidate_id = ?
                """,
                (
                    status.value,
                    stage.value,
                    attempt,
                    artifact_manifest_sha256,
                    now,
                    run_id,
                    candidate_id,
                ),
            )
        else:
            self.connection.execute(
                """
                UPDATE candidate_jobs
                SET status = ?, stage = ?, attempt = ?, updated_utc = ?
                WHERE run_id = ? AND candidate_id = ?
                """,
                (status.value, stage.value, attempt, now, run_id, candidate_id),
            )
        self.connection.commit()

    def list_candidates(
        self,
        run_id: str,
        *,
        status: JobStatus | None = None,
    ) -> list[CandidateRecord]:
        """List enqueued candidates for ``run_id``, optionally filtered by status."""
        if status is None:
            rows = self.connection.execute(
                "SELECT candidate_json FROM candidate_jobs WHERE run_id = ? ORDER BY candidate_id",
                (run_id,),
            ).fetchall()
        else:
            rows = self.connection.execute(
                """
                SELECT candidate_json FROM candidate_jobs
                WHERE run_id = ? AND status = ?
                ORDER BY candidate_id
                """,
                (run_id, status.value),
            ).fetchall()
        return [CandidateRecord.model_validate_json(str(r[0])) for r in rows]

    def _artifact_uri(self, candidate_id: str, artifact_rel_path: str) -> str:
        rel = f"{candidate_id}/{artifact_rel_path.lstrip('/')}"
        if isinstance(self.artifact_store, LocalArtifactStore):
            return self.artifact_store.resolve_uri(self.run_id, rel)
        return f"{self.run_id}/{rel}"

    async def get_or_run(
        self,
        candidate_id: str,
        stage: str,
        artifact_rel_path: str,
        model_cls: type[ModelT],
        fn: Callable[[], ModelT | Awaitable[ModelT]],
    ) -> ModelT:
        """Return cached stage JSON artifact or execute ``fn``, persisting + logging execution."""
        rel = f"{candidate_id}/{artifact_rel_path.lstrip('/')}"
        uri = self._artifact_uri(candidate_id, artifact_rel_path)
        if self.artifact_store.exists(uri):
            raw = self.artifact_store.read_json(uri)
            upcasted = upcast_payload(model_cls.__name__, raw, target_major=1)
            return model_cls.model_validate(upcasted)

        started = datetime.now(UTC).isoformat()
        input_hash = hashlib.sha256(f"{self.run_id}:{candidate_id}:{stage}".encode()).hexdigest()
        result_or_coro = fn()
        result = await result_or_coro if inspect.isawaitable(result_or_coro) else result_or_coro
        validated = result if isinstance(result, model_cls) else model_cls.model_validate(result)
        payload = validated.model_dump(mode="json")
        self.artifact_store.write_json(self.run_id, rel, payload)
        output_hash = hashlib.sha256(
            json.dumps(payload, allow_nan=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        attempt = 1 if "_rev1" in stage else 0
        StageExecutionLog(self.connection).record(
            run_id=self.run_id,
            candidate_id=candidate_id,
            stage=stage,
            attempt=attempt,
            status="COMPLETED",
            input_sha256=input_hash,
            output_sha256=output_hash,
            started_utc=started,
            finished_utc=datetime.now(UTC).isoformat(),
        )
        return validated

    async def run_bounded_followup(
        self,
        cand: CandidateRecord,
        packet: EvidencePacket,
        followup: FollowupRequest | None,
    ) -> EvidencePacket:
        """Execute a single bounded follow-up pass when Tier-3 requests more data."""
        if self._followup_handler is not None:
            res = self._followup_handler(cand, packet, followup)
            return await res if inspect.isawaitable(res) else res
        flag = (
            f"followup_applied:{followup.reason[:64]}"
            if followup is not None
            else "followup_applied:unspecified"
        )
        updated_flags = [*packet.flags, flag]
        return packet.model_copy(update={"flags": updated_flags})
