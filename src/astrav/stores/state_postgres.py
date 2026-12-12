"""PostgreSQL multi-worker StateStore (SKIP LOCKED) and PostgresRateLimitLease."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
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
from astrav.stores.migrator import apply_postgres_migrations

ModelT = TypeVar("ModelT", bound=BaseModel)

CLAIM_NEXT_CANDIDATE_SQL = """
UPDATE candidate_jobs
SET status = 'RUNNING',
    worker_id = %(worker_id)s,
    lease_expires_at = NOW() + make_interval(secs => %(lease_ttl_s)s),
    updated_utc = NOW()
WHERE (run_id, candidate_id) = (
    SELECT run_id, candidate_id
    FROM candidate_jobs
    WHERE run_id = %(run_id)s
      AND (
        status = 'READY_PLANE_B'
        OR (status = 'RUNNING' AND lease_expires_at <= NOW())
      )
    ORDER BY candidate_id
    FOR UPDATE SKIP LOCKED
    LIMIT 1
)
RETURNING candidate_id, candidate_json;
""".strip()

ACQUIRE_LEASE_SQL = """
UPDATE archive_leases
SET holder_id = %(holder_id)s,
    expires_at = NOW() + make_interval(secs => %(ttl_s)s)
WHERE (host, slot_id) = (
    SELECT host, slot_id
    FROM archive_leases
    WHERE host = %(host)s
      AND (holder_id IS NULL OR expires_at <= NOW())
    ORDER BY slot_id
    FOR UPDATE SKIP LOCKED
    LIMIT 1
)
RETURNING slot_id;
""".strip()

RELEASE_LEASE_SQL = """
UPDATE archive_leases
SET holder_id = NULL, expires_at = NULL
WHERE host = %(host)s AND slot_id = %(slot_id)s AND holder_id = %(holder_id)s;
""".strip()


def _connect_psycopg(database_url: str) -> Any:
    try:
        import psycopg  # ty: ignore[import-not-found]
    except ImportError as exc:
        msg = "PostgreSQL backend requires the optional extra: uv pip install 'astrav[cloud]'"
        raise RuntimeError(msg) from exc
    return psycopg.connect(database_url)


class PostgresRateLimitLease:
    """Zero-Redis distributed per-host archive rate-limit lease backed by PostgreSQL."""

    def __init__(self, database_url: str, *, poll_interval_s: float = 0.25) -> None:
        self.database_url = database_url
        self.poll_interval_s = poll_interval_s

    def _try_acquire_sync(self, host: str, holder_id: str, ttl_s: float) -> int | None:
        with _connect_psycopg(self.database_url) as conn, conn.cursor() as cur:
            cur.execute(
                ACQUIRE_LEASE_SQL,
                {"host": host, "holder_id": holder_id, "ttl_s": ttl_s},
            )
            row = cur.fetchone()
            conn.commit()
            return int(row[0]) if row is not None else None

    def _release_sync(self, host: str, slot_id: int, holder_id: str) -> None:
        with _connect_psycopg(self.database_url) as conn, conn.cursor() as cur:
            cur.execute(
                RELEASE_LEASE_SQL,
                {"host": host, "slot_id": slot_id, "holder_id": holder_id},
            )
            conn.commit()

    @asynccontextmanager
    async def acquire(self, host: str, ttl_s: float = 60.0) -> AsyncGenerator[str, None]:
        """Acquire a crash-safe TTL lease slot for ``host`` using ``FOR UPDATE SKIP LOCKED``."""
        holder_id = f"pg:{uuid.uuid4().hex[:12]}"
        slot_id: int | None = None
        while slot_id is None:
            slot_id = await asyncio.to_thread(self._try_acquire_sync, host, holder_id, ttl_s)
            if slot_id is None:
                await asyncio.sleep(self.poll_interval_s)
        try:
            yield f"{holder_id}:slot{slot_id}"
        finally:
            await asyncio.to_thread(self._release_sync, host, slot_id, holder_id)


class PostgresStateStore:
    """Multi-worker PostgreSQL StateStore using atomic ``SKIP LOCKED`` job claims."""

    def __init__(
        self,
        database_url: str,
        *,
        run_id: str,
        artifact_store: ArtifactStore,
    ) -> None:
        self.database_url = database_url
        self.run_id = run_id
        self.artifact_store = artifact_store

    def initialize(self) -> None:
        with _connect_psycopg(self.database_url) as conn:
            apply_postgres_migrations(conn)

    def enqueue_candidate(
        self,
        run_id: str,
        candidate: CandidateRecord,
        status: JobStatus = JobStatus.PENDING_HARVEST,
    ) -> None:
        stage = (
            PipelineStage.HARVEST.value
            if status == JobStatus.PENDING_HARVEST
            else PipelineStage.PHYSICS.value
        )
        with _connect_psycopg(self.database_url) as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO candidate_jobs (
                    run_id, candidate_id, candidate_json, status, stage
                ) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (run_id, candidate_id) DO NOTHING
                """,
                (run_id, candidate.candidate_id, candidate.to_strict_json(), status.value, stage),
            )
            conn.commit()

    def claim_next_candidate(
        self,
        run_id: str,
        worker_id: str,
        lease_ttl_s: int = 300,
    ) -> CandidateRecord | None:
        with _connect_psycopg(self.database_url) as conn, conn.cursor() as cur:
            cur.execute(
                CLAIM_NEXT_CANDIDATE_SQL,
                {"run_id": run_id, "worker_id": worker_id, "lease_ttl_s": lease_ttl_s},
            )
            row = cur.fetchone()
            conn.commit()
        if row is None:
            return None
        return CandidateRecord.model_validate_json(str(row[1]))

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
        with _connect_psycopg(self.database_url) as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE candidate_jobs
                SET status = %s,
                    stage = %s,
                    attempt = %s,
                    artifact_manifest_sha256 = COALESCE(%s, artifact_manifest_sha256),
                    updated_utc = NOW()
                WHERE run_id = %s AND candidate_id = %s
                """,
                (
                    status.value,
                    stage.value,
                    attempt,
                    artifact_manifest_sha256,
                    run_id,
                    candidate_id,
                ),
            )
            conn.commit()

    async def get_or_run(
        self,
        candidate_id: str,
        stage: str,
        artifact_rel_path: str,
        model_cls: type[ModelT],
        fn: Callable[[], ModelT | Awaitable[ModelT]],
    ) -> ModelT:
        rel = f"{candidate_id}/{artifact_rel_path.lstrip('/')}"
        uri = self.artifact_store.resolve_uri(self.run_id, rel)
        if self.artifact_store.exists(uri):
            raw = self.artifact_store.read_json(uri)
            return model_cls.model_validate(upcast_payload(model_cls.__name__, raw, target_major=1))
        started = datetime.now(UTC).isoformat()
        res = fn()
        out = await res if inspect.isawaitable(res) else res
        validated = out if isinstance(out, model_cls) else model_cls.model_validate(out)
        payload = validated.model_dump(mode="json")
        self.artifact_store.write_json(self.run_id, rel, payload)
        canonical_bytes = json.dumps(payload, allow_nan=False, sort_keys=True).encode("utf-8")
        _ = (started, hashlib.sha256(canonical_bytes).hexdigest())
        return validated

    async def run_bounded_followup(
        self,
        cand: CandidateRecord,
        packet: EvidencePacket,
        followup: FollowupRequest | None,
    ) -> EvidencePacket:
        _ = cand
        flag = (
            f"followup_applied:{followup.reason[:64]}"
            if followup is not None
            else "followup_applied:unspecified"
        )
        return packet.model_copy(update={"flags": [*packet.flags, flag]})
