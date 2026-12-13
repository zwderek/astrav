"""Five internal hexagonal infrastructure ports plus the ArchiveClient HTTP test seam.

These Protocols are config-selected internal interfaces, never public ``entry_points``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from astrav.core.schemas import (
    CandidateRecord,
    ClearanceResult,
    EvidencePacket,
    FetchStatus,
    FollowupRequest,
    ForensicDossier,
    JobStatus,
    PipelineStage,
    RefereeVerdict,
    SandboxBatchRequest,
    SandboxBatchResult,
    VerifiedRefereeHandoff,
)

ModelT = TypeVar("ModelT", bound=BaseModel)


@runtime_checkable
class ArtifactStore(Protocol):
    """Port for immutable run artifacts (local ext4, S3/RustFS, or HPC $SCRATCH)."""

    def resolve_uri(self, run_id: str, rel_path: str) -> str: ...

    def write_bytes(self, run_id: str, rel_path: str, data: bytes) -> str: ...

    def read_bytes(self, uri: str) -> bytes: ...

    def write_json(self, run_id: str, rel_path: str, payload: dict[str, Any]) -> str: ...

    def read_json(self, uri: str) -> dict[str, Any]: ...

    def exists(self, uri: str) -> bool: ...

    def compute_manifest_sha256(self, run_id: str, candidate_id: str) -> str: ...


@runtime_checkable
class StateStore(Protocol):
    """Port for resumable candidate state and stage-boundary checkpointing."""

    def initialize(self) -> None: ...

    def enqueue_candidate(
        self,
        run_id: str,
        candidate: CandidateRecord,
        status: JobStatus = JobStatus.PENDING_HARVEST,
    ) -> None: ...

    def claim_next_candidate(
        self,
        run_id: str,
        worker_id: str,
        lease_ttl_s: int = 300,
    ) -> CandidateRecord | None: ...

    def update_status(
        self,
        run_id: str,
        candidate_id: str,
        status: JobStatus,
        stage: PipelineStage,
        *,
        attempt: int = 0,
        artifact_manifest_sha256: str | None = None,
    ) -> None: ...

    async def get_or_run(
        self,
        candidate_id: str,
        stage: str,
        artifact_rel_path: str,
        model_cls: type[ModelT],
        fn: Callable[[], ModelT | Awaitable[ModelT]],
    ) -> ModelT: ...

    async def run_bounded_followup(
        self,
        cand: CandidateRecord,
        packet: EvidencePacket,
        followup: FollowupRequest | None,
    ) -> EvidencePacket: ...


@runtime_checkable
class SandboxRunner(Protocol):
    """Port for executing air-gapped Plane B ``astrav-sandbox`` batches."""

    def run_batch(self, request: SandboxBatchRequest) -> SandboxBatchResult: ...

    def container_digest(self) -> str: ...


@runtime_checkable
class RateLimitLease(Protocol):
    """Port for local or distributed per-host archive rate-limit slot leasing."""

    def acquire(self, host: str, ttl_s: float = 60.0) -> AbstractAsyncContextManager[str]: ...


@runtime_checkable
class AgentRunner(Protocol):
    """Minimal 3-method internal boundary isolating LLM SDK churn from pipeline code."""

    async def run_tier2a_clearance(self, packet: EvidencePacket) -> ClearanceResult: ...

    async def run_tier2b_dossier(
        self,
        packet: EvidencePacket,
        *,
        attempt: int,
    ) -> ForensicDossier: ...

    async def run_tier3_referee(self, handoff: VerifiedRefereeHandoff) -> RefereeVerdict: ...


@runtime_checkable
class ArchiveClient(Protocol):
    """Low-level HTTP/TAP transport seam inside SurveyClient for offline unit tests."""

    async def query_tap(
        self,
        endpoint: str,
        adql: str,
        *,
        maxrec: int,
        timeout_s: float = 30.0,
    ) -> tuple[FetchStatus, list[dict[str, Any]]]: ...

    async def fetch_bytes(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        timeout_s: float = 30.0,
    ) -> tuple[FetchStatus, bytes]: ...
