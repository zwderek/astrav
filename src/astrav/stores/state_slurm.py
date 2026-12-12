"""Air-gapped SLURM array-task shard manifest StateStore."""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypeVar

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

ModelT = TypeVar("ModelT", bound=BaseModel)


class SlurmShardStateStore:
    """Zero-DB shard manifest StateStore for air-gapped HPC SLURM array jobs."""

    def __init__(
        self,
        shard_manifest_path: str | Path,
        *,
        run_id: str,
        artifact_store: ArtifactStore | None = None,
        task_id: int | None = None,
        task_count: int | None = None,
    ) -> None:
        self.shard_manifest_path = Path(shard_manifest_path)
        self.run_id = run_id
        self.artifact_store: ArtifactStore = artifact_store or LocalArtifactStore(
            self.shard_manifest_path.parent
        )
        self.task_id = (
            task_id if task_id is not None else int(os.getenv("SLURM_ARRAY_TASK_ID", "0"))
        )
        self.task_count = max(
            1,
            task_count if task_count is not None else int(os.getenv("SLURM_ARRAY_TASK_COUNT", "1")),
        )
        self._queue: list[CandidateRecord] = []
        self._statuses: dict[str, tuple[JobStatus, PipelineStage, int]] = {}

    def initialize(self) -> None:
        """Load the deterministic shard slice assigned to ``self.task_id``."""
        if not self.shard_manifest_path.exists():
            return
        raw = json.loads(self.shard_manifest_path.read_text(encoding="utf-8"))
        entries = raw.get("candidates", []) if isinstance(raw, dict) else raw
        all_candidates = [CandidateRecord.model_validate(item) for item in entries]
        self._queue = [
            cand
            for idx, cand in enumerate(all_candidates)
            if idx % self.task_count == self.task_id % self.task_count
        ]

    def enqueue_candidate(
        self,
        run_id: str,
        candidate: CandidateRecord,
        status: JobStatus = JobStatus.READY_PLANE_B,
    ) -> None:
        _ = run_id
        self._queue.append(candidate)
        self._statuses[candidate.candidate_id] = (status, PipelineStage.PHYSICS, 0)

    def claim_next_candidate(
        self,
        run_id: str,
        worker_id: str,
        lease_ttl_s: int = 300,
    ) -> CandidateRecord | None:
        _ = (run_id, worker_id, lease_ttl_s)
        if not self._queue:
            return None
        cand = self._queue.pop(0)
        self._statuses[cand.candidate_id] = (JobStatus.RUNNING, PipelineStage.PHYSICS, 0)
        return cand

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
        self._statuses[candidate_id] = (status, stage, attempt)
        self.artifact_store.write_json(
            run_id,
            f"{candidate_id}/slurm_status.json",
            {
                "candidate_id": candidate_id,
                "status": status.value,
                "stage": stage.value,
                "attempt": attempt,
                "task_id": self.task_id,
                "artifact_manifest_sha256": artifact_manifest_sha256 or "",
            },
        )

    async def get_or_run(
        self,
        candidate_id: str,
        stage: str,
        artifact_rel_path: str,
        model_cls: type[ModelT],
        fn: Callable[[], ModelT | Awaitable[ModelT]],
    ) -> ModelT:
        _ = stage
        rel = f"{candidate_id}/{artifact_rel_path.lstrip('/')}"
        uri = (
            self.artifact_store.resolve_uri(self.run_id, rel)
            if isinstance(self.artifact_store, LocalArtifactStore)
            else f"{self.run_id}/{rel}"
        )
        if self.artifact_store.exists(uri):
            raw = self.artifact_store.read_json(uri)
            return model_cls.model_validate(upcast_payload(model_cls.__name__, raw, target_major=1))
        result = fn()
        out = await result if inspect.isawaitable(result) else result
        validated = out if isinstance(out, model_cls) else model_cls.model_validate(out)
        self.artifact_store.write_json(self.run_id, rel, validated.model_dump(mode="json"))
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
