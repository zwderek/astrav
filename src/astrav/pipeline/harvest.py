"""Plane A archive harvester staging immutable raw payloads into ``ArtifactStore``."""

from __future__ import annotations

from collections.abc import Iterable

from astrav.core.plugins import SurveyPlugin
from astrav.core.ports import ArtifactStore, StateStore
from astrav.core.schemas import CandidateRecord, JobStatus, PipelineStage, SurveyPayload
from astrav.surveys.client import SurveyClient


async def harvest_candidate(
    *,
    run_id: str,
    candidate: CandidateRecord,
    plugins: list[SurveyPlugin],
    survey_client: SurveyClient,
    artifact_store: ArtifactStore,
    state_store: StateStore,
) -> list[SurveyPayload]:
    """Fetch all survey payloads for one candidate and mark job ``READY_PLANE_B``."""
    state_store.enqueue_candidate(run_id, candidate, status=JobStatus.PENDING_HARVEST)
    payloads: list[SurveyPayload] = []
    for plugin in plugins:
        payload = await plugin.fetch(candidate, survey_client)
        payloads.append(payload)
        artifact_store.write_json(
            run_id,
            f"{candidate.candidate_id}/raw/{plugin.name}.json",
            payload.model_dump(mode="json"),
        )
    manifest_sha = artifact_store.compute_manifest_sha256(run_id, candidate.candidate_id)
    state_store.update_status(
        run_id,
        candidate.candidate_id,
        JobStatus.READY_PLANE_B,
        PipelineStage.HARVEST,
        artifact_manifest_sha256=manifest_sha,
    )
    return payloads


async def harvest_batch(
    *,
    run_id: str,
    candidates: Iterable[CandidateRecord],
    plugins: list[SurveyPlugin],
    survey_client: SurveyClient,
    artifact_store: ArtifactStore,
    state_store: StateStore,
) -> dict[str, list[SurveyPayload]]:
    """Harvest a batch of candidates into ``ArtifactStore`` and transition them to Plane B."""
    results: dict[str, list[SurveyPayload]] = {}
    for candidate in candidates:
        results[candidate.candidate_id] = await harvest_candidate(
            run_id=run_id,
            candidate=candidate,
            plugins=plugins,
            survey_client=survey_client,
            artifact_store=artifact_store,
            state_store=state_store,
        )
    return results
