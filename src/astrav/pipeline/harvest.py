"""Plane A archive harvester staging immutable raw payloads into ``ArtifactStore``."""

from __future__ import annotations

import asyncio
import copy
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from astrav.core.plugins import SurveyPlugin
from astrav.core.ports import ArtifactStore, StateStore
from astrav.core.schemas import CandidateRecord, JobStatus, PipelineStage, SurveyPayload
from astrav.surveys.client import SurveyClient
from astrav.surveys.moc_router import MocSurveyRouter

DEFAULT_HARVEST_CONCURRENCY = 24

# Mapping from top-level SurveyPlugin names to MocSurveyRouter coverage keys.
PLUGIN_SURVEY_MASKS: dict[str, tuple[str, ...]] = {
    "gaia_dr4": ("gaia_dr4",),
    "neowise": ("neowise",),
    "legacy_dr10": (
        "euclid_dr1_foundation",
        "legacy_dr10",
        "decaps2",
        "panstarrs1",
        "vhs_ukidss",
    ),
    "radio_cutout": ("radio_cutout", "vlass", "racs", "lotss"),
    "vetting": ("vetting", "erosita_de_dr2", "5xmm_dr15", "sdss5_dr20_valis"),
}


def _bind_plugin_router(plugin: SurveyPlugin, router: MocSurveyRouter) -> SurveyPlugin:
    """Return a shallow plugin copy bound to ``router`` when the plugin exposes ``.router``."""
    existing = getattr(plugin, "router", None)
    if isinstance(existing, MocSurveyRouter) and existing is not router:
        cloned: Any = copy.copy(plugin)
        cloned.router = router
        return cloned
    return plugin


def plugin_covers_candidate(
    plugin: SurveyPlugin,
    candidate: CandidateRecord,
    router: MocSurveyRouter,
) -> bool:
    """Return True when ``plugin`` has at least one covering sky mask at ``(ra, dec)``.

    All-sky plugins without an explicit restrictive mask in ``router`` (such as
    ``gaia_dr4`` and ``neowise`` under ``MocSurveyRouter.with_default_surveys()``)
    default to ``True``.
    """
    registered = set(router.registered_surveys())
    keys = PLUGIN_SURVEY_MASKS.get(plugin.name, (plugin.name,))
    matching_keys = [key for key in keys if key in registered]
    if not matching_keys:
        return True
    return any(router.covers(key, candidate.ra_deg, candidate.dec_deg) for key in matching_keys)


def select_covering_plugins(
    candidate: CandidateRecord,
    plugins: Sequence[SurveyPlugin],
    router: MocSurveyRouter,
) -> list[SurveyPlugin]:
    """Filter ``plugins`` down to those whose sky footprint covers ``candidate``."""
    return [plugin for plugin in plugins if plugin_covers_candidate(plugin, candidate, router)]


def _persist_payload_cutouts(
    *,
    run_id: str,
    candidate_id: str,
    plugin_name: str,
    payload: SurveyPayload,
    artifact_store: ArtifactStore,
) -> SurveyPayload:
    """Persist local cutout blobs into ``ArtifactStore`` so remote S3/HPC workers can stage them."""
    if not payload.artifacts:
        return payload
    seen_sources: dict[Path, str] = {}
    stored_artifacts: dict[str, str] = {}
    for art_key, art_path in payload.artifacts.items():
        local_file = Path(str(art_path))
        if local_file.is_file():
            resolved = local_file.resolve()
            if resolved not in seen_sources:
                safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(art_key)).strip("_") or "cutout"
                if not safe_name.lower().endswith((".fits", ".fits.fz")):
                    safe_name = f"{safe_name}.fits"
                rel_path = f"{candidate_id}/raw/cutouts/{plugin_name}_{safe_name}"
                seen_sources[resolved] = artifact_store.write_bytes(
                    run_id, rel_path, resolved.read_bytes()
                )
            stored_artifacts[art_key] = seen_sources[resolved]
        else:
            stored_artifacts[art_key] = str(art_path)
    return payload.model_copy(update={"artifacts": stored_artifacts})


async def harvest_candidate(
    *,
    run_id: str,
    candidate: CandidateRecord,
    plugins: Sequence[SurveyPlugin],
    survey_client: SurveyClient,
    artifact_store: ArtifactStore,
    state_store: StateStore,
    router: MocSurveyRouter | None = None,
    prefetched: Mapping[str, SurveyPayload] | None = None,
) -> list[SurveyPayload]:
    """Fetch covering survey payloads concurrently for one candidate and mark ``READY_PLANE_B``."""
    active_router = router if router is not None else MocSurveyRouter.with_default_surveys()
    bound_plugins = [_bind_plugin_router(plugin, active_router) for plugin in plugins]
    covering = select_covering_plugins(candidate, bound_plugins, active_router)

    state_store.enqueue_candidate(run_id, candidate, status=JobStatus.PENDING_HARVEST)

    pre_map = dict(prefetched or {})
    to_fetch = [plugin for plugin in covering if plugin.name not in pre_map]
    fetched_list: list[SurveyPayload] = []
    if to_fetch:
        fetched_list = list(
            await asyncio.gather(*(plugin.fetch(candidate, survey_client) for plugin in to_fetch))
        )
    fetched_by_name = {
        plugin.name: payload for plugin, payload in zip(to_fetch, fetched_list, strict=True)
    }

    payloads: list[SurveyPayload] = []
    for plugin in covering:
        raw_payload = (
            pre_map[plugin.name] if plugin.name in pre_map else fetched_by_name[plugin.name]
        )
        payload = _persist_payload_cutouts(
            run_id=run_id,
            candidate_id=candidate.candidate_id,
            plugin_name=plugin.name,
            payload=raw_payload,
            artifact_store=artifact_store,
        )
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
    plugins: Sequence[SurveyPlugin],
    survey_client: SurveyClient,
    artifact_store: ArtifactStore,
    state_store: StateStore,
    router: MocSurveyRouter | None = None,
    max_concurrency: int = DEFAULT_HARVEST_CONCURRENCY,
    use_batch_plugins: bool = True,
    close_client: bool = True,
) -> dict[str, list[SurveyPayload]]:
    """Concurrently harvest a batch of candidates with MOC sky routing and optional batch TAP."""
    if max_concurrency < 1:
        msg = f"max_concurrency must be >= 1, got {max_concurrency!r}"
        raise ValueError(msg)

    try:
        candidate_list = list(candidates)
        if not candidate_list:
            return {}

        active_router = router if router is not None else MocSurveyRouter.with_default_surveys()
        bound_plugins = [_bind_plugin_router(plugin, active_router) for plugin in plugins]

        prefetched_by_cid: dict[str, dict[str, SurveyPayload]] = {
            cand.candidate_id: {} for cand in candidate_list
        }
        sem = asyncio.Semaphore(max_concurrency)
        batch_tasks: list[tuple[str, Any]] = []
        batch_covered_by_cid: dict[str, set[str]] = {
            cand.candidate_id: set() for cand in candidate_list
        }
        if use_batch_plugins and len(candidate_list) > 1:
            for plugin in bound_plugins:
                batch_fn = getattr(plugin, "fetch_batch", None)
                if not callable(batch_fn):
                    continue
                covering_cands = [
                    cand
                    for cand in candidate_list
                    if plugin_covers_candidate(plugin, cand, active_router)
                ]
                if len(covering_cands) > 1:
                    batch_tasks.append((plugin.name, batch_fn(covering_cands, survey_client)))
                    for cand in covering_cands:
                        batch_covered_by_cid[cand.candidate_id].add(plugin.name)

        if batch_tasks:

            async def _run_batch_tasks() -> None:
                batch_outputs = await asyncio.gather(*(coro for _, coro in batch_tasks))
                for (plugin_name, _), mapping in zip(batch_tasks, batch_outputs, strict=True):
                    if isinstance(mapping, Mapping):
                        for cid, payload in mapping.items():
                            if cid in prefetched_by_cid and isinstance(payload, SurveyPayload):
                                prefetched_by_cid[cid][plugin_name] = payload

            async def _prefetch_non_batch(cand: CandidateRecord) -> None:
                covering = select_covering_plugins(cand, bound_plugins, active_router)
                batched_names = batch_covered_by_cid[cand.candidate_id]
                non_batch = [p for p in covering if p.name not in batched_names]
                if not non_batch:
                    return
                async with sem:
                    fetched = await asyncio.gather(
                        *(p.fetch(cand, survey_client) for p in non_batch)
                    )
                for p, payload in zip(non_batch, fetched, strict=True):
                    prefetched_by_cid[cand.candidate_id][p.name] = payload

            await asyncio.gather(
                _run_batch_tasks(),
                *(_prefetch_non_batch(cand) for cand in candidate_list),
            )

        async def _run_one(cand: CandidateRecord) -> tuple[str, list[SurveyPayload]]:
            async with sem:
                res = await harvest_candidate(
                    run_id=run_id,
                    candidate=cand,
                    plugins=bound_plugins,
                    survey_client=survey_client,
                    artifact_store=artifact_store,
                    state_store=state_store,
                    router=active_router,
                    prefetched=prefetched_by_cid.get(cand.candidate_id),
                )
                return cand.candidate_id, res

        pairs = await asyncio.gather(*(_run_one(cand) for cand in candidate_list))
        pair_map = dict(pairs)
        return {cand.candidate_id: pair_map[cand.candidate_id] for cand in candidate_list}
    finally:
        if close_client:
            aclose_fn = getattr(survey_client, "aclose", None)
            if callable(aclose_fn):
                res = aclose_fn()
                if asyncio.iscoroutine(res):
                    await res
