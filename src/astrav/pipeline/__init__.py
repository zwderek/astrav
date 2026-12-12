"""Layer 3 orchestration: composition root, tool registry, harvesting, staging, and pipeline."""

from astrav.pipeline.harvest import (
    DEFAULT_HARVEST_CONCURRENCY,
    PLUGIN_SURVEY_MASKS,
    harvest_batch,
    harvest_candidate,
    plugin_covers_candidate,
    select_covering_plugins,
)
from astrav.pipeline.orchestrator import CandidatePipeline, Stage
from astrav.pipeline.registry import build_tool_registry
from astrav.pipeline.runtime import (
    PipelineRuntime,
    build_runtime,
    build_survey_client,
    register_run_if_supported,
)
from astrav.pipeline.staging import SURVEY_STAGE_ORDER, execute_plane_b_batch, stage_plane_b_batch
from astrav.pipeline.stubs import NullDeterministicRunner

__all__ = [
    "DEFAULT_HARVEST_CONCURRENCY",
    "PLUGIN_SURVEY_MASKS",
    "SURVEY_STAGE_ORDER",
    "CandidatePipeline",
    "NullDeterministicRunner",
    "PipelineRuntime",
    "Stage",
    "build_runtime",
    "build_survey_client",
    "build_tool_registry",
    "execute_plane_b_batch",
    "harvest_batch",
    "harvest_candidate",
    "plugin_covers_candidate",
    "register_run_if_supported",
    "select_covering_plugins",
    "stage_plane_b_batch",
]
