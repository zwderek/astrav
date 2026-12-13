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
from astrav.pipeline.staging import (
    ALL_MODALITIES,
    COVERAGE_FILE,
    REQUIRED_VETO_MODALITIES,
    SUB_SOURCE_HEALTH_FILE,
    SURVEY_STAGE_ORDER,
    evaluate_modality_coverage,
    execute_plane_b_batch,
    stage_plane_b_batch,
    summarize_sub_source_health,
)
from astrav.pipeline.stubs import (
    UNVERIFIED_FETCH_STATUSES,
    NullDeterministicRunner,
    missing_required_veto_modalities,
)

__all__ = [
    "ALL_MODALITIES",
    "COVERAGE_FILE",
    "DEFAULT_HARVEST_CONCURRENCY",
    "PLUGIN_SURVEY_MASKS",
    "REQUIRED_VETO_MODALITIES",
    "SUB_SOURCE_HEALTH_FILE",
    "SURVEY_STAGE_ORDER",
    "UNVERIFIED_FETCH_STATUSES",
    "CandidatePipeline",
    "NullDeterministicRunner",
    "PipelineRuntime",
    "Stage",
    "build_runtime",
    "build_survey_client",
    "build_tool_registry",
    "evaluate_modality_coverage",
    "execute_plane_b_batch",
    "harvest_batch",
    "harvest_candidate",
    "missing_required_veto_modalities",
    "plugin_covers_candidate",
    "register_run_if_supported",
    "select_covering_plugins",
    "stage_plane_b_batch",
    "summarize_sub_source_health",
]
