"""Layer 3 orchestration: composition root, tool registry, harvesting, staging, and pipeline."""

from astrav.pipeline.harvest import harvest_batch, harvest_candidate
from astrav.pipeline.orchestrator import CandidatePipeline, Stage
from astrav.pipeline.registry import build_tool_registry
from astrav.pipeline.runtime import (
    PipelineRuntime,
    build_runtime,
    build_survey_client,
    register_run_if_supported,
)
from astrav.pipeline.staging import execute_plane_b_batch, stage_plane_b_batch
from astrav.pipeline.stubs import NullDeterministicRunner

__all__ = [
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
    "register_run_if_supported",
    "stage_plane_b_batch",
]
