"""Single-source ``GUARDRAIL_TOOL_REGISTRY`` assembler across Plane B and Plane A."""

from __future__ import annotations

from typing import TYPE_CHECKING

from astrav.core.settings import AstraSettings
from astrav.core.tools import ToolRegistry, ToolSpec
from astrav.guardrails.registry import OFFLINE_GUARDRAIL_TOOLS

if TYPE_CHECKING:
    from astrav.surveys.client import SurveyClient


def build_tool_registry(
    *,
    offline_only: bool = False,
    survey_client: SurveyClient | None = None,
    settings: AstraSettings | None = None,
) -> dict[str, ToolSpec]:
    """Assemble the unified read-only ``GUARDRAIL_TOOL_REGISTRY``.

    When ``offline_only=True``, never imports ``astrav.surveys`` and exposes only
    Plane B deterministic tools with ``network_required=False``.
    """
    registry = ToolRegistry(list(OFFLINE_GUARDRAIL_TOOLS.values()))
    if not offline_only:
        from astrav.pipeline.runtime import build_survey_client
        from astrav.surveys.tools import build_network_survey_tools

        client = survey_client or build_survey_client(settings or AstraSettings())
        for spec in build_network_survey_tools(client).values():
            registry.register(spec)
    return registry.as_dict()
