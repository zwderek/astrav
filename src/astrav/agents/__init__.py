"""Layer 4 Plane A bounded LLM agents (sole package allowed to import ``pydantic_ai``)."""

from astrav.agents.cost import build_usage_limits, estimate_cost_usd, extract_turn_usage
from astrav.agents.prompts import (
    TIER2A_CLEARANCE_PROMPT,
    TIER2B_DOSSIER_PROMPT,
    TIER3_REFEREE_PROMPT,
    render_tier2a_user_prompt,
    render_tier2b_user_prompt,
    render_tier3_user_prompt,
)
from astrav.agents.pydantic_runner import (
    SUPPORTED_V2_PREFIXES,
    PydanticAIAgentRunner,
    validate_v2_model_name,
)
from astrav.agents.tools import (
    build_pydantic_tools,
    export_pydantic_tool_schemas,
    filter_tool_specs,
    tool_spec_to_pydantic_tool,
)

__all__ = [
    "SUPPORTED_V2_PREFIXES",
    "TIER2A_CLEARANCE_PROMPT",
    "TIER2B_DOSSIER_PROMPT",
    "TIER3_REFEREE_PROMPT",
    "PydanticAIAgentRunner",
    "build_pydantic_tools",
    "build_usage_limits",
    "estimate_cost_usd",
    "export_pydantic_tool_schemas",
    "extract_turn_usage",
    "filter_tool_specs",
    "render_tier2a_user_prompt",
    "render_tier2b_user_prompt",
    "render_tier3_user_prompt",
    "tool_spec_to_pydantic_tool",
    "validate_v2_model_name",
]
