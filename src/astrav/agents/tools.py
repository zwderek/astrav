"""Stage-filtered auto-binding of ``ToolSpec`` entries onto Pydantic AI V2 ``Tool`` objects."""

from __future__ import annotations

from typing import Any

from pydantic_ai import Tool

from astrav.core.tools import ToolSpec, ainvoke


def filter_tool_specs(
    tool_specs: dict[str, ToolSpec],
    *,
    allow_network: bool,
) -> dict[str, ToolSpec]:
    """Filter ``ToolSpec`` mappings by stage network policy (Tier-3 gets offline tools ONLY)."""
    if allow_network:
        return dict(tool_specs)
    return {name: spec for name, spec in tool_specs.items() if not spec.network_required}


def tool_spec_to_pydantic_tool(spec: ToolSpec) -> Tool[Any]:
    """Wrap one ``ToolSpec`` into a Pydantic AI V2 ``Tool`` preserving exact JSON schema."""

    async def _invoke(**kwargs: Any) -> dict[str, Any]:
        validated_out = await ainvoke(spec, kwargs)
        return dict(validated_out.model_dump(mode="json"))

    return Tool.from_schema(
        function=_invoke,
        name=spec.name,
        description=spec.description,
        json_schema=spec.input_model.model_json_schema(),
        takes_ctx=False,
    )


def build_pydantic_tools(
    tool_specs: dict[str, ToolSpec] | None,
    *,
    allow_network: bool,
) -> list[Tool[Any]]:
    """Build stage-filtered Pydantic AI V2 ``Tool`` objects from ``GUARDRAIL_TOOL_REGISTRY``."""
    if not tool_specs:
        return []
    allowed = filter_tool_specs(tool_specs, allow_network=allow_network)
    return [tool_spec_to_pydantic_tool(allowed[name]) for name in sorted(allowed)]


def export_pydantic_tool_schemas(
    tool_specs: dict[str, ToolSpec],
    *,
    allow_network: bool = True,
) -> dict[str, dict[str, Any]]:
    """Export registered Pydantic AI tool input JSON schemas for CI parity tests."""
    tools = build_pydantic_tools(tool_specs, allow_network=allow_network)
    return {tool.name: dict(tool.tool_def.parameters_json_schema) for tool in tools}
