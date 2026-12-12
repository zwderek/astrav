"""Plane B ``OFFLINE_GUARDRAIL_TOOLS`` registry and ``astrav.falsifiers`` auto-binding.

``OFFLINE_GUARDRAIL_TOOLS`` is the Plane B half of the single ``GUARDRAIL_TOOL_REGISTRY``
that ``astrav.pipeline.registry.build_tool_registry`` assembles. Every entry has
``network_required=False`` and ``read_only=True``; third-party ``astrav.falsifiers``
plugins that ask for network access are refused.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib.metadata import EntryPoint

from astrav.core.plugins import FALSIFIER_ENTRY_POINT_GROUP, FalsifierPlugin, discover_entry_points
from astrav.core.tools import ToolSpec
from astrav.guardrails.ast_guard import AstGuardInput, AstGuardReport, run_ast_guard_tool
from astrav.guardrails.blends import HotDogBlendFalsifier
from astrav.guardrails.cutouts import CutoutApertureFalsifier
from astrav.guardrails.provenance import ProvenanceNumberLockFalsifier
from astrav.guardrails.sed import GridBicSedFalsifier
from astrav.guardrails.stats import TRIAL_CORRECTION_TOOL

BUILTIN_MODULE_PREFIX = "astrav.guardrails."

AST_GUARD_TOOL = ToolSpec(
    name="ast_static_guard",
    description=(
        "AST / No-RNG static guard: rejects random, numpy.random, network, subprocess, "
        "dynamic-code, and bare-except fallbacks in an analysis script without running it."
    ),
    input_model=AstGuardInput,
    output_model=AstGuardReport,
    handler=run_ast_guard_tool,
    network_required=False,
)

DEFAULT_BATCH_FALSIFIERS: tuple[str, ...] = (
    "cutout_aperture_metrics",
    "sed_grid_bic",
    "hotdog_blend_prior",
)
"""Falsifiers that ``astrav-sandbox run-batch`` runs when the request names none."""


def builtin_falsifiers() -> dict[str, FalsifierPlugin]:
    """Return fresh instances of the built-in Plane B falsifiers keyed by name."""
    plugins: list[FalsifierPlugin] = [
        CutoutApertureFalsifier(),
        GridBicSedFalsifier(),
        HotDogBlendFalsifier(),
        ProvenanceNumberLockFalsifier(),
    ]
    return {plugin.name: plugin for plugin in plugins}


def _load_third_party(entry_point: EntryPoint, errors: dict[str, str]) -> FalsifierPlugin | None:
    try:
        obj = entry_point.load()
        plugin = obj() if isinstance(obj, type) else obj
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        errors[entry_point.name] = f"load failed: {type(exc).__name__}: {exc}"
        return None
    if not isinstance(plugin, FalsifierPlugin):
        errors[entry_point.name] = "object does not implement FalsifierPlugin"
        return None
    return plugin


def discover_falsifiers(
    *, include_entry_points: bool = True
) -> tuple[dict[str, FalsifierPlugin], dict[str, str]]:
    """Return ``(plugins, load_errors)`` for built-in and third-party falsifiers."""
    plugins = builtin_falsifiers()
    errors: dict[str, str] = {}
    if not include_entry_points:
        return plugins, errors
    for ep_name, entry_point in sorted(discover_entry_points(FALSIFIER_ENTRY_POINT_GROUP).items()):
        if entry_point.value.startswith(BUILTIN_MODULE_PREFIX):
            continue
        plugin = _load_third_party(entry_point, errors)
        if plugin is None:
            continue
        if plugin.name in plugins:
            errors[ep_name] = f"duplicate falsifier name {plugin.name!r}"
            continue
        plugins[plugin.name] = plugin
    return plugins, errors


def build_offline_guardrail_tools(
    *,
    include_entry_points: bool = True,
    plugins: Mapping[str, FalsifierPlugin] | None = None,
) -> tuple[dict[str, ToolSpec], dict[str, str]]:
    """Return ``(tools, load_errors)``; refuse any tool with ``network_required=True``."""
    errors: dict[str, str] = {}
    if plugins is None:
        plugins, errors = discover_falsifiers(include_entry_points=include_entry_points)
    tools: dict[str, ToolSpec] = {}
    for name, plugin in plugins.items():
        try:
            spec = plugin.to_tool_spec()
        except (TypeError, ValueError, AttributeError) as exc:
            errors[name] = f"to_tool_spec failed: {type(exc).__name__}: {exc}"
            continue
        if spec.network_required:
            errors[name] = "network_required=True is forbidden in Plane B"
            continue
        if spec.name in tools:
            errors[name] = f"duplicate tool name {spec.name!r}"
            continue
        tools[spec.name] = spec
    for spec in (TRIAL_CORRECTION_TOOL, AST_GUARD_TOOL):
        tools[spec.name] = spec
    return dict(sorted(tools.items())), errors


FALSIFIER_PLUGINS: dict[str, FalsifierPlugin]
FALSIFIER_LOAD_ERRORS: dict[str, str]
FALSIFIER_PLUGINS, FALSIFIER_LOAD_ERRORS = discover_falsifiers()

OFFLINE_GUARDRAIL_TOOLS: dict[str, ToolSpec]
TOOL_LOAD_ERRORS: dict[str, str]
OFFLINE_GUARDRAIL_TOOLS, TOOL_LOAD_ERRORS = build_offline_guardrail_tools(plugins=FALSIFIER_PLUGINS)

__all__ = [
    "AST_GUARD_TOOL",
    "DEFAULT_BATCH_FALSIFIERS",
    "FALSIFIER_LOAD_ERRORS",
    "FALSIFIER_PLUGINS",
    "OFFLINE_GUARDRAIL_TOOLS",
    "TOOL_LOAD_ERRORS",
    "build_offline_guardrail_tools",
    "builtin_falsifiers",
    "discover_falsifiers",
]
