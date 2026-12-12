"""Zero-dependency ToolSpec, ToolRegistry, and async tool invocation contracts.

Drives deterministic Plane B execution, stage-filtered Pydantic AI agents,
and the optional FastMCP server from one shared registry with zero schema drift.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Single-source specification for a bounded read-only tool."""

    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: Callable[[Any], Any]
    network_required: bool
    read_only: Literal[True] = True

    def __post_init__(self) -> None:
        if not self.name:
            msg = "ToolSpec.name must be non-empty."
            raise ValueError(msg)
        if self.read_only is not True:
            msg = f"ToolSpec {self.name!r} violates read_only=True architectural invariant."
            raise ValueError(msg)


def _validate_input(spec: ToolSpec, raw_input: Mapping[str, Any] | BaseModel) -> BaseModel:
    if isinstance(raw_input, spec.input_model):
        return raw_input
    return spec.input_model.model_validate(raw_input)


def _validate_output(spec: ToolSpec, result: Any) -> BaseModel:
    if isinstance(result, spec.output_model):
        return result
    return spec.output_model.model_validate(result)


async def ainvoke(
    spec: ToolSpec,
    raw_input: Mapping[str, Any] | BaseModel,
) -> BaseModel:
    """Validate input, execute a sync or async tool handler, and validate output."""
    validated_in = _validate_input(spec, raw_input)
    result = spec.handler(validated_in)
    if inspect.isawaitable(result):
        result = await result
    return _validate_output(spec, result)


class ToolRegistry:
    """Immutable-view registry of validated ``ToolSpec`` entries."""

    def __init__(self, specs: list[ToolSpec] | None = None) -> None:
        self._specs: dict[str, ToolSpec] = {}
        if specs:
            for spec in specs:
                self.register(spec)

    def register(self, spec: ToolSpec) -> None:
        """Add a ``ToolSpec`` to the registry, rejecting duplicate names."""
        if spec.name in self._specs:
            msg = f"Duplicate tool registration: {spec.name!r}."
            raise ValueError(msg)
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        """Retrieve a ``ToolSpec`` by name."""
        if name not in self._specs:
            msg = f"Unknown tool: {name!r}."
            raise KeyError(msg)
        return self._specs[name]

    def offline_only(self) -> dict[str, ToolSpec]:
        """Return only Plane B tools with ``network_required=False``."""
        return {name: spec for name, spec in self._specs.items() if not spec.network_required}

    def as_dict(self) -> dict[str, ToolSpec]:
        """Return a shallow copy of all registered ``ToolSpec`` entries."""
        return dict(self._specs)

    def json_schemas(self) -> dict[str, dict[str, Any]]:
        """Export input and output JSON schemas for CI parity verification."""
        return {
            name: {
                "input": spec.input_model.model_json_schema(),
                "output": spec.output_model.model_json_schema(),
                "network_required": spec.network_required,
                "read_only": spec.read_only,
            }
            for name, spec in self._specs.items()
        }

    def validate_and_call(
        self,
        name: str,
        raw_input: Mapping[str, Any] | BaseModel,
    ) -> BaseModel:
        """Validate input, invoke a synchronous handler, and validate output."""
        spec = self.get(name)
        validated_in = _validate_input(spec, raw_input)
        result = spec.handler(validated_in)
        return _validate_output(spec, result)
