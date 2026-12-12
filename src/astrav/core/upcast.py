"""Explicit major-version JSON upcaster registry for persisted ASTRA-V artifacts."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

UpcasterFn = Callable[[dict[str, Any]], dict[str, Any]]


class SchemaUpcastError(ValueError):
    """Raised when a JSON artifact cannot be upcast to the requested major version."""


class UpcastRegistry:
    """Registry of explicit major-version JSON payload upcasters."""

    def __init__(self) -> None:
        self._steps: dict[tuple[str, int], tuple[int, UpcasterFn]] = {}

    def register(
        self,
        schema_name: str,
        *,
        from_major: int,
        to_major: int,
        fn: UpcasterFn,
    ) -> None:
        """Register an explicit upcast transition ``from_major -> to_major``."""
        if to_major <= from_major:
            msg = f"Upcaster target ({to_major}) must exceed source ({from_major})."
            raise ValueError(msg)
        key = (schema_name, from_major)
        if key in self._steps:
            msg = f"Duplicate upcaster for {schema_name} major version {from_major}."
            raise ValueError(msg)
        self._steps[key] = (to_major, fn)

    def upcast(
        self,
        schema_name: str,
        payload: dict[str, Any],
        *,
        target_major: int = 1,
    ) -> dict[str, Any]:
        """Upcast a JSON dictionary to ``target_major`` without mutating the input."""
        data = deepcopy(payload)
        raw_major = data.get("schema_major", 1)
        if not isinstance(raw_major, int) or isinstance(raw_major, bool):
            msg = f"Invalid schema_major value for {schema_name}: {raw_major!r}"
            raise SchemaUpcastError(msg)

        current = raw_major
        if current > target_major:
            msg = (
                f"Cannot downgrade {schema_name} from schema_major={current} "
                f"to target_major={target_major}."
            )
            raise SchemaUpcastError(msg)

        while current < target_major:
            step = self._steps.get((schema_name, current))
            if step is None:
                msg = (
                    f"No upcaster registered for {schema_name} "
                    f"from schema_major={current} toward {target_major}."
                )
                raise SchemaUpcastError(msg)
            next_major, fn = step
            data = fn(data)
            data["schema_major"] = next_major
            current = next_major

        return data


DEFAULT_UPCASTER = UpcastRegistry()


def register_upcaster(
    schema_name: str,
    *,
    from_major: int,
    to_major: int,
    fn: UpcasterFn,
) -> None:
    """Register an upcaster on the default process-wide registry."""
    DEFAULT_UPCASTER.register(schema_name, from_major=from_major, to_major=to_major, fn=fn)


def upcast_payload(
    schema_name: str,
    payload: dict[str, Any],
    *,
    target_major: int = 1,
) -> dict[str, Any]:
    """Upcast a JSON payload using the default registry."""
    return DEFAULT_UPCASTER.upcast(schema_name, payload, target_major=target_major)
