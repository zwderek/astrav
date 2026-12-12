"""Unit tests for ``astrav-mcp`` JSON-Schema parity, offline mode, and loopback security."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pytest

from astrav.agents.pydantic_runner import PydanticAIAgentRunner
from astrav.agents.tools import export_pydantic_tool_schemas
from astrav.core.settings import AstraSettings
from astrav.guardrails.registry import OFFLINE_GUARDRAIL_TOOLS
from astrav.mcp.server import (
    BEARER_TOKEN_ENV,
    McpSecurityError,
    collect_mcp_tool_schemas,
    create_mcp_server,
    main,
    validate_http_bind,
)
from astrav.pipeline.registry import build_tool_registry


def _deref_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline local ``#/$defs/*`` references so FastMCP's dereferenced output_schema matches."""
    defs = dict(schema.get("$defs", {}))

    def _resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node and isinstance(node["$ref"], str):
                ref = node["$ref"]
                if ref.startswith("#/$defs/"):
                    target_name = ref.removeprefix("#/$defs/")
                    if target_name in defs:
                        return _resolve(defs[target_name])
            return {k: _resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        return node

    resolved = _resolve(schema)
    assert isinstance(resolved, dict)
    return resolved


@pytest.mark.unit
@pytest.mark.asyncio
async def test_mcp_and_pydantic_ai_zero_drift_schema_parity() -> None:
    """FastMCP and Pydantic AI agent tools must expose identical JSON schemas."""
    registry = build_tool_registry(offline_only=False)
    pydantic_schemas = export_pydantic_tool_schemas(registry, allow_network=True)
    mcp_server = create_mcp_server(offline_only=False, tool_specs=registry)
    mcp_schemas = await collect_mcp_tool_schemas(mcp_server)

    assert set(mcp_schemas) == set(registry) == set(pydantic_schemas)
    for name, spec in registry.items():
        expected_in = _deref_json_schema(spec.input_model.model_json_schema())
        expected_out = _deref_json_schema(spec.output_model.model_json_schema())
        assert _deref_json_schema(pydantic_schemas[name]) == expected_in
        assert _deref_json_schema(mcp_schemas[name]["input"]) == expected_in
        assert _deref_json_schema(mcp_schemas[name]["output"]) == expected_out


@pytest.mark.unit
@pytest.mark.asyncio
async def test_mcp_offline_only_and_tier3_zero_network_tools() -> None:
    """``--offline-only`` MCP and Tier-3 Referee must expose zero network tools."""
    offline_server = create_mcp_server(offline_only=True)
    offline_schemas = await collect_mcp_tool_schemas(offline_server)
    assert set(offline_schemas) == set(OFFLINE_GUARDRAIL_TOOLS)
    assert "literature_alias_clearance" not in offline_schemas
    assert "bounded_cutout_fetch" not in offline_schemas

    full_registry = build_tool_registry(offline_only=False)
    runner = PydanticAIAgentRunner(tool_specs=full_registry)
    assert set(runner.tier3_tool_names) == set(OFFLINE_GUARDRAIL_TOOLS)
    assert "literature_alias_clearance" not in runner.tier3_tool_names
    assert "bounded_cutout_fetch" not in runner.tier3_tool_names


@pytest.mark.unit
def test_mcp_http_loopback_and_bearer_security_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """HTTP transport must refuse non-loopback binds unless ``--allow-remote`` + token exist."""
    validate_http_bind("127.0.0.1", allow_remote=False, bearer_token=None)
    validate_http_bind("localhost", allow_remote=False, bearer_token=None)

    with pytest.raises(McpSecurityError, match="--allow-remote"):
        validate_http_bind("0.0.0.0", allow_remote=False, bearer_token="secret-token")

    with pytest.raises(McpSecurityError, match=BEARER_TOKEN_ENV):
        validate_http_bind("0.0.0.0", allow_remote=True, bearer_token="")

    validate_http_bind("0.0.0.0", allow_remote=True, bearer_token="valid-token")

    monkeypatch.delenv(BEARER_TOKEN_ENV, raising=False)
    assert main(["--transport", "http", "--host", "0.0.0.0"]) == 2
    assert main(["--transport", "http", "--host", "0.0.0.0", "--allow-remote"]) == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_mcp_http_bearer_token_enforcement_and_offline_astropy_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live ASGI MCP app must enforce HTTP 401 vs 200 bearer auth and set offline Astropy env."""
    monkeypatch.delenv("ASTROPY_ALLOW_INTERNET", raising=False)
    server = create_mcp_server(offline_only=True, bearer_token="super-secret-token")
    assert os.environ.get("ASTROPY_ALLOW_INTERNET") == "False"

    # HPC profile sets mcp.offline_only=True by default and must be honored automatically.
    hpc_server = create_mcp_server(settings=AstraSettings(profile="hpc_slurm"))
    hpc_schemas = await collect_mcp_tool_schemas(hpc_server)
    assert set(hpc_schemas) == set(OFFLINE_GUARDRAIL_TOOLS)

    asgi_app = server.http_app()
    init_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "1.0"},
        },
    }
    headers = {"Accept": "application/json, text/event-stream"}
    async with asgi_app.router.lifespan_context(asgi_app):
        transport = httpx.ASGITransport(app=asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            no_auth = await client.post("/mcp", json=init_body, headers=headers)
            bad_auth = await client.post(
                "/mcp",
                json=init_body,
                headers={**headers, "Authorization": "Bearer wrong-token"},
            )
            good_auth = await client.post(
                "/mcp",
                json=init_body,
                headers={**headers, "Authorization": "Bearer super-secret-token"},
            )

    assert no_auth.status_code == 401
    assert bad_auth.status_code == 401
    assert good_auth.status_code == 200
