"""Thin hardened FastMCP 3.x facade binding ``GUARDRAIL_TOOL_REGISTRY`` (``astrav-mcp``)."""

from __future__ import annotations

import argparse
import hmac
import os
import sys
from collections.abc import Sequence
from typing import Any

from fastmcp import FastMCP
from fastmcp.server.auth import AccessToken, TokenVerifier
from fastmcp.tools.function_tool import FunctionTool

from astrav.core.settings import AstraSettings
from astrav.core.tools import ToolSpec, ainvoke
from astrav.pipeline.registry import build_tool_registry

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
BEARER_TOKEN_ENV = "ASTRAV_MCP_BEARER_TOKEN"


class McpSecurityError(ValueError):
    """Raised when ``astrav-mcp`` HTTP transport violates loopback/bearer security policy."""


class StaticBearerTokenVerifier(TokenVerifier):
    """Constant-time HTTP bearer token verifier using ``hmac.compare_digest``."""

    def __init__(self, expected_token: str) -> None:
        super().__init__()
        if not expected_token or not expected_token.strip():
            msg = "StaticBearerTokenVerifier requires a non-empty bearer token."
            raise McpSecurityError(msg)
        self._expected_token = expected_token

    async def verify_token(self, token: str) -> AccessToken | None:
        if not token or not hmac.compare_digest(token, self._expected_token):
            return None
        return AccessToken(
            token=token,
            client_id="astrav-mcp-client",
            scopes=["astrav:read"],
        )


def validate_http_bind(
    host: str,
    *,
    allow_remote: bool,
    bearer_token: str | None,
) -> None:
    """Refuse non-loopback HTTP binds unless ``--allow-remote`` and bearer token are both set."""
    if host.strip().lower() in LOOPBACK_HOSTS:
        return
    if not allow_remote:
        msg = (
            f"Refusing non-loopback MCP HTTP bind on {host!r}: "
            "pass --allow-remote AND set ASTRAV_MCP_BEARER_TOKEN."
        )
        raise McpSecurityError(msg)
    if not bearer_token or not bearer_token.strip():
        msg = (
            f"Refusing remote MCP HTTP bind on {host!r}: "
            f"environment variable {BEARER_TOKEN_ENV} must be non-empty."
        )
        raise McpSecurityError(msg)


def _spec_to_fastmcp_tool(spec: ToolSpec) -> FunctionTool:
    async def _invoke(**kwargs: Any) -> dict[str, Any]:
        validated_out = await ainvoke(spec, kwargs)
        return dict(validated_out.model_dump(mode="json"))

    return FunctionTool(
        name=spec.name,
        description=spec.description,
        fn=_invoke,
        parameters=spec.input_model.model_json_schema(),
        output_schema=spec.output_model.model_json_schema(),
    )


def create_mcp_server(
    *,
    offline_only: bool | None = None,
    settings: AstraSettings | None = None,
    tool_specs: dict[str, ToolSpec] | None = None,
    bearer_token: str | None = None,
) -> FastMCP:
    """Build a ``FastMCP("astrav")`` server auto-bound from ``GUARDRAIL_TOOL_REGISTRY``."""
    cfg = settings or AstraSettings()
    effective_offline = cfg.mcp.offline_only if offline_only is None else offline_only
    if effective_offline:
        os.environ["ASTROPY_ALLOW_INTERNET"] = "False"
    specs = (
        dict(tool_specs)
        if tool_specs is not None
        else build_tool_registry(offline_only=effective_offline, settings=cfg)
    )
    auth = StaticBearerTokenVerifier(bearer_token) if bearer_token else None
    server = FastMCP("astrav", auth=auth)
    for name in sorted(specs):
        server.add_tool(_spec_to_fastmcp_tool(specs[name]))
    return server


async def collect_mcp_tool_schemas(server: FastMCP) -> dict[str, dict[str, Any]]:
    """Return ``{tool_name: {"input": ..., "output": ...}}`` from a ``FastMCP`` instance."""
    tools = await server.list_tools()
    return {
        tool.name: {
            "input": dict(tool.parameters),
            "output": dict(tool.output_schema) if tool.output_schema is not None else {},
        }
        for tool in tools
    }


def build_arg_parser(settings: AstraSettings | None = None) -> argparse.ArgumentParser:
    """Create CLI argument parser for ``astrav-mcp`` using ``McpSettings`` defaults."""
    cfg = (settings or AstraSettings()).mcp
    parser = argparse.ArgumentParser(
        prog="astrav-mcp",
        description="ASTRA-V hardened FastMCP 3.x tool server.",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default=cfg.default_transport,
        help="MCP transport (default from McpSettings: stdio).",
    )
    parser.add_argument(
        "--host",
        default=cfg.bind_host,
        help="HTTP bind host (locked to 127.0.0.1 unless --allow-remote + bearer token).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=cfg.bind_port,
        help="HTTP bind port (default from McpSettings: 8765).",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Explicitly allow non-loopback HTTP bind (requires ASTRAV_MCP_BEARER_TOKEN).",
    )
    parser.add_argument(
        "--offline-only",
        action="store_true",
        default=cfg.offline_only,
        help="Expose Plane B offline guardrail tools only (never imports astrav.surveys).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``astrav-mcp`` console script."""
    settings = AstraSettings()
    args = build_arg_parser(settings).parse_args(list(argv) if argv is not None else None)
    bearer_token = os.getenv(BEARER_TOKEN_ENV) or None
    if args.transport == "http":
        try:
            validate_http_bind(
                args.host,
                allow_remote=bool(args.allow_remote),
                bearer_token=bearer_token,
            )
        except McpSecurityError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    active_bearer = bearer_token if args.transport == "http" else None
    server = create_mcp_server(
        offline_only=bool(args.offline_only),
        settings=settings,
        bearer_token=active_bearer,
    )
    if args.transport == "stdio":
        server.run(transport="stdio", show_banner=False)
    else:
        server.run(transport="http", host=args.host, port=args.port, show_banner=False)
    return 0
