"""Layer 1 optional FastMCP 3.x server facade."""

from astrav.mcp.server import (
    BEARER_TOKEN_ENV,
    LOOPBACK_HOSTS,
    McpSecurityError,
    StaticBearerTokenVerifier,
    build_arg_parser,
    collect_mcp_tool_schemas,
    create_mcp_server,
    main,
    validate_http_bind,
)

__all__ = [
    "BEARER_TOKEN_ENV",
    "LOOPBACK_HOSTS",
    "McpSecurityError",
    "StaticBearerTokenVerifier",
    "build_arg_parser",
    "collect_mcp_tool_schemas",
    "create_mcp_server",
    "main",
    "validate_http_bind",
]
