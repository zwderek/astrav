# Two-Plane Separation & Import Contracts

ASTRA-V separates network/LLM orchestration (**Plane A**) from deterministic astrophysics and verification (**Plane B**).

## Five CI-Enforced Import Contracts

All five `[tool.importlinter]` contracts in `pyproject.toml` run with `include_external_packages = true` on every commit (`just check` and CI `lint-type-arch`):

1. **Hexagonal Architecture Layers:** `cli | ui | mcp` -> `evals` -> `pipeline` -> `agents | surveys | sources | stores | sandbox` -> `guardrails` -> `core`.
2. **Plane B Air-Gap Lock:** `astrav.guardrails` and `astrav.core` cannot import network, database, cloud, UI, MCP, or LLM modules (including stdlib `socket`, `ssl`, `http`, `urllib`, `sqlite3`, `subprocess`, and third-party `httpx`, `astroquery`, `fsspec`, `duckdb`, `polars`, `psycopg`, `pydantic_ai`, `fastmcp`, `typer`, `rich`, `marimo`).
3. **Anti-P-Hacking Write Isolation:** `astrav.agents` cannot import `astrav.stores`, `astrav.sources`, `astrav.surveys`, or `astrav.sandbox`.
4. **LLM SDK Containment:** Only `astrav.agents` may directly import `pydantic_ai`, `anthropic`, `google`, or `openai`.
5. **MCP Server Containment:** Only `astrav.mcp` may import `fastmcp` or `mcp`.

Ruff rule `TID251` additionally bans `importlib.import_module` and `builtins.__import__` inside `src/` so dynamic imports cannot bypass static contract checks.

## Multi-Stage Container Enforcement

In `docker/Dockerfile`, `sandbox-runtime` installs **only** `uv sync --frozen --no-dev --no-editable --extra science` and runs with `--network none --read-only --cap-drop ALL`. CI job `plane-b-isolation` verifies that zero forbidden Plane A packages exist in a clean `--extra science` virtual environment and asserts exact `metrics.json` SHA-256 parity with `sandbox-parity`.
