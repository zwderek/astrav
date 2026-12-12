# Contributing to Project ASTRA-V

Thank you for contributing to **ASTRA-V** (*Archival Scientific Triage, Reproducible Analysis & Verification*). This guide explains the development setup, architectural boundaries, plugin contracts, and pull request checks.

## 1. Local Development Environment

### Prerequisites
- **Linux, macOS, or Windows 11 with WSL2 Ubuntu 24.04 (`ext4`):** On Windows, clone the repository inside native WSL2 `ext4` (e.g., `~/astrav`), never under `/mnt/c/`.
- **Tools:** Python `3.12`, [`uv`](https://docs.astral.sh/uv/) (`0.13.15+`), [`just`](https://github.com/casey/just), and Docker (`Docker Desktop` with WSL2 integration or native `docker-ce`).

### Quick Bootstrap
```bash
git clone https://github.com/astrav-org/astrav.git ~/astrav
cd ~/astrav

# Install full local development & test dependencies from uv.lock
uv sync --frozen --extra local --extra agents --extra ui --extra mcp --group dev

# Optional: install local git pre-commit hooks (works with pre-commit or prek)
uv run pre-commit install

# Run fast lint, format, static typing, and Two-Plane boundary checks
just check

# Run fast offline unit & contract tests ($0 API cost, <5s)
just test
```

If you need local archive or LLM credentials for manual live tests, copy `.env.example` to `.env` and lock file permissions:
```bash
cp .env.example .env
chmod 600 .env
```
Never commit `.env` or real credentials.

## 2. Two-Plane Architectural Laws

Five `[tool.importlinter]` contracts in `pyproject.toml` are enforced on every commit and pull request (`uv run lint-imports`):

1. **Hexagonal Layering:** `cli | ui | mcp` -> `evals` -> `pipeline` -> `agents | surveys | sources | stores | sandbox` -> `guardrails` -> `core`.
2. **Plane B Air-Gap (`astrav.guardrails` & `astrav.core`):** Must import **zero** network, database, cloud, UI, MCP, or LLM packages (`httpx`, `requests`, `astroquery`, `fsspec`, `duckdb`, `polars`, `pyarrow`, `psycopg`, `pydantic_ai`, `fastmcp`, `typer`, `rich`, `marimo`). `astrav-sandbox` uses Python stdlib `argparse` only.
3. **Anti-P-Hacking Write Isolation:** `astrav.agents` cannot import `astrav.stores`, `astrav.sources`, `astrav.surveys`, or `astrav.sandbox`. LLMs never mutate `SelectionManifest` or `TrialLedger`.
4. **LLM SDK Containment:** Only `astrav.agents` may import `pydantic_ai`, `anthropic`, `google`, or `openai`.
5. **MCP Isolation:** Only `astrav.mcp` may import `fastmcp` or `mcp`.

## 3. Extending ASTRA-V via Entry-Point Plugins

ASTRA-V exposes three standard PEP 621 `entry_points` plugin groups so external packages can add surveys, physics falsifiers, or candidate sources without editing core orchestration:

- **`astrav.surveys` (`SurveyPlugin`):** Receives a core-managed `SurveyClient` (which handles `RateLimitLease`, retries, SHA-256 disk caching, and `row_count < MAXREC` truncation checks) and returns a typed `SurveyPayload`.
- **`astrav.falsifiers` (`FalsifierPlugin`):** Pure offline Plane B physics check (`network_required=False`). Automatically binds into `OFFLINE_GUARDRAIL_TOOLS` for `astrav-sandbox`, stage-filtered agents, and `astrav-mcp`.
- **`astrav.sources` (`SourcePlugin`):** Emits validated `CandidateRecord` streams.

## 4. Three-Tier Verification Policy

| Tier | Command | Cost / Speed | When to Run |
| :--- | :--- | :---: | :--- |
| **Tier 1: Unit & Contract Tests** | `just test` | `$0` / `<5s` | Every commit & PR (`ALLOW_MODEL_REQUESTS=False`; uses `ArchiveClient` + `respx` and typed `FunctionModel` factories—never `vcrpy` on dynamic TAP async URLs) |
| **Tier 2: Deterministic Eval** | `just eval-det` | `$0` / `<8s` | Every PR (`ALLOW_MODEL_REQUESTS=False`; runs offline fixtures through Tiers 0–2.5 + Charter Gate math) |
| **Tier 3: Live Calibration Gate** | `uv run astrav eval --live` | `~$6–$10` | Manual/local only before changing prompt rubrics in `src/astrav/agents/prompts.py` or cutting a release |

To verify air-gapped Docker reproducibility locally:
```bash
just sandbox-build
just sandbox-run ./tests/fixtures/artifacts/smoke_3star ./runs/sandbox_out
```

## 5. Branch Naming & Pull Request Workflow

1. Create a topic branch from `main`: `feat/<slug>`, `fix/<slug>`, `science/<slug>`, `docs/<slug>`, or `chore/<slug>`.
2. Keep schemas additive within `schema_major=1` (`allow_nan=False`) and preserve `trial_ledger` append-only SQL triggers.
3. Run `just check` and `just test` before pushing.
4. Open a Pull Request completing all items in `.github/pull_request_template.md`. Protected paths (`guardrails/`, `prompts.py`, `migrations/`, `docker/`) require `CODEOWNERS` review and green CI (`lint-type-arch`, `plane-b-isolation`, `test-and-deterministic-eval`, and `sandbox-parity`).
