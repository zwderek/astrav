# Project ASTRA-V

**Archival Scientific Triage, Reproducible Analysis & Verification**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

**ASTRA-V** is an open-source, deterministic-first **AI-Agentic Archival Forensic Discovery Engine** for public astronomy. It automates multi-archive cross-matching, physical artifact falsification, literature clearance, and SHA-256-verified dossier generation across local workstations (16 GB RAM WSL2 + Docker), multi-worker Cloud containers (PostgreSQL + S3/RustFS), and air-gapped academic HPC clusters (SLURM + Apptainer `.sif`) with **zero code rewrite**.

---

## Core Engineering Principles

1. **Two-Plane Separation (Air-Gapped Science Core):**
   - **Plane B (`sandbox-runtime`, `astrav[science]`):** All coordinate propagation, AB/Vega photometry, `.fits.fz` aperture diagnostics, Grid-BIC SED fitting, PSF blend priors, AST/No-RNG verification, and `ProvenanceNumberLock` checks execute inside an offline, read-only container (`--network none --read-only --cap-drop ALL`) with **zero** network, database, UI, MCP, or LLM dependencies.
   - **Plane A (`app-runtime`, `astrav[local,agents,ui]`):** Manages rate-limited archive harvesting (`SurveyClient` + `RateLimitLease`), durable SQLite WAL / PostgreSQL state, zero-RAM OpenTelemetry JSONL tracing (`traces.jsonl`), and bounded multi-model Pydantic AI V2 synthesis.
2. **Compile-Time Anti-Hallucination & Anti-P-Hacking Gates:**
   - LLMs never write unguarded astrometry/photometry scripts and cannot mutate pre-registered YAML `SelectionManifest` files or the append-only SHA-256 `TrialLedger` (protected by SQL `BEFORE UPDATE`/`BEFORE DELETE` triggers).
   - Only deterministic Tier-2.5 `ProvenanceNumberLock` can mint a `VerifiedRefereeHandoff` accepted by the isolated Tier-3 Referee.
   - Archive harvesters enforce quad-state `FetchStatus` (`row_count < MAXREC` truncation aborts) and Gaia DR4 defensive checks (`dr3_neighbourhood`, `DATAMODEL_GAIA`/`DATAMODEL_STANDARD`, and OBMT nanosecond timestamp guards).
3. **Single-Source Tool Registry (`GUARDRAIL_TOOL_REGISTRY`):**
   - One typed `ToolSpec` registry drives offline `astrav-sandbox` batch execution, stage-filtered Pydantic AI tools, and the optional loopback-locked `astrav-mcp` server with zero JSON-Schema drift.
4. **16 GB RAM-Honest Local Ergonomics:**
   - Zero always-on heavyweight daemons (`0 MB` default observability via `astrav.db` + `traces.jsonl` + `astrav inspect`). Opt-in Arize Phoenix (`--profile obs`) and PostgreSQL 17 + RustFS (`--profile cloud-sim`) live cleanly in `docker/compose.scale.yaml`.

---

## Modular Installation (PEP 621 Extras)

| Install Target | Command | Footprint & Use Case |
| :--- | :--- | :--- |
| **Core Contracts Only** | `uv pip install astrav` | ~5 MB (`pydantic`, `pydantic-settings[yaml]`, `pyyaml`) for third-party plugin authors |
| **Plane B Air-Gapped Physics** | `uv pip install "astrav[science]"` | Offline `astrav-sandbox` CLI, Astropy + bundled `astropy-iers-data`, SciPy, Photutils, Matplotlib |
| **Deterministic Local Workstation** | `uv pip install "astrav[local]"` | `science` + DuckDB/Polars/MOC (`lake`) + archive harvesters (`surveys`) + Typer/Rich CLI (zero LLM deps) |
| **Full Local Pipeline + UI** | `uv pip install "astrav[local,agents,ui]"` | Adds Pydantic AI V2 (`>=2.80.0`), `CostLedger`, OTel JSONL, and Marimo Tier-4 review workbench |
| **Optional FastMCP Server** | `uv pip install "astrav[mcp]"` | Loopback-locked `astrav-mcp` (`stdio` default, `--offline-only` supported) |
| **Cloud Scale-Out** | `uv pip install "astrav[local,agents,cloud]"` | Adds `psycopg` v3 (`FOR UPDATE SKIP LOCKED`), `s3fs`, and OTLP exporter |

---

## Quickstart (WSL2 Ubuntu 24.04 `ext4` / Linux / macOS)

> **Windows 11 + WSL2 Note:** Keep the repository inside native WSL2 `ext4` (`~/astrav`), never `/mnt/c/`, and cap `%USERPROFILE%\.wslconfig` at `memory=6GB` (`autoMemoryReclaim=gradual`, `sparseVhd=true`) when running alongside Docker Desktop on a 16 GB RAM host. Migrating later to native `docker-ce` inside WSL2 Ubuntu (`systemd=true`) requires **zero** configuration changes and recovers ~1.6–2.3 GB RAM.

```bash
# 1. Sync locked dependencies
uv sync --frozen --extra local --extra agents --extra ui --extra mcp --group dev

# 2. Run Ruff, ty 1.0, and Two-Plane import-linter contracts
just check

# 3. Run fast offline unit & behavioral contract tests ($0 API cost, <5s)
just test

# 4. Run deterministic offline pipeline evaluation ($0 API cost)
just eval-det

# 5. Build and run the air-gapped Plane B Docker sandbox on the 3-star smoke fixture
just sandbox-build
just sandbox-run ./tests/fixtures/artifacts/smoke_3star ./runs/sandbox_out

# 6. Launch the read-only Tier-4 Marimo review workbench on http://127.0.0.1:2718
just ui
```

### Air-Gapped HPC Apptainer `.sif` Conversion
`sandbox-runtime` converts directly into an unprivileged Apptainer image with pre-baked Astropy config and `<2 ms` `/tmp/mpl` fontlist seeding:
```bash
apptainer build astrav-sandbox.sif docker-daemon://astrav-sandbox:local
apptainer exec --containall --no-home --cleanenv \
  --bind "${SCRATCH}/inputs:/inputs:ro" \
  --bind "${SCRATCH}/outputs:/outputs:rw" \
  --bind "${SLURM_TMPDIR}/tmp:/tmp:rw" \
  astrav-sandbox.sif /usr/local/bin/sandbox-entrypoint.sh astrav-sandbox run-batch /inputs/batch.json /outputs
```

---

## Repository Layout

```text
astrav/
├── pyproject.toml              # Featherweight base + PEP 621 extras + 5 import-linter contracts
├── uv.lock                     # Reproducible lockfile across WSL2, Docker, and HPC
├── compose.yaml                # Lean Day-1 3-service stack (app, air-gapped sandbox, ui)
├── docker/
│   ├── Dockerfile              # BuildKit 1.9 multi-stage: sandbox-runtime & app-runtime
│   ├── sandbox-entrypoint.sh   # <2 ms Matplotlib fontlist seed into writable noexec /tmp
│   └── compose.scale.yaml      # Opt-in --profile obs (Phoenix) & --profile cloud-sim (PG17 + RustFS)
├── justfile                    # Unified local & container commands with HOST_UID/HOST_GID parity
├── src/astrav/
│   ├── core/                   # Schemas (schema_major=1, allow_nan=False), Ports, Plugin Protocols, ToolSpec
│   ├── guardrails/             # Plane B air-gapped physics, AST/No-RNG guard, ProvenanceNumberLock
│   ├── surveys/                # SurveyClient, RateLimitLease, MocSurveyRouter, built-in archive plugins
│   ├── sources/                # ColdCaseTableSource & PreRegisteredSweepSource
│   ├── stores/                 # Checksummed SQL migrator, SQLite WAL / Postgres, TrialLedger, CostLedger, OTel JSONL
│   ├── sandbox/                # LocalVenv, DockerAirgap, and ApptainerHpc runners
│   ├── agents/                 # Bounded Pydantic AI V2 runner, prefix-stable prompts, cost guards
│   ├── pipeline/               # GUARDRAIL_TOOL_REGISTRY, stage-split harvest/analyze, ~60-LOC CandidatePipeline
│   ├── evals/                  # Pure-Python Charter Gates & --deterministic / --live harnesses
│   ├── cli/                    # Typer + Rich CLI (`astrav`) & zero-daemon `astrav inspect`
│   ├── ui/                     # Read-only Marimo Tier-4 triage app (`?mode=ro&immutable=1`)
│   └── mcp/                    # Optional loopback-locked FastMCP 3.x server (`astrav-mcp`)
└── tests/                      # Unit, Hypothesis property, respx archive, and FunctionModel contract tests
```

---

## Contributing, Security & Citation

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and submit new false-positive astrophysical masqueraders via our [Masquerader Issue Template](.github/ISSUE_TEMPLATE/masquerader_submission.yml).
- **Security:** See [SECURITY.md](SECURITY.md) for our Plane B sandbox threat model and private disclosure process.
- **License:** Distributed under the [Apache License, Version 2.0](LICENSE).
- **Citation:** Metadata is provided in [CITATION.cff](CITATION.cff) and [.zenodo.json](.zenodo.json).
