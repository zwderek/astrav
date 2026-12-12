# Project ASTRA-V

**Archival Scientific Triage, Reproducible Analysis & Verification**

ASTRA-V is an open-source, deterministic-first **AI-Agentic Archival Forensic Discovery Engine** for public astronomy. It combines strict **Two-Plane Separation** (air-gapped Plane B astrophysics and provenance verification paired with Plane A rate-limited archive harvesting and bounded Pydantic AI V2 triage) with zero-rewrite portability from a 16 GB RAM WSL2 laptop to Cloud PostgreSQL/RustFS and air-gapped SLURM/Apptainer HPC clusters.

## Core Guarantees

- **Air-Gapped Science Core (`astrav[science]`):** Deterministic aperture metrics, Grid-BIC SED falsifiers, PSF blend priors, AST/No-RNG static inspection, and `ProvenanceNumberLock` execute offline inside `--network none --read-only --cap-drop ALL` containers with zero network, database, UI, MCP, or LLM packages.
- **Compile-Time Provenance Gate:** Only deterministic Tier-2.5 `ProvenanceNumberLock` mints a `VerifiedRefereeHandoff` accepted by the Tier-3 Referee.
- **Anti-P-Hacking Ledgers:** Pre-registered YAML `SelectionManifest` files and an append-only SHA-256 `TrialLedger` (enforced by SQL `BEFORE UPDATE` and `BEFORE DELETE` triggers) prevent unlogged threshold tuning.
- **Single-Source Tool Registry:** One `GUARDRAIL_TOOL_REGISTRY` drives `astrav-sandbox`, stage-filtered Pydantic AI tools, and the loopback-locked `astrav-mcp` server with zero JSON-Schema drift.

## Documentation Map

- [Quickstart (WSL2 & Air-Gapped Sandbox)](tutorials/quickstart.md)
- [Writing a Survey or Falsifier Plugin](how-to/plugins.md)
- [Air-Gapped HPC Apptainer Deployment](how-to/apptainer-hpc.md)
- [Cloud Parity Simulator (PostgreSQL 17 & RustFS)](how-to/cloud-sim.md)
- [Two-Plane Separation & Import Contracts](science/two-plane-architecture.md)
- [Provenance Number Lock & TrialLedger](science/provenance-and-ledgers.md)
- [Calibration Ladder & Masquerader Suite](science/calibration-gates.md)
- [API Reference: Core Contracts](reference/core.md), [Plane B Guardrails](reference/guardrails.md), and [Pipeline & Stores](reference/pipeline.md)
