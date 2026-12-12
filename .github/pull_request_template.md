## Summary

<!-- Briefly describe what changed and why. Reference any related issue (e.g., Closes #12). -->

## Change Category

- [ ] `feat/*` — New survey/falsifier/source plugin, CLI command, or pipeline capability
- [ ] `fix/*` — Bug fix, archive parser fix, or schema/migration fix
- [ ] `science/*` — Deterministic physics falsifier, prompt rubric, calibration fixture, or masquerader entry
- [ ] `docs/*` — Documentation, citation metadata, or tutorials
- [ ] `chore/*` — Dependency pins, container hygiene, or CI maintenance

## ASTRA-V Architectural & Scientific Invariants Checklist

- [ ] **Two-Plane Air-Gap Intact:** `uv run lint-imports` passes; `astrav.guardrails` and `astrav.core` import zero network, DB, cloud, UI, MCP, or LLM packages.
- [ ] **Additive Schema & Ledger Safety:** `schema_major=1` and `allow_nan=False` preserved; no SQL migration drops or bypasses `trial_ledger` append-only `BEFORE UPDATE`/`BEFORE DELETE` triggers.
- [ ] **Single-Source Tool Registry Parity:** Any `ToolSpec` change preserves 100% JSON-Schema parity across `astrav-sandbox`, Pydantic AI agent tools, and `astrav-mcp`.
- [ ] **Offline `$0` Verification Green:** `just check`, `just test` (`ALLOW_MODEL_REQUESTS=False`), and `just eval-det` pass locally.
- [ ] **Prompt / Rubric Calibration Evidence (`science/*` only):** Attached or referenced local `uv run astrav eval --live` `gate_report.json` summary (`mimic >= 95%`, `null FPR <= 2%`, `recall >= 80%`).
- [ ] **Zero Secrets Committed:** No real API keys, archive passwords, bearer tokens, or `.env` files appear in the diff.
