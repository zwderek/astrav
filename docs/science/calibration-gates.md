# Calibration Ladder & Masquerader Suite

ASTRA-V separates fast deterministic regression checks from live multi-model calibration gates.

## Three Verification Tiers

1. **Tier 1 — Offline Unit & Behavioral Contract Tests (`just test`, `$0`, `<5s`):**
   - Runs with `ALLOW_MODEL_REQUESTS=False`.
   - Exercises Plane B physics and `hypothesis` property tests, `ArchiveClient` + `respx` TAP truncation and Gaia DR4 OBMT nanosecond guards, SQLite `trial_ledger` trigger and hash-chain invariants, `astrav-mcp` JSON-Schema parity and bearer-token auth, and typed `FunctionModel` behavioral contracts.
2. **Tier 2 — Deterministic Pipeline & Charter Gate Harness (`just eval-det`, `$0`, `<8s`):**
   - Runs `uv run astrav eval --deterministic` across offline fixture batches (`tests/fixtures/artifacts/`) through deterministic Plane B falsifiers and Tier-2.5 provenance verification, validating Charter Gate math (`evaluate_charter_gates`).
3. **Tier 3 — Live Multi-Model Calibration Gate (`uv run astrav eval --live`, manual/local):**
   - Evaluates live Gemini (Tier-2A/2B) and Claude (Tier-3 Referee) models against the blinded Torture Suite before prompt rubric edits or releases (`mimic rejection >= 95%`, `null-sky FPR <= 2%`, `rare-discovery recall >= 80%`, and `ARCHIVALLY_UNRESOLVABLE` enforcement at the PSF confusion floor).

## Contributing Astrophysical Masqueraders

Community astronomers can submit known false-positive masqueraders (background Hot DOG / AGN blends, hierarchical triples, YSO/AGB shells, cirrus, or instrumental artifacts) through the repository's structured **Masquerader Submission** issue form (`.github/ISSUE_TEMPLATE/masquerader_submission.yml`) using canonical `VerdictCode` targets (`INSTRUMENTAL_ARTIFACT`, `KNOWN_MIMIC`, or `ARCHIVALLY_UNRESOLVABLE`).
