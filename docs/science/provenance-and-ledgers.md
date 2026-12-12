# Provenance Number Lock & TrialLedger

ASTRA-V prevents hallucinated numeric claims and unlogged multiple-hypothesis testing through two deterministic mechanisms.

## 1. Tier-2.5 Provenance Number Lock (`VerifiedRefereeHandoff`)

Before any candidate reaches the Tier-3 Referee:

1. `astrav.guardrails.provenance.check_number_lock` checks every structured `ClaimedNumber` in `ForensicDossier` against `EvidencePacket.metrics`, `EvidencePacket.provenance_numbers`, and `FalsifierOutput.metrics`.
2. Every decimal or scientific-notation literal in `dossier.summary` and `dossier.hypotheses` (including Unicode minus `−` and explicit trailing-zero precision such as `10.00`) must match a verified `EvidencePacket` float within half-ULP decimal rounding tolerance.
3. Only `mint_verified_handoff(packet, dossier)` constructs a `VerifiedRefereeHandoff` (carrying the SHA-256 hash of canonical `EvidencePacket` JSON), which `AgentRunner.run_tier3_referee` requires at type-check and runtime boundaries.

## 2. Append-Only SHA-256 `TrialLedger`

Every pre-registered sweep or statistical test appends `(run_id, candidate_id, test_name, p_value, n_effective_trials, prev_hash, row_hash)` to `trial_ledger`:

- Each row hashes `(seq, run_id, candidate_id, test_name, p_value, n_effective_trials, prev_hash)` with SHA-256 (`GENESIS` root).
- Both SQLite (`PRAGMA recursive_triggers = ON`) and PostgreSQL migrations install `BEFORE UPDATE` and `BEFORE DELETE` triggers that abort any mutation or `INSERT OR REPLACE` overwrite.
- Startup migration checks (`astrav.stores.migrator`) and `astrav verify` assert both trigger presence and end-to-end SHA-256 hash-chain integrity.
