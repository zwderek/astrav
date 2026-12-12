# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` | Yes |
| `< 0.1.0` | No |

## Architectural Threat Model & Sandbox Guarantees

Project ASTRA-V enforces strict **Two-Plane Separation** so untrusted archive payloads and LLM-synthesized diagnostics cannot compromise host integrity, leak credentials, or fabricate unverified numeric claims:

1. **Plane B Air-Gap (`sandbox-runtime`):**
   - Executes with `network_mode: none`, `read_only: true`, `cap_drop: [ALL]`, `security_opt: ["no-new-privileges:true"]`, `pids_limit: 128`, non-root `UID:GID`, and `tmpfs: /tmp:size=512m,noexec,nosuid,nodev,mode=1777`.
   - Contains **zero** HTTP, database, cloud, UI, MCP, or LLM packages (`astrav[science]` only), statically enforced by `import-linter` and verified in CI (`plane-b-isolation`).
   - Runs static AST inspection (`astrav.guardrails.ast_guard`) blocking `random`, `numpy.random`, `socket`, `urllib`, `requests`, `subprocess`, and bare `except` fallbacks.
   - Only deterministic Tier-2.5 `ProvenanceNumberLock` can mint a `VerifiedRefereeHandoff` accepted by the Tier-3 Referee.

2. **Plane A Network & Cost Controls (`app-runtime`):**
   - Pins `pydantic-ai-slim>=2.80.0,<3.0` (includes remediation for `CVE-2026-149781`).
   - Enforces hard per-turn `UsageLimits` paired with synchronous `CostLedger` daily USD circuit breakers.
   - Protects the append-only `trial_ledger` SHA-256 hash chain with database `BEFORE UPDATE` and `BEFORE DELETE` triggers verified on startup.

3. **Loopback-Locked External Surfaces (`astrav ui` & `astrav-mcp`):**
   - All local ports in `compose.yaml` and `docker/compose.scale.yaml` bind strictly to `127.0.0.1` (never `0.0.0.0` on the host).
   - `astrav-mcp` defaults to `stdio` transport. In `http` mode, it refuses any non-loopback `--host` unless **both** `--allow-remote` and a non-empty `ASTRAV_MCP_BEARER_TOKEN` environment variable are supplied.
   - `astrav-mcp --offline-only` strips all `network_required=True` tools and sets `ASTROPY_ALLOW_INTERNET=False`.

4. **Secret Hygiene:**
   - Credentials live exclusively in a local, gitignored `.env` file (`chmod 600 .env`).
   - Never commit real API keys, archive passwords, or bearer tokens to Git history, fixtures, or issue reports.

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

1. Use **GitHub Private Vulnerability Reporting** (`Security` -> `Report a vulnerability` in the repository tab) to submit a confidential advisory.
2. Include affected component paths, reproduction steps, and impact assessment (sandbox escape, Plane B network egress, `TrialLedger` tamper bypass, or `astrav-mcp` auth bypass).
3. Maintainers acknowledge reports within **72 hours** and coordinate remediation and disclosure before public release.
