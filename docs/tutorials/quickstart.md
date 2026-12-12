# Quickstart (WSL2 & Air-Gapped Sandbox)

This tutorial verifies a local ASTRA-V checkout on Linux, macOS, or Windows 11 with WSL2 Ubuntu 24.04 (`ext4`).

## 1. Sync Locked Dependencies

Clone the repository onto a native Linux filesystem (for example `~/astrav` inside WSL2 Ubuntu `ext4`, never `/mnt/c/`):

```bash
git clone https://github.com/astrav-org/astrav.git ~/astrav
cd ~/astrav
uv sync --frozen --extra local --extra agents --extra ui --extra mcp --group dev
```

## 2. Run Offline Verification Gates (`$0` API Cost)

```bash
# Lint, format, static types (src + tests), and 5 Two-Plane import-linter contracts
just check

# Fast offline unit and typed FunctionModel/respx contract tests
just test

# Deterministic offline pipeline evaluation on the 3-star smoke fixture
just eval-det
```

## 3. Build and Run the Air-Gapped Plane B Docker Sandbox

```bash
just sandbox-build
just sandbox-run ./tests/fixtures/artifacts/smoke_3star ./runs/sandbox_out
```

Inspect `./runs/sandbox_out/metrics.json` and verify checksums:

```bash
(cd ./runs/sandbox_out && sha256sum -c SHA256SUMS)
```

## 4. Inspect Runs and Launch the Read-Only Review UI

```bash
uv run astrav verify
just ui
```

The Marimo Tier-4 review workbench binds strictly to `http://127.0.0.1:2718`, mounts `./runs:/runs:ro`, and opens archived SQLite databases via `?mode=ro&immutable=1`.
