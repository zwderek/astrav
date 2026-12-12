# justfile — Unified WSL2 Native + Docker Ergonomics for Project ASTRA-V
export HOST_UID := `id -u`
export HOST_GID := `id -g`

# Run fast local lint, format, type, and Two-Plane architecture checks
check:
    uv run ruff check src tests
    uv run ruff format --check src tests
    uv run ty check src tests
    uv run lint-imports

# Run fast offline unit and behavioral contract tests ($0 API cost)
test:
    ALLOW_MODEL_REQUESTS=False uv run pytest -m "unit or contract"

# Run deterministic offline fixture evaluation through Tiers 0-2.5 ($0 API cost)
eval-det:
    ALLOW_MODEL_REQUESTS=False uv run astrav eval --deterministic

# Pre-create bind-mount directories as host UID:GID before invoking Docker
_prep-dirs:
    mkdir -p data runs/sandbox_in runs/sandbox_out runs/human_decisions manifests

# Build air-gapped Plane B science sandbox container image
sandbox-build:
    docker compose build sandbox

# Execute amortized Plane B batch verification inside air-gapped sandbox
sandbox-run in_dir="./runs/sandbox_in" out_dir="./runs/sandbox_out" manifest="batch.json": _prep-dirs
    mkdir -p "{{out_dir}}"
    SANDBOX_IN_DIR="{{in_dir}}" SANDBOX_OUT_DIR="{{out_dir}}" docker compose run --rm sandbox run-batch "/inputs/{{manifest}}" /outputs

# Launch Tier-4 Marimo review workbench on 127.0.0.1:2718 with live watch
ui: _prep-dirs
    docker compose --profile ui watch

# Start opt-in OpenTelemetry Phoenix inspector (run at most one scale profile on 16 GB RAM)
obs-up:
    docker compose -f compose.yaml -f docker/compose.scale.yaml --profile obs up -d

# Start opt-in PostgreSQL 17 + RustFS cloud-parity simulator
cloud-sim-up:
    docker compose -f compose.yaml -f docker/compose.scale.yaml --profile cloud-sim up -d
