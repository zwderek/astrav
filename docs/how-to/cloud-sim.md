# Cloud Parity Simulator (PostgreSQL 17 & RustFS)

ASTRA-V runs local multi-worker Cloud parity tests using `docker/compose.scale.yaml` without always-on daemon bloat.

> **16 GB RAM Host Rule:** Run at most **one** scale profile (`obs` or `cloud-sim`) at a time on a 16 GB RAM host with Docker Desktop (`memory=6GB`), and stop the `ui` profile first.

## 1. Launch PostgreSQL 17 + RustFS (`--profile cloud-sim`)

```bash
just cloud-sim-up
```

This starts two loopback-locked containers:

- **PostgreSQL 17 (`postgres:17.2-alpine`, `512m`):** Bound to `127.0.0.1:5432` for testing `PostgresStateStore` (`FOR UPDATE SKIP LOCKED` atomic lease reclamation), `PostgresRateLimitLease` (`archive_leases` table), and `trial_ledger` append-only triggers.
- **RustFS (`rustfs/rustfs:1.0.7`, `256m`, Apache-2.0):** Bound to `127.0.0.1:9000` (S3 API) and `127.0.0.1:9001` (Web Console) for testing `s3://` artifact URIs via `fsspec`/`s3fs`.

Configure `.env` (`chmod 600 .env`) using the nested `AstraSettings` variables:

```ini
ASTRAV_PROFILE=cloud_postgres
ASTRAV_STORAGE__DATABASE_URL=postgresql://astrav:astrav-local-sim@127.0.0.1:5432/astrav
ASTRAV_STORAGE__ARTIFACT_URI=s3://astrav-runs
AWS_ENDPOINT_URL=http://127.0.0.1:9000
```

## 2. Optional OpenTelemetry Phoenix Inspector (`--profile obs`)

Default local observability uses **0 MB extra daemon RAM** (`astrav.db` + `traces.jsonl` + `astrav inspect`). To inspect spans visually in Arize Phoenix (`arizephoenix/phoenix:version-15.10.0`, ELv2, `1024m`):

```bash
just obs-up
```

Phoenix listens strictly on `127.0.0.1:6006` (Web UI) and `127.0.0.1:4317` (OTLP gRPC).
