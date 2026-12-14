"""Single composition root wiring storage, state, rate leases, sandbox, and cost ledger."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from astrav.core.ports import ArtifactStore, RateLimitLease, SandboxRunner, StateStore
from astrav.core.settings import AstraSettings
from astrav.sandbox.runners import (
    ApptainerHpcSandboxRunner,
    DockerAirgapSandboxRunner,
    LocalVenvSandboxRunner,
)
from astrav.stores.artifacts import FsspecS3ArtifactStore, LocalArtifactStore
from astrav.stores.ledgers import (
    CostLedger,
    CostLedgerProtocol,
    InMemoryCostLedger,
    PostgresCostLedger,
)
from astrav.stores.state_postgres import PostgresRateLimitLease, PostgresStateStore
from astrav.stores.state_slurm import SlurmShardStateStore
from astrav.stores.state_sqlite import InProcessRateLimitLease, SqliteStateStore
from astrav.surveys.client import SurveyClient


@dataclass(slots=True)
class PipelineRuntime:
    """Assembled Plane A/B infrastructure wired from a single ``AstraSettings`` profile."""

    settings: AstraSettings
    run_id: str
    artifact_store: ArtifactStore
    state_store: StateStore
    rate_limit_lease: RateLimitLease
    survey_client: SurveyClient
    sandbox_runner: SandboxRunner
    cost_ledger: CostLedgerProtocol

    def _close_state_store(self) -> None:
        close_fn = getattr(self.state_store, "close", None)
        if callable(close_fn):
            close_fn()

    async def aclose(self) -> None:
        """Close pooled ``SurveyClient`` transport and stateful backend handles."""
        try:
            aclose_fn = getattr(self.survey_client, "aclose", None)
            if callable(aclose_fn):
                res = aclose_fn()
                if asyncio.iscoroutine(res):
                    await res
        finally:
            self._close_state_store()

    def close(self) -> None:
        """Close any stateful backend handles and idle ``SurveyClient`` transport."""
        try:
            aclose_fn = getattr(self.survey_client, "aclose", None)
            if callable(aclose_fn):
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    with contextlib.suppress(RuntimeError):
                        asyncio.run(self.survey_client.aclose())
        finally:
            self._close_state_store()

    def __enter__(self) -> PipelineRuntime:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    async def __aenter__(self) -> PipelineRuntime:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()


def _build_artifact_store(settings: AstraSettings) -> ArtifactStore:
    uri = settings.storage.artifact_uri
    if uri.startswith("s3://"):
        return FsspecS3ArtifactStore(uri)
    return LocalArtifactStore(uri)


def _build_sandbox_runner(
    settings: AstraSettings,
    *,
    sif_path: Path | None = None,
) -> SandboxRunner:
    match settings.compute.sandbox_backend:
        case "local_venv":
            return LocalVenvSandboxRunner()
        case "docker_airgap":
            return DockerAirgapSandboxRunner(image=settings.compute.sandbox_image)
        case "apptainer_hpc":
            return ApptainerHpcSandboxRunner(sif_path or Path(settings.compute.sandbox_image))


MAX_GAIA_CONCURRENT_SLOTS = 3
DEFAULT_CONSERVATIVE_HOST_SLOTS = 4
DEFAULT_CONSERVATIVE_HOST_RATE_PER_S = 4.0

CONSERVATIVE_HOST_LIMITS: dict[str, tuple[int, float]] = {
    "gea.esac.esa.int": (MAX_GAIA_CONCURRENT_SLOTS, 2.0),
    "irsa.ipac.caltech.edu": (4, 4.0),
    "ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca": (3, 2.5),
    "casda.csiro.au": (3, 2.5),
    "www.legacysurvey.org": (2, 1.5),
    "alasky.cds.unistra.fr": (3, 3.0),
    "simbad.cds.unistra.fr": (3, 3.0),
    "simbad.harvard.edu": (3, 3.0),
    "lofar-surveys.org": (2, 2.0),
}


def _build_local_rate_lease(settings: AstraSettings) -> InProcessRateLimitLease:
    gaia_slots = min(max(1, settings.surveys.gaia_max_concurrent_jobs), MAX_GAIA_CONCURRENT_SLOTS)
    host_limits = dict(CONSERVATIVE_HOST_LIMITS)
    host_limits["gea.esac.esa.int"] = (gaia_slots, 2.0)
    return InProcessRateLimitLease(
        host_limits=host_limits,
        default_slots=DEFAULT_CONSERVATIVE_HOST_SLOTS,
        default_rate_per_s=DEFAULT_CONSERVATIVE_HOST_RATE_PER_S,
    )


def build_survey_client(
    settings: AstraSettings,
    *,
    rate_limit_lease: RateLimitLease | None = None,
) -> SurveyClient:
    """Construct a settings-backed ``SurveyClient`` honoring cache, retry, and lease settings."""
    lease = rate_limit_lease or _build_local_rate_lease(settings)
    return SurveyClient(
        rate_limit_lease=lease,
        cache_dir=settings.storage.cache_dir,
        cache_max_bytes=int(settings.storage.cache_max_gb * (1024**3)),
        timeout_s=settings.surveys.timeout_s,
        max_retries=settings.surveys.max_retries,
        max_concurrent_jobs_per_host=DEFAULT_CONSERVATIVE_HOST_SLOTS,
    )


def build_runtime(
    settings: AstraSettings,
    *,
    run_id: str = "run_local",
    shard_manifest: Path | None = None,
    sif_path: Path | None = None,
    initialize_store: bool = True,
) -> PipelineRuntime:
    """Composition root selecting SQLite/Postgres/SLURM, Local/S3, and Sandbox backends."""
    artifact_store = _build_artifact_store(settings)
    sandbox_runner = _build_sandbox_runner(settings, sif_path=sif_path)

    state_store: StateStore
    lease: RateLimitLease
    cost_ledger: CostLedgerProtocol

    match settings.storage.state_backend:
        case "sqlite":
            sqlite_store = SqliteStateStore(
                settings.storage.sqlite_path,
                run_id=run_id,
                artifact_store=artifact_store,
            )
            if initialize_store:
                sqlite_store.initialize()
            state_store = sqlite_store
            lease = _build_local_rate_lease(settings)
            cost_ledger = CostLedger(
                sqlite_store.connection,
                daily_budget_usd=settings.agents.daily_budget_usd,
            )
        case "postgres":
            db_url = settings.storage.database_url
            if not db_url:
                msg = "storage.database_url is required when storage.state_backend == 'postgres'"
                raise ValueError(msg)
            pg_store = PostgresStateStore(db_url, run_id=run_id, artifact_store=artifact_store)
            if initialize_store:
                pg_store.initialize()
            state_store = pg_store
            lease = PostgresRateLimitLease(db_url)
            cost_ledger = PostgresCostLedger(
                db_url,
                daily_budget_usd=settings.agents.daily_budget_usd,
            )
        case "slurm":
            manifest_path = shard_manifest or Path("./runs/shard_manifest.json")
            slurm_store = SlurmShardStateStore(
                manifest_path,
                run_id=run_id,
                artifact_store=artifact_store,
            )
            if initialize_store:
                slurm_store.initialize()
            state_store = slurm_store
            lease = _build_local_rate_lease(settings)
            cost_ledger = InMemoryCostLedger(daily_budget_usd=settings.agents.daily_budget_usd)

    survey_client = build_survey_client(settings, rate_limit_lease=lease)
    runtime = PipelineRuntime(
        settings=settings,
        run_id=run_id,
        artifact_store=artifact_store,
        state_store=state_store,
        rate_limit_lease=lease,
        survey_client=survey_client,
        sandbox_runner=sandbox_runner,
        cost_ledger=cost_ledger,
    )
    return runtime


def register_run_if_supported(
    runtime: PipelineRuntime,
    *,
    config_sha256: str,
    status: str = "RUNNING",
) -> None:
    """Record run provenance with the real ``sandbox_runner.container_digest()`` when supported."""
    reg: Any = getattr(runtime.state_store, "register_run", None)
    if callable(reg):
        reg(
            runtime.run_id,
            config_sha256=config_sha256,
            plane_b_container_digest=runtime.sandbox_runner.container_digest(),
            status=status,
        )
