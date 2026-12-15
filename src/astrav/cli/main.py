"""Typer + Rich CLI for Project ASTRA-V (``astrav``)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import sys
from importlib import resources
from pathlib import Path
from typing import Annotated, Literal, cast

import typer
import yaml
from rich.console import Console

from astrav.core.plugins import SURVEY_ENTRY_POINT_GROUP, load_plugins
from astrav.core.schemas import (
    CandidateRecord,
    EvidencePacket,
    JobStatus,
    SelectionManifest,
    TurnUsage,
)
from astrav.core.settings import VALID_PROFILES, AstraSettings, ProfileName
from astrav.pipeline.calibration import (
    extract_calibration_samples,
    fit_calibration_reference,
    load_calibration_reference,
    save_calibration_reference,
)
from astrav.pipeline.harvest import DEFAULT_HARVEST_CONCURRENCY, harvest_batch
from astrav.pipeline.orchestrator import CandidatePipeline
from astrav.pipeline.runtime import build_runtime, build_survey_client, register_run_if_supported
from astrav.pipeline.staging import (
    DEFAULT_MAX_SUB_SOURCE_FAILURE_RATE,
    check_sub_source_health,
    execute_plane_b_batch,
    stage_plane_b_batch,
)
from astrav.pipeline.stubs import NullDeterministicRunner
from astrav.sources.coldcase import ColdCaseTableSource
from astrav.stores.artifacts import LocalArtifactStore
from astrav.stores.ledgers import TrialLedger
from astrav.stores.migrator import verify_sqlite_trial_ledger_triggers
from astrav.stores.state_sqlite import SqliteStateStore
from astrav.surveys.moc_router import MocSurveyRouter

app = typer.Typer(
    name="astrav",
    help="ASTRA-V: Deterministic-first AI-agentic archival forensic discovery engine.",
    no_args_is_help=True,
)
cache_app = typer.Typer(help="Manage bounded local survey LRU cache.")
app.add_typer(cache_app, name="cache")
console = Console()


SandboxBackendName = Literal["local_venv", "docker_airgap", "apptainer_hpc"]
VALID_SANDBOX_BACKENDS: frozenset[str] = frozenset({"local_venv", "docker_airgap", "apptainer_hpc"})


def _load_settings(
    profile: str | None,
    *,
    sandbox_backend: str | None = None,
) -> AstraSettings:
    if profile is None:
        settings = AstraSettings()
    else:
        if profile not in VALID_PROFILES:
            msg = f"Unknown profile {profile!r}; expected one of {sorted(VALID_PROFILES)}."
            raise typer.BadParameter(msg)
        settings = AstraSettings(profile=cast(ProfileName, profile))
    if sandbox_backend is not None:
        if sandbox_backend not in VALID_SANDBOX_BACKENDS:
            msg = (
                f"Unknown sandbox backend {sandbox_backend!r}; "
                f"expected one of {sorted(VALID_SANDBOX_BACKENDS)}."
            )
            raise typer.BadParameter(msg)
        settings.compute.sandbox_backend = cast(SandboxBackendName, sandbox_backend)
    return settings


def _load_candidates_from_table(table: Path, run_id: str) -> list[CandidateRecord]:
    if not table.is_file():
        msg = f"Candidate table or manifest not found: {table}"
        raise typer.BadParameter(msg)
    suffix = table.suffix.lower()
    if suffix in (".yaml", ".yml"):
        raw = yaml.safe_load(table.read_text(encoding="utf-8"))
        manifest = SelectionManifest.model_validate(raw)
        raw_table = manifest.cuts.get("table_path")
        if not raw_table:
            msg = f"SelectionManifest {table} does not define cuts.table_path."
            raise typer.BadParameter(msg)
        resolved_table = Path(str(raw_table))
        if not resolved_table.is_file():
            rel_candidate = table.parent / resolved_table
            if rel_candidate.is_file():
                resolved_table = rel_candidate
        expected_sha = str(manifest.locked_sha256 or manifest.cuts.get("table_sha256") or "")
        if expected_sha:
            actual_sha = hashlib.sha256(resolved_table.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                msg = (
                    f"Locked table SHA-256 mismatch for {resolved_table}: "
                    f"expected {expected_sha}, got {actual_sha}."
                )
                raise typer.BadParameter(msg)
        return list(ColdCaseTableSource(resolved_table).iter_candidates(manifest))

    manifest = SelectionManifest(manifest_id=run_id, cuts={"table_path": str(table)})
    return list(ColdCaseTableSource(table).iter_candidates(manifest))


def _config_sha256(settings: AstraSettings) -> str:
    payload = json.dumps(settings.model_dump(mode="json"), allow_nan=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@app.command()
def harvest(
    table: Annotated[
        Path,
        typer.Option("--table", help="Path to CSV/JSON/Parquet candidate table or YAML manifest."),
    ],
    run_id: Annotated[str, typer.Option("--run-id", help="Run identifier.")] = "run_local",
    max_concurrency: Annotated[
        int,
        typer.Option(
            "--max-concurrency",
            min=1,
            max=64,
            help="Maximum concurrent candidates harvested in parallel.",
        ),
    ] = DEFAULT_HARVEST_CONCURRENCY,
    moc_dir: Annotated[
        Path,
        typer.Option("--moc-dir", help="Directory containing cached survey FITS MOCs."),
    ] = Path("./data/mocs"),
    enforce_health_gate: Annotated[
        bool,
        typer.Option(
            "--enforce-health-gate/--no-enforce-health-gate",
            help="Abort if any enabled sub-source exceeds 20% error/timeout rate.",
        ),
    ] = True,
    profile: Annotated[
        str | None,
        typer.Option("--profile", help="Runtime profile override."),
    ] = None,
) -> None:
    """Plane A feeder: harvest archival survey payloads and mark jobs READY_PLANE_B."""
    settings = _load_settings(profile)
    runtime = build_runtime(settings, run_id=run_id)
    register_run_if_supported(runtime, config_sha256=_config_sha256(settings))
    candidates = _load_candidates_from_table(table, run_id)
    plugins = list(load_plugins(SURVEY_ENTRY_POINT_GROUP).values())
    router = MocSurveyRouter.with_default_surveys(moc_dir=moc_dir)
    try:

        async def _run_harvest() -> dict[str, list]:
            return await harvest_batch(
                run_id=run_id,
                candidates=candidates,
                plugins=plugins,
                survey_client=runtime.survey_client,
                artifact_store=runtime.artifact_store,
                state_store=runtime.state_store,
                router=router,
                max_concurrency=max_concurrency,
                close_client=True,
            )

        harvested = asyncio.run(_run_harvest())
        if harvested and enforce_health_gate:
            check_sub_source_health(
                [payload for payloads in harvested.values() for payload in payloads],
                max_failure_rate=DEFAULT_MAX_SUB_SOURCE_FAILURE_RATE,
                raise_on_failure=True,
            )
    finally:
        runtime.close()
    console.print(f"[green]Harvested {len(candidates)} candidate(s) for run {run_id}.[/green]")


@app.command()
def analyze(
    run_id: Annotated[str, typer.Option("--run-id", help="Run identifier.")] = "run_local",
    plane_b_only: Annotated[
        bool,
        typer.Option(
            "--plane-b-only/--live-agents",
            help="Use zero-LLM NullDeterministicRunner (default) or live PydanticAIAgentRunner.",
        ),
    ] = True,
    worker_id: Annotated[
        str, typer.Option("--worker-id", help="Worker identifier.")
    ] = "local-worker-0",
    sandbox_backend: Annotated[
        str | None,
        typer.Option(
            "--sandbox-backend",
            help="Plane B sandbox backend override (docker_airgap, local_venv, apptainer_hpc).",
        ),
    ] = None,
    calibration_ref: Annotated[
        Path | None,
        typer.Option(
            "--calibration-ref",
            help="Optional frozen CalibrationReference JSON enabling calibrated Plane B mode.",
        ),
    ] = None,
    enforce_health_gate: Annotated[
        bool,
        typer.Option(
            "--enforce-health-gate/--no-enforce-health-gate",
            help="Abort staging if any enabled sub-source exceeds 20% error/timeout rate.",
        ),
    ] = True,
    profile: Annotated[
        str | None,
        typer.Option("--profile", help="Runtime profile override."),
    ] = None,
) -> None:
    """Stage harvested inputs, execute Plane B sandbox batch, and run verified triage."""
    settings = _load_settings(profile, sandbox_backend=sandbox_backend)
    cfg_sha = _config_sha256(settings)
    loaded_cal_ref = (
        load_calibration_reference(calibration_ref) if calibration_ref is not None else None
    )
    runtime = build_runtime(settings, run_id=run_id)
    register_run_if_supported(runtime, config_sha256=cfg_sha)

    if plane_b_only:
        runner = NullDeterministicRunner()
    else:
        from astrav.agents.pydantic_runner import PydanticAIAgentRunner
        from astrav.pipeline.registry import build_tool_registry

        def _record_usage(cand_id: str, stage: str, attempt: int, usage: TurnUsage) -> None:
            runtime.cost_ledger.record_and_check(
                run_id=run_id,
                candidate_id=cand_id,
                stage=stage,
                attempt=attempt,
                usage=usage,
            )

        runner = PydanticAIAgentRunner(
            settings=settings.agents,
            tool_specs=build_tool_registry(
                offline_only=False,
                survey_client=runtime.survey_client,
                settings=settings,
            ),
            usage_callback=_record_usage,
        )

    processed = 0
    try:
        claimed: list[CandidateRecord] = []
        while True:
            cand = runtime.state_store.claim_next_candidate(run_id, worker_id=worker_id)
            if cand is None:
                break
            claimed.append(cand)

        if claimed:
            runs_root = (
                runtime.artifact_store.root
                if isinstance(runtime.artifact_store, LocalArtifactStore)
                else Path("./runs").resolve()
            )
            batch_req = stage_plane_b_batch(
                run_id=run_id,
                candidates=claimed,
                artifact_store=runtime.artifact_store,
                input_dir=runs_root / run_id / "sandbox_in",
                output_dir=runs_root / run_id / "sandbox_out",
                calibration_ref=loaded_cal_ref,
                enforce_health_gate=enforce_health_gate,
            )
            packet_by_id, _ = execute_plane_b_batch(
                batch_req,
                runtime.sandbox_runner,
                artifact_store=runtime.artifact_store,
            )

            def _physics_for(
                cand: CandidateRecord,
                lookup: dict[str, EvidencePacket] = packet_by_id,
            ) -> EvidencePacket:
                return lookup[cand.candidate_id]

            pipeline = CandidatePipeline(
                store=runtime.state_store,
                runner=runner,
                ledger=runtime.cost_ledger,
                physics_fn=_physics_for,
                max_referee_loops=settings.agents.max_referee_loops,
            )

            async def _run_claimed() -> int:
                try:
                    count = 0
                    for cand in claimed:
                        verdict = await pipeline.run(cand)
                        runtime.state_store.update_status(
                            run_id,
                            cand.candidate_id,
                            JobStatus.COMPLETED,
                            verdict.stage_completed,
                            artifact_manifest_sha256=verdict.artifact_manifest_sha256,
                        )
                        count += 1
                    return count
                finally:
                    await runtime.survey_client.aclose()

            processed = asyncio.run(_run_claimed())
            register_run_if_supported(runtime, config_sha256=cfg_sha, status="COMPLETED")
    finally:
        runtime.close()
    console.print(f"[green]Analyzed {processed} candidate(s) for run {run_id}.[/green]")


@app.command()
def run(
    table: Annotated[
        Path,
        typer.Option("--table", help="Path to CSV/JSON/Parquet candidate table or YAML manifest."),
    ],
    run_id: Annotated[str, typer.Option("--run-id", help="Run identifier.")] = "run_local",
    plane_b_only: Annotated[
        bool,
        typer.Option(
            "--plane-b-only/--live-agents",
            help="Use zero-LLM NullDeterministicRunner (default) or live PydanticAIAgentRunner.",
        ),
    ] = True,
    max_concurrency: Annotated[
        int,
        typer.Option(
            "--max-concurrency",
            min=1,
            max=64,
            help="Maximum concurrent candidates harvested in parallel.",
        ),
    ] = DEFAULT_HARVEST_CONCURRENCY,
    moc_dir: Annotated[
        Path,
        typer.Option("--moc-dir", help="Directory containing cached survey FITS MOCs."),
    ] = Path("./data/mocs"),
    sandbox_backend: Annotated[
        str | None,
        typer.Option(
            "--sandbox-backend",
            help="Plane B sandbox backend override (docker_airgap, local_venv, apptainer_hpc).",
        ),
    ] = None,
    calibration_ref: Annotated[
        Path | None,
        typer.Option(
            "--calibration-ref",
            help="Optional frozen CalibrationReference JSON enabling calibrated Plane B mode.",
        ),
    ] = None,
    enforce_health_gate: Annotated[
        bool,
        typer.Option(
            "--enforce-health-gate/--no-enforce-health-gate",
            help="Abort if any enabled sub-source exceeds 20% error/timeout rate.",
        ),
    ] = True,
    profile: Annotated[
        str | None,
        typer.Option("--profile", help="Runtime profile override."),
    ] = None,
) -> None:
    """Sequential solo-dev command executing ``harvest`` followed by ``analyze``."""
    harvest(
        table=table,
        run_id=run_id,
        max_concurrency=max_concurrency,
        moc_dir=moc_dir,
        enforce_health_gate=enforce_health_gate,
        profile=profile,
    )
    analyze(
        run_id=run_id,
        plane_b_only=plane_b_only,
        worker_id="local-run",
        sandbox_backend=sandbox_backend,
        calibration_ref=calibration_ref,
        enforce_health_gate=enforce_health_gate,
        profile=profile,
    )


@app.command()
def calibrate(
    table: Annotated[
        Path,
        typer.Option("--table", help="Path to control candidate table (CSV/JSON/Parquet)."),
    ],
    run_id: Annotated[str, typer.Option("--run-id", help="Harvested control run identifier.")],
    output: Annotated[
        Path,
        typer.Option("--output", help="Destination path for frozen calibration JSON."),
    ] = Path("./runs/calibration_frozen.json"),
    split: Annotated[
        str | None,
        typer.Option("--split", help="Control split filter (default 'calibrate')."),
    ] = "calibrate",
    cohort_id: Annotated[
        str,
        typer.Option("--cohort-id", help="Cohort identifier recorded in calibration JSON."),
    ] = "control_calibrate",
    profile: Annotated[
        str | None,
        typer.Option("--profile", help="Runtime profile override."),
    ] = None,
) -> None:
    """Fit and freeze empirical calibration reference strictly from a harvested control split."""
    settings = _load_settings(profile)
    runtime = build_runtime(settings, run_id=run_id)
    try:
        all_candidates = _load_candidates_from_table(table, run_id)
        if split:
            norm_split = split.strip().lower()
            selected = [
                c
                for c in all_candidates
                if str(c.metadata.get("split", "")).strip().lower() == norm_split
            ]
        else:
            selected = all_candidates
        if not selected:
            msg = f"No control candidates matched split={split!r} in {table}."
            raise typer.BadParameter(msg)

        runs_root = (
            runtime.artifact_store.root
            if isinstance(runtime.artifact_store, LocalArtifactStore)
            else Path("./runs").resolve()
        )
        stage_in_dir = runs_root / run_id / "calibration_stage_in"
        stage_out_dir = runs_root / run_id / "calibration_stage_out"
        stage_plane_b_batch(
            run_id=run_id,
            candidates=selected,
            artifact_store=runtime.artifact_store,
            input_dir=stage_in_dir,
            output_dir=stage_out_dir,
            enforce_health_gate=True,
        )
        samples = extract_calibration_samples(
            selected,
            runtime.artifact_store,
            run_id,
            staged_input_dir=stage_in_dir,
        )
        frozen_ref = fit_calibration_reference(
            samples,
            cohort_id=cohort_id,
            expected_split=split,
        )
        saved_path = save_calibration_reference(frozen_ref, output)
    finally:
        runtime.close()
    console.print(
        f"[green]Frozen calibration ({len(selected)} controls) written to {saved_path}.[/green]"
    )


@app.command("eval")
def eval_cmd(
    deterministic: Annotated[
        bool,
        typer.Option(
            "--deterministic/--live",
            help="Run offline deterministic Plane B + Tier-2.5 gate suite ($0).",
        ),
    ] = True,
    fixtures_dir: Annotated[
        Path,
        typer.Option(
            "--fixtures-dir",
            help="Root directory containing offline Torture Suite batch fixtures.",
        ),
    ] = Path("tests/fixtures/artifacts"),
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Directory for gate_report.json and eval artifacts.",
        ),
    ] = Path("./runs/eval_deterministic"),
) -> None:
    """Run Scientific Charter Gate evaluation suite."""
    if not deterministic:
        console.print(
            "[yellow]Live calibration eval requires explicit API keys and manual run.[/yellow]"
        )
        raise typer.Exit(code=2)
    from astrav.evals.harness import run_deterministic_eval

    summary = run_deterministic_eval(fixtures_dir=fixtures_dir, output_dir=output_dir)
    passed = bool(summary["gate_report"]["passed"])
    console.print(json.dumps(summary, allow_nan=False, indent=2))
    if not passed:
        raise typer.Exit(code=1)


@app.command("inspect")
def inspect_cmd(
    db_path: Annotated[Path, typer.Option("--db", help="Path to astrav.db.")] = Path(
        "./runs/astrav.db"
    ),
    traces_path: Annotated[
        Path | None,
        typer.Option("--traces", help="Optional path to runs/<run_id>/traces.jsonl."),
    ] = None,
    immutable: Annotated[
        bool, typer.Option("--immutable", help="Open SQLite with immutable=1.")
    ] = False,
) -> None:
    """Zero-daemon Rich inspector over ``astrav.db`` and ``traces.jsonl``."""
    from astrav.cli.inspect import render_run_inspection

    render_run_inspection(db_path, traces_path=traces_path, immutable=immutable, console=console)


@app.command()
def ui(
    host: Annotated[
        str, typer.Option("--host", help="Loopback bind host (default 127.0.0.1).")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Marimo UI port (default 2718).")] = 2718,
) -> None:
    """Launch the Tier-4 read-only Marimo review workbench on loopback."""
    app_resource = resources.files("astrav").joinpath("ui", "review_app.py")
    cmd = [
        sys.executable,
        "-m",
        "marimo",
        "run",
        str(app_resource),
        "--host",
        host,
        "--port",
        str(port),
    ]
    raise typer.Exit(code=subprocess.call(cmd))


@app.command()
def verify(
    db_path: Annotated[Path, typer.Option("--db", help="Path to astrav.db.")] = Path(
        "./runs/astrav.db"
    ),
) -> None:
    """Verify SQLite ``trial_ledger`` append-only triggers and SHA-256 hash chain."""
    store = SqliteStateStore(db_path)
    store.initialize()
    try:
        verify_sqlite_trial_ledger_triggers(store.connection)
        valid, count = TrialLedger(store.connection).verify_chain()
    finally:
        store.close()
    if not valid:
        console.print(f"[red]TrialLedger SHA-256 chain CORRUPT ({count} rows).[/red]")
        raise typer.Exit(code=1)
    console.print(f"[green]Verified trial_ledger triggers and hash chain ({count} rows).[/green]")


@cache_app.command("prune")
def cache_prune(
    cache_dir: Annotated[
        Path,
        typer.Option("--cache-dir", help="Local survey cache directory."),
    ] = Path("./data/cache"),
    max_gb: Annotated[
        float,
        typer.Option("--max-gb", min=0.0, help="Maximum cache size in GiB."),
    ] = 25.0,
) -> None:
    """Evict oldest cached survey responses to stay under ``--max-gb``."""
    settings = AstraSettings()
    settings.storage.cache_dir = str(cache_dir)
    settings.storage.cache_max_gb = max(max_gb, 1e-9)
    client = build_survey_client(settings)
    removed = client.prune_cache(max_bytes=int(max_gb * (1024**3)))
    console.print(f"[green]Pruned {removed} cached file(s) under {cache_dir}.[/green]")


@cache_app.command("stats")
def cache_stats(
    cache_dir: Annotated[
        Path,
        typer.Option("--cache-dir", help="Local survey cache directory."),
    ] = Path("./data/cache"),
) -> None:
    """Show file count and byte size of the local survey cache."""
    files = [p for p in cache_dir.rglob("*") if p.is_file()] if cache_dir.exists() else []
    total_bytes = sum(p.stat().st_size for p in files)
    console.print(f"Cache {cache_dir}: {len(files)} file(s), {total_bytes} bytes")


if __name__ == "__main__":
    app()
