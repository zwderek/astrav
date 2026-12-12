"""Deterministic offline evaluation harness (``astrav eval --deterministic``)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any

from astrav.core.schemas import CandidateRecord, EvidencePacket, SandboxBatchRequest
from astrav.core.settings import AgentSettings, AstraSettings, ComputeSettings, StorageSettings
from astrav.evals.gates import EvalOutcome, FixtureCohort, evaluate_charter_gates
from astrav.pipeline.orchestrator import CandidatePipeline
from astrav.pipeline.runtime import build_runtime
from astrav.pipeline.staging import execute_plane_b_batch
from astrav.pipeline.stubs import NullDeterministicRunner


def _infer_cohort(cand: CandidateRecord) -> FixtureCohort:
    raw = str(cand.metadata.get("cohort", "null")).lower()
    if raw in ("mimic", "null", "anomaly", "hephaistos_bc", "hephaistos_de"):
        return raw  # type: ignore[return-value]
    return "null"


async def _run_deterministic_eval_async(
    fixtures_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    batch_files = sorted(fixtures_dir.rglob("batch.json"))
    eval_settings = AstraSettings(
        storage=StorageSettings(
            artifact_uri=f"file://{(output_dir / 'runs').resolve().as_posix()}",
            state_backend="sqlite",
            sqlite_path=str((output_dir / "runs" / "eval_deterministic.db").resolve()),
        ),
        compute=ComputeSettings(sandbox_backend="local_venv"),
        agents=AgentSettings(daily_budget_usd=Decimal("0.01")),
    )
    runtime = build_runtime(eval_settings, run_id="deterministic_eval")
    runner = NullDeterministicRunner()

    outcomes: list[EvalOutcome] = []
    batch_hashes: dict[str, str] = {}
    try:
        for idx, batch_path in enumerate(batch_files):
            raw_req = json.loads(batch_path.read_text(encoding="utf-8"))
            batch_out = output_dir / f"sandbox_batch_{idx}"
            req = SandboxBatchRequest.model_validate(
                {
                    **raw_req,
                    "input_dir": str((batch_path.parent / raw_req["input_dir"]).resolve()),
                    "output_dir": str(batch_out.resolve()),
                }
            )
            packet_by_id, metrics_sha = execute_plane_b_batch(req, runtime.sandbox_runner)
            batch_hashes[batch_path.parent.name] = metrics_sha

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
                max_referee_loops=1,
            )
            for cand in req.candidates:
                verdict = await pipeline.run(cand)
                outcomes.append(
                    EvalOutcome(
                        candidate_id=cand.candidate_id,
                        cohort=_infer_cohort(cand),
                        predicted_verdict=verdict.verdict,
                    )
                )
    finally:
        runtime.close()

    report = evaluate_charter_gates(outcomes)
    summary = {
        "mode": "deterministic",
        "batches_evaluated": len(batch_files),
        "batch_metrics_sha256": batch_hashes,
        "gate_report": asdict(report),
    }
    report_path = output_dir / "gate_report.json"
    report_path.write_text(
        json.dumps(summary, allow_nan=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def run_deterministic_eval(
    fixtures_dir: str | Path = "tests/fixtures/artifacts",
    output_dir: str | Path = "./runs/eval_deterministic",
) -> dict[str, Any]:
    """Run all offline fixture batches through Plane B + Tier-2.5 and write ``gate_report.json``."""
    return asyncio.run(_run_deterministic_eval_async(Path(fixtures_dir), Path(output_dir)))
