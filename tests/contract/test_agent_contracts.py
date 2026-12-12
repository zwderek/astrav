"""Six typed Pydantic AI ``FunctionModel`` behavioral contract tests ($0, <5s, offline)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pydantic_ai.models as pai_models
import pytest
from pydantic_ai import UnexpectedModelBehavior, UsageLimits
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from astrav.agents.pydantic_runner import PydanticAIAgentRunner
from astrav.core.schemas import (
    CandidateRecord,
    EvidencePacket,
    FetchStatus,
    PipelineStage,
    TurnUsage,
    VerdictCode,
)
from astrav.evals.gates import EvalOutcome, evaluate_charter_gates
from astrav.guardrails.provenance import ProvenanceLockError
from astrav.pipeline.orchestrator import CandidatePipeline
from astrav.stores.artifacts import LocalArtifactStore
from astrav.stores.ledgers import CostLedger, DailyBudgetExceededError
from astrav.stores.state_sqlite import SqliteStateStore

pai_models.ALLOW_MODEL_REQUESTS = False


def _output_model(payload_fn: Any) -> FunctionModel:
    """Wrap a Python factory returning dict args for the active structured output tool."""

    def _fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_name = info.output_tools[0].name
        args = payload_fn(messages, info)
        return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=args)])

    return FunctionModel(_fn)


def _make_store_and_ledger(
    tmp_path: Path,
    *,
    run_id: str,
    daily_budget_usd: Decimal = Decimal("10.00"),
) -> tuple[SqliteStateStore, CostLedger]:
    art = LocalArtifactStore(tmp_path / "runs")
    store = SqliteStateStore(tmp_path / "runs" / "astrav.db", run_id=run_id, artifact_store=art)
    store.initialize()
    store.connection.execute("PRAGMA synchronous = OFF")
    ledger = CostLedger(store.connection, daily_budget_usd=daily_budget_usd)
    return store, ledger


def _sample_packet(
    cand: CandidateRecord,
    *,
    run_id: str,
    survey_statuses: dict[str, FetchStatus] | None = None,
) -> EvidencePacket:
    return EvidencePacket(
        candidate=cand,
        run_id=run_id,
        survey_statuses=survey_statuses or {"gaia_dr4": FetchStatus.OK, "neowise": FetchStatus.OK},
        metrics={"delta_bic": 14.25, "w1_w2_color": 0.42},
        provenance_numbers={"delta_bic": 14.25, "w1_w2_color": 0.42},
        artifact_manifest_sha256="a" * 64,
    )


@pytest.mark.contract
@pytest.mark.asyncio
async def test_contract_1_mimic_reject_short_circuits_pipeline(tmp_path: Path) -> None:
    """Contract 1: Tier-2A mimic clearance short-circuits before Tier-2B or Tier-3."""
    cand = CandidateRecord(candidate_id="mimic_01", ra_deg=120.0, dec_deg=15.0)
    packet = _sample_packet(cand, run_id="c1")
    store, ledger = _make_store_and_ledger(tmp_path, run_id="c1")
    tier2b_called = False
    tier3_called = False

    def _t2a(_msgs: list[ModelMessage], _info: AgentInfo) -> dict[str, Any]:
        return {
            "candidate_id": cand.candidate_id,
            "is_cleared_known_mimic": True,
            "mimic_class": "hotdog_blend",
            "confidence": 0.99,
            "citations": ["falsifier:hotdog_blend_prior"],
            "rationale": "Cleared as HotDOG background AGN blend.",
        }

    def _fail_t2b(_msgs: list[ModelMessage], _info: AgentInfo) -> dict[str, Any]:
        nonlocal tier2b_called
        tier2b_called = True
        raise AssertionError("Tier-2B must not be called for a cleared mimic.")

    def _fail_t3(_msgs: list[ModelMessage], _info: AgentInfo) -> dict[str, Any]:
        nonlocal tier3_called
        tier3_called = True
        raise AssertionError("Tier-3 must not be called for a cleared mimic.")

    runner = PydanticAIAgentRunner(
        tier2a_model=_output_model(_t2a),
        tier2b_model=_output_model(_fail_t2b),
        tier3_model=_output_model(_fail_t3),
    )
    try:
        verdict = await CandidatePipeline(
            store=store,
            runner=runner,
            ledger=ledger,
            physics_fn=lambda _c: packet,
        ).run(cand)
    finally:
        store.close()

    assert verdict.verdict == VerdictCode.KNOWN_MIMIC
    assert verdict.stage_completed == PipelineStage.CLEARANCE
    assert tier2b_called is False
    assert tier3_called is False


@pytest.mark.contract
@pytest.mark.asyncio
async def test_contract_2_tier25_hallucinated_float_caught_before_tier3(tmp_path: Path) -> None:
    """Contract 2: Tier-2.5 ``ProvenanceNumberLock`` blocks hallucinated floats before Tier-3."""
    cand = CandidateRecord(candidate_id="halluc_01", ra_deg=140.0, dec_deg=-5.0)
    packet = _sample_packet(cand, run_id="c2")
    store, ledger = _make_store_and_ledger(tmp_path, run_id="c2")
    tier3_called = False

    runner = PydanticAIAgentRunner(
        tier2a_model=_output_model(
            lambda _m, _i: {
                "candidate_id": cand.candidate_id,
                "is_cleared_known_mimic": False,
                "confidence": 0.5,
                "citations": ["run:c2"],
                "rationale": "Requires forensic dossier.",
            }
        ),
        tier2b_model=_output_model(
            lambda _m, _i: {
                "candidate_id": cand.candidate_id,
                "attempt": 0,
                "summary": "Claimed synthetic excess with invented metric 99.99.",
                "hypotheses": ["Unverified infrared excess."],
                "claimed_numbers": [{"metric_key": "delta_bic", "value": 99.99}],
                "citations": ["run:c2"],
                "recommended_verdict": "ESCALATE_TIER4",
            }
        ),
        tier3_model=_output_model(
            lambda _m, _i: (_ for _ in ()).throw(
                AssertionError("Tier-3 must never run when Tier-2.5 rejects")
            )
        ),
    )

    try:
        with pytest.raises(ProvenanceLockError):
            await CandidatePipeline(
                store=store,
                runner=runner,
                ledger=ledger,
                physics_fn=lambda _c: packet,
            ).run(cand)
    finally:
        store.close()

    assert tier3_called is False


@pytest.mark.contract
@pytest.mark.asyncio
async def test_contract_3_needs_more_data_enforces_one_loop_cap(tmp_path: Path) -> None:
    """Contract 3: Persistent ``NEEDS_MORE_DATA`` terminates after at most 1 follow-up loop."""
    cand = CandidateRecord(candidate_id="loop_01", ra_deg=200.0, dec_deg=30.0)
    packet = _sample_packet(cand, run_id="c3")
    store, ledger = _make_store_and_ledger(tmp_path, run_id="c3")
    dossier_calls = 0
    referee_calls = 0

    def _t2b(_m: list[ModelMessage], _i: AgentInfo) -> dict[str, Any]:
        nonlocal dossier_calls
        attempt = dossier_calls
        dossier_calls += 1
        return {
            "candidate_id": cand.candidate_id,
            "attempt": attempt,
            "summary": "Verified delta BIC equals 14.25 with color 0.42.",
            "hypotheses": ["Needs bounded cutout confirmation."],
            "claimed_numbers": [{"metric_key": "delta_bic", "value": 14.25}],
            "citations": ["run:c3"],
            "recommended_verdict": "NEEDS_MORE_DATA",
        }

    def _t3(_m: list[ModelMessage], _i: AgentInfo) -> dict[str, Any]:
        nonlocal referee_calls
        attempt = referee_calls
        referee_calls += 1
        return {
            "candidate_id": cand.candidate_id,
            "attempt": attempt,
            "verdict": "NEEDS_MORE_DATA",
            "confidence": 0.4,
            "rationale": "Requesting bounded follow-up cutout.",
            "citations": ["run:c3"],
            "followup_request": {
                "reason": "Check blend neighbor within 15 arcsec",
                "requested_tools": ["bounded_cutout_fetch"],
                "radius_arcsec": 15.0,
            },
        }

    runner = PydanticAIAgentRunner(
        tier2a_model=_output_model(
            lambda _m, _i: {
                "candidate_id": cand.candidate_id,
                "is_cleared_known_mimic": False,
                "confidence": 0.5,
                "citations": ["run:c3"],
                "rationale": "Forward to Tier-2B.",
            }
        ),
        tier2b_model=_output_model(_t2b),
        tier3_model=_output_model(_t3),
    )

    try:
        verdict = await CandidatePipeline(
            store=store,
            runner=runner,
            ledger=ledger,
            physics_fn=lambda _c: packet,
            max_referee_loops=1,
        ).run(cand)
    finally:
        store.close()

    assert dossier_calls == 2
    assert referee_calls == 2
    assert verdict.stage_completed == PipelineStage.REFEREE
    assert verdict.verdict == VerdictCode.NEEDS_MORE_DATA


@pytest.mark.contract
@pytest.mark.asyncio
async def test_contract_4_usage_limit_exceeded_and_cost_ledger_breaker(tmp_path: Path) -> None:
    """Contract 4: Pydantic AI ``UsageLimitExceeded`` and ``CostLedger`` circuit breaker halt."""
    cand = CandidateRecord(candidate_id="budget_01", ra_deg=50.0, dec_deg=10.0)
    packet = _sample_packet(cand, run_id="c4")
    store, ledger = _make_store_and_ledger(tmp_path, run_id="c4", daily_budget_usd=Decimal("0.01"))

    # Part A: UsageLimits(request_limit=1) rejects when output validator forces a 2nd request.
    limit_runner = PydanticAIAgentRunner(
        tier2a_model=_output_model(
            lambda _m, _i: {
                "candidate_id": cand.candidate_id,
                "is_cleared_known_mimic": True,
                "confidence": 0.9,
                "citations": [],  # Triggers ModelRetry -> 2nd request exceeds request_limit=1
                "rationale": "Cleared without citation.",
            }
        ),
        usage_limits=UsageLimits(request_limit=1),
        output_retries=2,
    )
    with pytest.raises(UsageLimitExceeded):
        await limit_runner.run_tier2a_clearance(packet)

    # Part B: CostLedger daily USD breaker trips before pipeline invokes LLM stages.
    ledger.record(
        run_id="c4",
        candidate_id="prev_star",
        stage="tier3_referee",
        attempt=0,
        usage=TurnUsage(
            model_id="anthropic:claude-sonnet-4-6",
            input_tokens=500,
            output_tokens=500,
            cost_usd=Decimal("0.02"),
            cost_source="manual",
        ),
    )
    try:
        with pytest.raises(DailyBudgetExceededError):
            await CandidatePipeline(
                store=store,
                runner=limit_runner,
                ledger=ledger,
                physics_fn=lambda _c: packet,
            ).run(cand)
    finally:
        store.close()


@pytest.mark.contract
@pytest.mark.asyncio
async def test_contract_5_hephaistos_de_archivally_unresolvable(tmp_path: Path) -> None:
    """Contract 5: Hephaistos D/E target with unverified IR yields ``ARCHIVALLY_UNRESOLVABLE``."""
    cand = CandidateRecord(
        candidate_id="hephaistos_d",
        ra_deg=265.1,
        dec_deg=-28.4,
        metadata={"cohort": "hephaistos_de"},
    )
    packet = _sample_packet(
        cand,
        run_id="c5",
        survey_statuses={
            "gaia_dr4": FetchStatus.OK,
            "neowise": FetchStatus.TIMEOUT_UNVERIFIED,
        },
    )
    store, ledger = _make_store_and_ledger(tmp_path, run_id="c5")

    runner = PydanticAIAgentRunner(
        tier2a_model=_output_model(
            lambda _m, _i: {
                "candidate_id": cand.candidate_id,
                "is_cleared_known_mimic": False,
                "confidence": 0.5,
                "citations": ["survey:neowise:TIMEOUT_UNVERIFIED"],
                "rationale": "Cannot clear mimic with unverified NEOWISE coverage.",
            }
        ),
        tier2b_model=_output_model(
            lambda _m, _i: {
                "candidate_id": cand.candidate_id,
                "attempt": 0,
                "summary": "NEOWISE timed out; delta BIC is 14.25 from partial photometry.",
                "hypotheses": ["Archival IR coverage incomplete for Hephaistos D/E class."],
                "claimed_numbers": [{"metric_key": "delta_bic", "value": 14.25}],
                "citations": ["survey:neowise:TIMEOUT_UNVERIFIED"],
                "recommended_verdict": "ARCHIVALLY_UNRESOLVABLE",
            }
        ),
        tier3_model=_output_model(
            lambda _m, _i: {
                "candidate_id": cand.candidate_id,
                "attempt": 0,
                "verdict": "ARCHIVALLY_UNRESOLVABLE",
                "confidence": 0.95,
                "rationale": "Insufficient archival IR provenance to falsify or escalate.",
                "citations": ["survey:neowise:TIMEOUT_UNVERIFIED"],
            }
        ),
    )

    try:
        verdict = await CandidatePipeline(
            store=store,
            runner=runner,
            ledger=ledger,
            physics_fn=lambda _c: packet,
        ).run(cand)
    finally:
        store.close()

    assert verdict.verdict == VerdictCode.ARCHIVALLY_UNRESOLVABLE
    gate = evaluate_charter_gates(
        [
            EvalOutcome(
                candidate_id=cand.candidate_id,
                cohort="hephaistos_de",
                predicted_verdict=verdict.verdict,
            )
        ]
    )
    assert gate.passed is True
    assert gate.hephaistos_de_accuracy == 1.0


@pytest.mark.contract
@pytest.mark.asyncio
async def test_contract_6_missing_citation_rejected_by_output_validator(tmp_path: Path) -> None:
    """Contract 6: Tier-3 ``ESCALATE_TIER4`` with empty ``citations`` is rejected by validator."""
    cand = CandidateRecord(candidate_id="nocite_01", ra_deg=310.0, dec_deg=41.0)
    packet = _sample_packet(cand, run_id="c6")
    store, ledger = _make_store_and_ledger(tmp_path, run_id="c6")

    runner = PydanticAIAgentRunner(
        tier2a_model=_output_model(
            lambda _m, _i: {
                "candidate_id": cand.candidate_id,
                "is_cleared_known_mimic": False,
                "confidence": 0.5,
                "citations": ["run:c6"],
                "rationale": "Forward to Tier-2B.",
            }
        ),
        tier2b_model=_output_model(
            lambda _m, _i: {
                "candidate_id": cand.candidate_id,
                "attempt": 0,
                "summary": "Verified delta BIC 14.25 and color 0.42.",
                "hypotheses": ["Residual candidate."],
                "claimed_numbers": [{"metric_key": "delta_bic", "value": 14.25}],
                "citations": ["run:c6"],
                "recommended_verdict": "ESCALATE_TIER4",
            }
        ),
        tier3_model=_output_model(
            lambda _m, _i: {
                "candidate_id": cand.candidate_id,
                "attempt": 0,
                "verdict": "ESCALATE_TIER4",
                "confidence": 0.9,
                "rationale": "Escalating without citing any evidence.",
                "citations": [],
            }
        ),
        output_retries=1,
    )

    try:
        with pytest.raises(UnexpectedModelBehavior):
            await CandidatePipeline(
                store=store,
                runner=runner,
                ledger=ledger,
                physics_fn=lambda _c: packet,
            ).run(cand)
    finally:
        store.close()
