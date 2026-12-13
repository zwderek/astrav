"""Plain ~80-LOC typed async ``CandidatePipeline`` with ``VerifiedRefereeHandoff`` gate."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from enum import StrEnum

from astrav.core.ports import AgentRunner, StateStore
from astrav.core.schemas import (
    CandidateRecord,
    CandidateVerdict,
    ClearanceResult,
    EvidencePacket,
    ForensicDossier,
    RefereeVerdict,
    VerdictCode,
    VerifiedRefereeHandoff,
)
from astrav.guardrails.provenance import mint_verified_handoff
from astrav.pipeline.stubs import UNVERIFIED_FETCH_STATUSES, missing_required_veto_modalities
from astrav.stores.ledgers import CostLedgerProtocol


class Stage(StrEnum):
    """Canonical stage identifiers for durable artifact checkpointing."""

    PHYSICS = "tier15_physics"
    CLEARANCE = "tier2a_clearance"
    DOSSIER = "tier2b_dossier"
    VERIFY = "tier25_verify"
    REFEREE = "tier3_referee"


PhysicsFn = Callable[[CandidateRecord], EvidencePacket | Awaitable[EvidencePacket]]


def _enforce_fail_closed_verdict(
    cand: CandidateRecord,
    packet: EvidencePacket,
    referee: RefereeVerdict,
) -> RefereeVerdict:
    """Block clean pass verdicts when required veto modalities or survey statuses fail closed."""
    missing = missing_required_veto_modalities(packet, cand)
    if missing and referee.verdict in (
        VerdictCode.DETERMINISTIC_ONLY,
        VerdictCode.ESCALATE_TIER4,
    ):
        return referee.model_copy(
            update={
                "verdict": VerdictCode.NEEDS_MORE_DATA,
                "rationale": (
                    "Fail-closed gate blocked pass verdict due to incomplete veto modalities: "
                    f"{', '.join(missing)}."
                ),
            }
        )
    if referee.verdict == VerdictCode.DETERMINISTIC_ONLY and any(
        status in UNVERIFIED_FETCH_STATUSES for status in packet.survey_statuses.values()
    ):
        return referee.model_copy(
            update={
                "verdict": VerdictCode.ARCHIVALLY_UNRESOLVABLE,
                "rationale": (
                    "Fail-closed gate mapped deterministic pass with unverified survey status "
                    "to ARCHIVALLY_UNRESOLVABLE."
                ),
            }
        )
    return referee


class CandidatePipeline:
    """Typed async triage funnel enforcing ``max_referee_loops <= 1`` and Tier-2.5 handoff."""

    def __init__(
        self,
        *,
        store: StateStore,
        runner: AgentRunner,
        ledger: CostLedgerProtocol,
        physics_fn: PhysicsFn,
        max_referee_loops: int = 1,
    ) -> None:
        if not (0 <= max_referee_loops <= 1):
            msg = f"max_referee_loops must be 0 or 1, got {max_referee_loops!r}"
            raise ValueError(msg)
        self.store = store
        self.runner = runner
        self.ledger = ledger
        self.physics_fn = physics_fn
        self.max_referee_loops = max_referee_loops

    async def run(self, cand: CandidateRecord) -> CandidateVerdict:
        """Execute Tiers 1.5 -> 2A -> 2B -> 2.5 -> 3 with hard 1-loop cap and provenance lock."""
        self.ledger.assert_within_daily_budget()

        packet: EvidencePacket = await self.store.get_or_run(
            cand.id,
            Stage.PHYSICS.value,
            "tier15_physics/evidence_packet.json",
            EvidencePacket,
            lambda: self.physics_fn(cand),
        )
        clearance: ClearanceResult = await self.store.get_or_run(
            cand.id,
            Stage.CLEARANCE.value,
            "tier2_agents/tier2a_clearance.json",
            ClearanceResult,
            lambda: self.runner.run_tier2a_clearance(packet),
        )
        if clearance.is_cleared_known_mimic:
            return CandidateVerdict.from_clearance(cand, packet, clearance)

        for attempt in range(self.max_referee_loops + 1):
            suffix = "" if attempt == 0 else f"_rev{attempt}"
            self.ledger.assert_within_daily_budget()

            dossier: ForensicDossier = await self.store.get_or_run(
                cand.id,
                f"{Stage.DOSSIER.value}{suffix}",
                f"tier2_agents/tier2b_dossier{suffix}.json",
                ForensicDossier,
                lambda a=attempt, p=packet: self.runner.run_tier2b_dossier(p, attempt=a),
            )
            # Compile-time + runtime gate: ONLY Tier-2.5 provenance mints VerifiedRefereeHandoff.
            handoff: VerifiedRefereeHandoff = await self.store.get_or_run(
                cand.id,
                f"{Stage.VERIFY.value}{suffix}",
                f"tier25_verify/verified_handoff{suffix}.json",
                VerifiedRefereeHandoff,
                lambda d=dossier, p=packet: mint_verified_handoff(p, d),
            )
            referee: RefereeVerdict = await self.store.get_or_run(
                cand.id,
                f"{Stage.REFEREE.value}{suffix}",
                f"tier3_referee/verdict{suffix}.json",
                RefereeVerdict,
                lambda h=handoff: self.runner.run_tier3_referee(h),
            )
            missing_modalities = missing_required_veto_modalities(packet, cand)
            if (
                referee.verdict != VerdictCode.NEEDS_MORE_DATA
                or attempt >= self.max_referee_loops
                or (referee.followup_request is None and bool(missing_modalities))
            ):
                guarded = _enforce_fail_closed_verdict(cand, packet, referee)
                return CandidateVerdict.finalize(cand, packet, handoff, guarded)
            packet = await self.store.run_bounded_followup(cand, packet, referee.followup_request)

        raise AssertionError("Unreachable")
