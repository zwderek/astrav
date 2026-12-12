"""Zero-LLM ``NullDeterministicRunner`` for ``astrav[local]``, HPC, and deterministic CI."""

from __future__ import annotations

from astrav.core.schemas import (
    ClaimedNumber,
    ClearanceResult,
    EvidencePacket,
    FetchStatus,
    ForensicDossier,
    RefereeVerdict,
    VerdictCode,
    VerifiedRefereeHandoff,
)


class NullDeterministicRunner:
    """Deterministic, zero-LLM implementation of ``astrav.core.ports.AgentRunner``."""

    async def run_tier2a_clearance(self, packet: EvidencePacket) -> ClearanceResult:
        """Clear known mimics deterministically from Plane B falsifier flags without LLMs."""
        triggered = [f for f in packet.falsifier_results if f.triggered_mimic]
        if triggered:
            names = [f.falsifier_name for f in triggered]
            return ClearanceResult(
                candidate_id=packet.candidate.candidate_id,
                is_cleared_known_mimic=True,
                mimic_class=names[0],
                confidence=1.0,
                citations=[f"falsifier:{name}" for name in names],
                rationale=f"Deterministic falsifier triggered mimic clearance: {', '.join(names)}.",
            )
        return ClearanceResult(
            candidate_id=packet.candidate.candidate_id,
            is_cleared_known_mimic=False,
            mimic_class=None,
            confidence=1.0,
            citations=[f"manifest:{packet.artifact_manifest_sha256 or 'deterministic'}"],
            rationale=(
                "No deterministic mimic falsifier triggered; advancing to deterministic dossier."
            ),
        )

    async def run_tier2b_dossier(
        self,
        packet: EvidencePacket,
        *,
        attempt: int,
    ) -> ForensicDossier:
        """Build a zero-LLM ``ForensicDossier`` strictly grounded in ``packet.metrics``."""
        unresolvable = any(
            status in (FetchStatus.TIMEOUT_UNVERIFIED, FetchStatus.TRUNCATED_ABORT)
            for status in packet.survey_statuses.values()
        )
        claimed = [
            ClaimedNumber(metric_key=key, value=val) for key, val in sorted(packet.metrics.items())
        ]
        recommended = (
            VerdictCode.ARCHIVALLY_UNRESOLVABLE if unresolvable else VerdictCode.DETERMINISTIC_ONLY
        )
        return ForensicDossier(
            candidate_id=packet.candidate.candidate_id,
            attempt=attempt,
            summary="Deterministic Plane B physics summary generated without LLM inference.",
            hypotheses=["Deterministic evaluation complete."],
            claimed_numbers=claimed,
            citations=[f"run:{packet.run_id}"],
            recommended_verdict=recommended,
            analysis_script=None,
        )

    async def run_tier3_referee(self, handoff: VerifiedRefereeHandoff) -> RefereeVerdict:
        """Emit a deterministic ``RefereeVerdict`` from a sealed ``VerifiedRefereeHandoff``."""
        return RefereeVerdict(
            candidate_id=handoff.candidate_id,
            attempt=handoff.attempt,
            verdict=handoff.dossier.recommended_verdict,
            confidence=1.0,
            rationale="Deterministic verification passed with zero LLM adjudication.",
            citations=[f"provenance:{handoff.provenance_sha256}"],
            followup_request=None,
        )
