"""Zero-LLM ``NullDeterministicRunner`` for ``astrav[local]``, HPC, and deterministic CI."""

from __future__ import annotations

from collections.abc import Mapping

from astrav.core.schemas import (
    CandidateRecord,
    ClaimedNumber,
    ClearanceResult,
    EvidencePacket,
    FetchStatus,
    ForensicDossier,
    RefereeVerdict,
    VerdictCode,
    VerifiedRefereeHandoff,
)
from astrav.pipeline.staging import REQUIRED_VETO_MODALITIES

UNVERIFIED_FETCH_STATUSES: frozenset[FetchStatus] = frozenset(
    {
        FetchStatus.TIMEOUT_UNVERIFIED,
        FetchStatus.TRUNCATED_ABORT,
        FetchStatus.CLIENT_ERROR,
    }
)


def missing_required_veto_modalities(
    packet: EvidencePacket,
    candidate: CandidateRecord | None = None,
) -> list[str]:
    """Return required veto modalities in ``modality_coverage`` that are not ``EXECUTED``."""
    raw = packet.candidate.metadata.get("modality_coverage")
    if not isinstance(raw, Mapping) and candidate is not None:
        raw = candidate.metadata.get("modality_coverage")
    if not isinstance(raw, Mapping):
        return []
    missing: list[str] = []
    for modality in REQUIRED_VETO_MODALITIES:
        state = str(raw.get(modality, "NOT_RUN")).strip().upper()
        if state != "EXECUTED":
            missing.append(f"{modality}:{state}")
    return missing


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
        """Build a fail-closed zero-LLM ``ForensicDossier`` grounded in ``packet.metrics``."""
        missing_modalities = missing_required_veto_modalities(packet)
        unresolvable = any(
            status in UNVERIFIED_FETCH_STATUSES for status in packet.survey_statuses.values()
        )
        claimed = [
            ClaimedNumber(metric_key=key, value=val) for key, val in sorted(packet.metrics.items())
        ]
        if missing_modalities:
            recommended = VerdictCode.NEEDS_MORE_DATA
            summary = (
                "Deterministic Plane B fail-closed: incomplete required veto modalities "
                f"({', '.join(missing_modalities)})."
            )
            citations = [
                f"run:{packet.run_id}",
                *[f"coverage:{entry}" for entry in missing_modalities],
            ]
        elif unresolvable:
            recommended = VerdictCode.ARCHIVALLY_UNRESOLVABLE
            summary = "Deterministic Plane B physics summary generated without LLM inference."
            citations = [f"run:{packet.run_id}"]
        else:
            recommended = VerdictCode.DETERMINISTIC_ONLY
            summary = "Deterministic Plane B physics summary generated without LLM inference."
            citations = [f"run:{packet.run_id}"]

        return ForensicDossier(
            candidate_id=packet.candidate.candidate_id,
            attempt=attempt,
            summary=summary,
            hypotheses=["Deterministic evaluation complete."],
            claimed_numbers=claimed,
            citations=citations,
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
