"""Featherweight domain schemas for Project ASTRA-V.

All versioned domain models enforce:
- ``schema_major = 1`` with additive ``1.x`` minor versions
- ``allow_inf_nan = False`` (strict RFC 8259 JSON serialization)
- Immutability (``frozen = True``) for audit and provenance integrity
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class FetchStatus(StrEnum):
    """Archival fetch status for anti-truncation and fail-closed guarantees."""

    OK = "OK"
    EMPTY_VERIFIED = "EMPTY_VERIFIED"
    TIMEOUT_UNVERIFIED = "TIMEOUT_UNVERIFIED"
    TRUNCATED_ABORT = "TRUNCATED_ABORT"
    CLIENT_ERROR = "CLIENT_ERROR"


class JobStatus(StrEnum):
    """Durable job lifecycle states across SQLite, Postgres, and SLURM."""

    PENDING_HARVEST = "PENDING_HARVEST"
    READY_PLANE_B = "READY_PLANE_B"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class PipelineStage(StrEnum):
    """Canonical stage names for checkpointing and trajectory auditing."""

    HARVEST = "tier0_harvest"
    PHYSICS = "tier15_physics"
    CLEARANCE = "tier2a_clearance"
    DOSSIER = "tier2b_dossier"
    VERIFY = "tier25_verify"
    REFEREE = "tier3_referee"


class VerdictCode(StrEnum):
    """Bounded forensic triage verdicts."""

    KNOWN_MIMIC = "KNOWN_MIMIC"
    INSTRUMENTAL_ARTIFACT = "INSTRUMENTAL_ARTIFACT"
    ARCHIVALLY_UNRESOLVABLE = "ARCHIVALLY_UNRESOLVABLE"
    NEEDS_MORE_DATA = "NEEDS_MORE_DATA"
    ESCALATE_TIER4 = "ESCALATE_TIER4"
    DETERMINISTIC_ONLY = "DETERMINISTIC_ONLY"


class VersionedSchema(BaseModel):
    """Base model for all persisted ASTRA-V JSON artifacts."""

    model_config = ConfigDict(allow_inf_nan=False, frozen=True)

    schema_major: Literal[1] = 1
    schema_version: str = Field(default="1.0", pattern=r"^1\.\d+$")

    def to_strict_json(self) -> str:
        """Serialize to canonical RFC 8259 JSON with ``allow_nan=False``."""
        return json.dumps(self.model_dump(mode="json"), allow_nan=False, sort_keys=True)


class CandidateRecord(VersionedSchema):
    """Sky target record emitted by a SourcePlugin."""

    candidate_id: str = Field(min_length=1)
    ra_deg: float = Field(ge=0.0, lt=360.0)
    dec_deg: float = Field(ge=-90.0, le=90.0)
    source_catalog: str = Field(default="unknown", min_length=1)
    gaia_source_id: int | None = None
    epoch_jyear: float = Field(default=2016.0, ge=1900.0, le=2100.0)
    pmra_mas_yr: float | None = None
    pmdec_mas_yr: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def id(self) -> str:
        """Alias matching pipeline orchestration references."""
        return self.candidate_id


class SurveyPayload(VersionedSchema):
    """Immutable survey response returned by a SurveyPlugin."""

    survey_name: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)
    status: FetchStatus
    row_count: int = Field(default=0, ge=0)
    maxrec: int | None = Field(default=None, ge=1)
    query_sha256: str = ""
    fetched_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    records: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class FalsifierOutput(VersionedSchema):
    """Deterministic Plane B falsifier result."""

    falsifier_name: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)
    passed: bool
    triggered_mimic: bool = False
    metrics: dict[str, float] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)
    summary: str = ""
    artifact_paths: list[str] = Field(default_factory=list)


class EvidencePacket(VersionedSchema):
    """Deterministic Tier-1.5 evidence bundle produced in Plane B."""

    candidate: CandidateRecord
    run_id: str = Field(min_length=1)
    survey_statuses: dict[str, FetchStatus] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    falsifier_results: list[FalsifierOutput] = Field(default_factory=list)
    artifact_manifest_sha256: str = ""
    artifact_uris: dict[str, str] = Field(default_factory=dict)
    provenance_numbers: dict[str, float] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)


class ClearanceResult(VersionedSchema):
    """Tier-2A rapid mimic clearance decision."""

    candidate_id: str = Field(min_length=1)
    is_cleared_known_mimic: bool
    mimic_class: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1)


class ClaimedNumber(BaseModel):
    """Numeric claim extracted from a Tier-2B dossier for Tier-2.5 number-locking."""

    model_config = ConfigDict(allow_inf_nan=False, frozen=True)

    metric_key: str = Field(min_length=1)
    value: float
    unit: str = ""


class ForensicDossier(VersionedSchema):
    """Tier-2B agent dossier subject to deterministic Tier-2.5 verification."""

    candidate_id: str = Field(min_length=1)
    attempt: int = Field(default=0, ge=0, le=1)
    summary: str = Field(min_length=1)
    hypotheses: list[str] = Field(default_factory=list)
    claimed_numbers: list[ClaimedNumber] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    recommended_verdict: VerdictCode
    analysis_script: str | None = None


class VerifiedRefereeHandoff(VersionedSchema):
    """Compile-time and runtime anti-hallucination gate for Tier-3 Referee.

    Only deterministic Tier-2.5 ``astrav.guardrails.provenance`` may mint this type.
    """

    candidate_id: str = Field(min_length=1)
    attempt: int = Field(default=0, ge=0, le=1)
    evidence_packet: EvidencePacket
    dossier: ForensicDossier
    provenance_sha256: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    verified_numbers: dict[str, float] = Field(default_factory=dict)
    ast_check_passed: Literal[True] = True
    number_lock_passed: Literal[True] = True
    minted_by: Literal["astrav.guardrails.provenance"] = "astrav.guardrails.provenance"
    verified_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))


class FollowupRequest(BaseModel):
    """Bounded single-loop follow-up request from Tier-3 Referee."""

    model_config = ConfigDict(allow_inf_nan=False, frozen=True)

    reason: str = Field(min_length=1)
    requested_tools: list[str] = Field(default_factory=list)
    radius_arcsec: float | None = Field(default=None, gt=0.0, le=120.0)


class RefereeVerdict(VersionedSchema):
    """Tier-3 adversarial referee judgment."""

    candidate_id: str = Field(min_length=1)
    attempt: int = Field(default=0, ge=0, le=1)
    verdict: VerdictCode
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)
    followup_request: FollowupRequest | None = None


class TurnUsage(BaseModel):
    """Synchronous per-turn LLM token and USD billing record."""

    model_config = ConfigDict(allow_inf_nan=False, frozen=True)

    model_id: str = Field(min_length=1)
    input_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    cost_usd: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    cost_source: str = Field(default="none")
    cache_hit_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class CandidateVerdict(VersionedSchema):
    """Final persisted verdict emitted by CandidatePipeline."""

    candidate_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    verdict: VerdictCode
    stage_completed: PipelineStage
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str = Field(min_length=1)
    artifact_manifest_sha256: str = ""
    provenance_sha256: str | None = None
    clearance: ClearanceResult | None = None
    referee: RefereeVerdict | None = None
    finalized_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def from_clearance(
        cls,
        cand: CandidateRecord,
        packet: EvidencePacket,
        clearance: ClearanceResult,
    ) -> CandidateVerdict:
        """Build a final verdict when Tier-2A clears a known mimic."""
        return cls(
            candidate_id=cand.candidate_id,
            run_id=packet.run_id,
            verdict=VerdictCode.KNOWN_MIMIC,
            stage_completed=PipelineStage.CLEARANCE,
            confidence=clearance.confidence,
            summary=clearance.rationale,
            artifact_manifest_sha256=packet.artifact_manifest_sha256,
            clearance=clearance,
        )

    @classmethod
    def finalize(
        cls,
        cand: CandidateRecord,
        packet: EvidencePacket,
        handoff: VerifiedRefereeHandoff,
        referee: RefereeVerdict,
    ) -> CandidateVerdict:
        """Build a final verdict after verified Tier-2.5 and Tier-3 review."""
        return cls(
            candidate_id=cand.candidate_id,
            run_id=packet.run_id,
            verdict=referee.verdict,
            stage_completed=PipelineStage.REFEREE,
            confidence=referee.confidence,
            summary=referee.rationale,
            artifact_manifest_sha256=packet.artifact_manifest_sha256,
            provenance_sha256=handoff.provenance_sha256,
            referee=referee,
        )


class SelectionManifest(VersionedSchema):
    """Immutable pre-registered selection specification (read-only to LLMs)."""

    manifest_id: str = Field(min_length=1)
    description: str = ""
    cuts: dict[str, Any] = Field(default_factory=dict)
    n_effective_trials: int = Field(default=1, ge=1)
    locked_sha256: str = ""


class SandboxBatchRequest(VersionedSchema):
    """Batch request passed from Plane A into air-gapped Plane B ``astrav-sandbox``."""

    run_id: str = Field(min_length=1)
    candidates: list[CandidateRecord] = Field(default_factory=list)
    input_dir: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    falsifiers: list[str] = Field(default_factory=list)


class SandboxBatchResult(VersionedSchema):
    """Batch output returned from air-gapped Plane B ``astrav-sandbox``."""

    run_id: str = Field(min_length=1)
    packets: list[EvidencePacket] = Field(default_factory=list)
    metrics_sha256: str = ""
