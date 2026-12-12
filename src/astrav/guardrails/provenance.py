"""Tier-2.5 ProvenanceNumberLock: the SOLE minter of ``VerifiedRefereeHandoff``.

A Tier-2B dossier may only reach the Tier-3 Referee if every number it states is a
correct decimal rounding of a deterministic Plane B value in the ``EvidencePacket``:

1. ``dossier.candidate_id`` must match the packet candidate.
2. ``dossier.analysis_script`` (if present) must pass the AST / No-RNG guard.
3. Every ``ClaimedNumber.metric_key`` must exist in the packet, and its value must be a
   correct rounding of the packet value at the claimed precision.
4. Every decimal literal in ``summary`` and ``hypotheses`` must be a correct rounding of
   some packet value (this catches free-text hallucinated floats).
"""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from astrav.core.schemas import (
    CandidateRecord,
    EvidencePacket,
    FalsifierOutput,
    ForensicDossier,
    VerifiedRefereeHandoff,
)
from astrav.core.tools import ToolSpec
from astrav.guardrails import DOSSIER_FILE, EVIDENCE_PACKET_FILE
from astrav.guardrails.ast_guard import AstGuardReport, check_source
from astrav.guardrails.canonical import canonical_json, sha256_bytes

EXACT_REL_TOL = 1e-9
EXACT_ABS_TOL = 1e-12

UNICODE_MINUS = "\u2212"
TEXT_DECIMAL_RE = re.compile(
    r"(?<![\w.\-])[-+]?(?:\d+\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?!\w)(?!\.\d)"
)
"""Decimal and scientific-notation literals in free text. Tokens glued to letters or
hyphens (``Tier-2.5``, ``DR3.1``) are not numeric claims and are skipped."""


class ProvenanceLockError(ValueError):
    """Raised by ``mint_verified_handoff`` when the number lock rejects a dossier."""

    def __init__(self, report: NumberLockReport) -> None:
        self.report = report
        super().__init__("ProvenanceNumberLock rejected dossier: " + "; ".join(report.violations))


class NumberLockReport(BaseModel):
    """Result of a Tier-2.5 number-lock check."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    passed: bool
    candidate_id: str
    n_claims: int = Field(ge=0)
    n_text_numbers: int = Field(ge=0)
    verified_numbers: dict[str, float] = Field(default_factory=dict)
    violations: list[str] = Field(default_factory=list)
    ast_report: AstGuardReport | None = None


class ProvenanceLockInput(BaseModel):
    """Tool input for ``provenance_number_lock``."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    packet: EvidencePacket
    dossier: ForensicDossier
    check_text_numbers: bool = True


def shortest_sig_digits(value: float) -> int:
    """Return the fewest significant digits that reproduce ``value`` exactly."""
    for digits in range(1, 18):
        if float(f"{value:.{digits}g}") == value:
            return digits
    return 17


def number_matches(claimed: float, actual: float) -> bool:
    """Return ``True`` if ``claimed`` is ``actual`` or a correct decimal rounding of it.

    The claimed precision is its shortest round-trip representation: ``12.35`` has four
    significant digits, so it matches any ``actual`` in ``[12.345, 12.355]``.
    """
    if not (math.isfinite(claimed) and math.isfinite(actual)):
        return False
    if math.isclose(claimed, actual, rel_tol=EXACT_REL_TOL, abs_tol=EXACT_ABS_TOL):
        return True
    if claimed == 0.0:
        return False
    digits = shortest_sig_digits(claimed)
    exponent = math.floor(math.log10(abs(claimed)))
    half_unit = 0.5 * 10.0 ** (exponent - digits + 1)
    return abs(claimed - actual) <= half_unit * (1.0 + 1e-9)


def reference_numbers(packet: EvidencePacket) -> dict[str, float]:
    """Collect every deterministic number in the packet, keyed by metric name.

    Sources (later entries win on key collision): ``falsifier_results`` as
    ``"<falsifier>.<metric>"``, then ``metrics``, then ``provenance_numbers``.
    """
    numbers: dict[str, float] = {}
    for result in packet.falsifier_results:
        for key, value in result.metrics.items():
            numbers[f"{result.falsifier_name}.{key}"] = float(value)
    numbers.update({k: float(v) for k, v in packet.metrics.items()})
    numbers.update({k: float(v) for k, v in packet.provenance_numbers.items()})
    return numbers


def number_token_matches(token: str, actual: float) -> bool:
    """Return ``True`` if numeric literal ``token`` is ``actual`` or a correct rounding.

    Preserves explicit trailing zeros (for example ``10.00`` has half-ULP ``0.005``)
    and handles scientific notation without a decimal point (for example ``3e-7``).
    """
    if not math.isfinite(actual):
        return False
    normalized = token.replace(UNICODE_MINUS, "-")
    try:
        claimed = Decimal(normalized)
    except InvalidOperation:
        return False
    if not claimed.is_finite():
        return False
    claimed_float = float(claimed)
    if not math.isfinite(claimed_float):
        return False
    if math.isclose(claimed_float, actual, rel_tol=EXACT_REL_TOL, abs_tol=EXACT_ABS_TOL):
        return True
    exp = claimed.as_tuple().exponent
    if not isinstance(exp, int) or abs(exp) > 400:
        return False
    half_unit = Decimal(5) * (Decimal(10) ** (exp - 1))
    actual_dec = Decimal(str(actual))
    return abs(claimed - actual_dec) <= half_unit * Decimal("1.000000001")


def extract_text_numbers(text: str) -> list[str]:
    """Return decimal and scientific-notation tokens found in ``text``."""
    return TEXT_DECIMAL_RE.findall(text.replace(UNICODE_MINUS, "-"))


def check_number_lock(
    packet: EvidencePacket,
    dossier: ForensicDossier,
    *,
    check_text_numbers: bool = True,
) -> NumberLockReport:
    """Run all Tier-2.5 checks and return a report. Never raises on a bad dossier."""
    violations: list[str] = []
    candidate_id = packet.candidate.candidate_id
    if dossier.candidate_id != candidate_id:
        violations.append(
            f"CANDIDATE_MISMATCH: dossier={dossier.candidate_id!r} packet={candidate_id!r}"
        )

    ast_report: AstGuardReport | None = None
    if dossier.analysis_script:
        ast_report = check_source(dossier.analysis_script, filename="<dossier.analysis_script>")
        violations.extend(
            f"AST_GUARD: {v.rule} at line {v.lineno}: {v.detail}" for v in ast_report.violations
        )

    reference = reference_numbers(packet)
    verified: dict[str, float] = {}
    for claim in dossier.claimed_numbers:
        if claim.metric_key not in reference:
            violations.append(f"UNKNOWN_METRIC: {claim.metric_key!r} is not in the packet")
            continue
        actual = reference[claim.metric_key]
        if not number_matches(claim.value, actual):
            violations.append(
                f"VALUE_MISMATCH: {claim.metric_key!r} claimed={claim.value!r} actual={actual!r}"
            )
            continue
        verified[claim.metric_key] = actual

    tokens: list[str] = []
    if check_text_numbers:
        for text in (dossier.summary, *dossier.hypotheses):
            tokens.extend(extract_text_numbers(text))
        values = list(reference.values())
        for token in tokens:
            if not any(number_token_matches(token, v) for v in values):
                violations.append(f"UNVERIFIED_TEXT_NUMBER: {token!r} matches no packet value")

    return NumberLockReport(
        passed=not violations,
        candidate_id=candidate_id,
        n_claims=len(dossier.claimed_numbers),
        n_text_numbers=len(tokens),
        verified_numbers=dict(sorted(verified.items())),
        violations=violations,
        ast_report=ast_report,
    )


def provenance_digest(
    packet: EvidencePacket,
    dossier: ForensicDossier,
    verified_numbers: dict[str, float],
) -> str:
    """Return the SHA-256 of the canonical JSON of packet, dossier, and verified numbers."""
    payload = {
        "dossier": dossier.model_dump(mode="json"),
        "evidence_packet": packet.model_dump(mode="json"),
        "verified_numbers": dict(sorted(verified_numbers.items())),
    }
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def mint_verified_handoff(
    packet: EvidencePacket,
    dossier: ForensicDossier,
    *,
    check_text_numbers: bool = True,
) -> VerifiedRefereeHandoff:
    """Mint a ``VerifiedRefereeHandoff`` or raise ``ProvenanceLockError``.

    This is the only code path in ASTRA-V that constructs ``VerifiedRefereeHandoff``.
    """
    report = check_number_lock(packet, dossier, check_text_numbers=check_text_numbers)
    if not report.passed:
        raise ProvenanceLockError(report)
    return VerifiedRefereeHandoff(
        candidate_id=packet.candidate.candidate_id,
        attempt=dossier.attempt,
        evidence_packet=packet,
        dossier=dossier,
        provenance_sha256=provenance_digest(packet, dossier, report.verified_numbers),
        verified_numbers=report.verified_numbers,
    )


def run_number_lock_tool(inp: ProvenanceLockInput) -> NumberLockReport:
    """``ToolSpec`` handler for ``provenance_number_lock`` (check only, never mints)."""
    return check_number_lock(inp.packet, inp.dossier, check_text_numbers=inp.check_text_numbers)


class ProvenanceNumberLockFalsifier:
    """``astrav.falsifiers`` entry point ``provenance_lock``."""

    name: str = "provenance_number_lock"
    description: str = (
        "Tier-2.5 ProvenanceNumberLock: every number in a Tier-2B dossier must be a correct "
        "rounding of a deterministic EvidencePacket value; analysis scripts must pass the "
        "AST / No-RNG guard."
    )

    def run(self, candidate: CandidateRecord, artifact_dir: Path) -> FalsifierOutput:
        """Check ``evidence_packet.json`` against ``dossier.json`` in ``artifact_dir``."""
        packet_path = artifact_dir / EVIDENCE_PACKET_FILE
        dossier_path = artifact_dir / DOSSIER_FILE
        if not (packet_path.is_file() and dossier_path.is_file()):
            return FalsifierOutput(
                falsifier_name=self.name,
                candidate_id=candidate.candidate_id,
                passed=False,
                flags=["NO_DOSSIER"],
                summary="evidence_packet.json and dossier.json are both required.",
            )
        try:
            packet = EvidencePacket.model_validate(
                json.loads(packet_path.read_text(encoding="utf-8"))
            )
            dossier = ForensicDossier.model_validate(
                json.loads(dossier_path.read_text(encoding="utf-8"))
            )
        except (json.JSONDecodeError, UnicodeDecodeError, ValidationError) as exc:
            detail = (
                f"{exc.error_count()} error(s)"
                if isinstance(exc, ValidationError)
                else type(exc).__name__
            )
            return FalsifierOutput(
                falsifier_name=self.name,
                candidate_id=candidate.candidate_id,
                passed=False,
                flags=["INVALID_DOSSIER_INPUTS"],
                summary=f"Inputs failed validation ({detail}).",
            )
        report = check_number_lock(packet, dossier)
        flags = sorted({v.split(":", 1)[0] for v in report.violations})
        return FalsifierOutput(
            falsifier_name=self.name,
            candidate_id=candidate.candidate_id,
            passed=report.passed,
            triggered_mimic=False,
            metrics={
                "n_claims": float(report.n_claims),
                "n_verified": float(len(report.verified_numbers)),
                "n_text_numbers": float(report.n_text_numbers),
                "n_violations": float(len(report.violations)),
            },
            flags=flags,
            summary="Number lock passed." if report.passed else "; ".join(report.violations),
            artifact_paths=[DOSSIER_FILE, EVIDENCE_PACKET_FILE],
        )

    def to_tool_spec(self) -> ToolSpec:
        """Expose the check (not the minting) as an offline ``ToolSpec``."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_model=ProvenanceLockInput,
            output_model=NumberLockReport,
            handler=run_number_lock_tool,
            network_required=False,
        )
