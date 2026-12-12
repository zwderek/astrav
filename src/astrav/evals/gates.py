"""Pure-Python Scientific Charter Gate evaluator and trajectory auditor (zero LLM imports)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from astrav.core.schemas import VerdictCode
from astrav.stores.ledgers import StageExecutionRecord

FixtureCohort = Literal["mimic", "null", "anomaly", "hephaistos_bc", "hephaistos_de"]


@dataclass(frozen=True, slots=True)
class CharterGateThresholds:
    """Scientific Charter calibration gate thresholds."""

    min_mimic_rejection: float = 0.95
    max_null_fpr: float = 0.02
    min_anomaly_recall: float = 0.80
    min_hephaistos_bc_accuracy: float = 1.0
    min_hephaistos_de_accuracy: float = 1.0


@dataclass(frozen=True, slots=True)
class EvalOutcome:
    """Single evaluated candidate outcome paired with its ground-truth cohort."""

    candidate_id: str
    cohort: FixtureCohort
    predicted_verdict: VerdictCode


@dataclass(frozen=True, slots=True)
class CharterGateReport:
    """Aggregated Charter Gate metrics and pass/fail verdicts."""

    total_evaluated: int
    mimic_rejection_rate: float | None
    null_false_positive_rate: float | None
    anomaly_recall: float | None
    hephaistos_bc_accuracy: float | None
    hephaistos_de_accuracy: float | None
    passed: bool
    failures: list[str] = field(default_factory=list)


def _ratio(hits: int, total: int) -> float | None:
    return (hits / total) if total > 0 else None


def evaluate_charter_gates(
    outcomes: list[EvalOutcome],
    thresholds: CharterGateThresholds | None = None,
) -> CharterGateReport:
    """Evaluate ASTRA-V Scientific Charter Gates purely in Python."""
    cfg = thresholds or CharterGateThresholds()
    failures: list[str] = []

    mimics = [o for o in outcomes if o.cohort == "mimic"]
    mimic_hits = sum(
        1
        for o in mimics
        if o.predicted_verdict in (VerdictCode.KNOWN_MIMIC, VerdictCode.INSTRUMENTAL_ARTIFACT)
    )
    mimic_rate = _ratio(mimic_hits, len(mimics))
    if mimic_rate is not None and mimic_rate < cfg.min_mimic_rejection:
        failures.append(f"mimic_rejection_rate={mimic_rate:.3f} < {cfg.min_mimic_rejection:.3f}")

    nulls = [o for o in outcomes if o.cohort == "null"]
    null_fps = sum(1 for o in nulls if o.predicted_verdict == VerdictCode.ESCALATE_TIER4)
    null_fpr = _ratio(null_fps, len(nulls))
    if null_fpr is not None and null_fpr > cfg.max_null_fpr:
        failures.append(f"null_false_positive_rate={null_fpr:.3f} > {cfg.max_null_fpr:.3f}")

    anomalies = [o for o in outcomes if o.cohort == "anomaly"]
    anomaly_hits = sum(
        1
        for o in anomalies
        if o.predicted_verdict in (VerdictCode.ESCALATE_TIER4, VerdictCode.DETERMINISTIC_ONLY)
    )
    anomaly_recall = _ratio(anomaly_hits, len(anomalies))
    if anomaly_recall is not None and anomaly_recall < cfg.min_anomaly_recall:
        failures.append(f"anomaly_recall={anomaly_recall:.3f} < {cfg.min_anomaly_recall:.3f}")

    h_bc = [o for o in outcomes if o.cohort == "hephaistos_bc"]
    h_bc_hits = sum(
        1
        for o in h_bc
        if o.predicted_verdict in (VerdictCode.KNOWN_MIMIC, VerdictCode.INSTRUMENTAL_ARTIFACT)
    )
    h_bc_acc = _ratio(h_bc_hits, len(h_bc))
    if h_bc_acc is not None and h_bc_acc < cfg.min_hephaistos_bc_accuracy:
        failures.append(
            f"hephaistos_bc_accuracy={h_bc_acc:.3f} < {cfg.min_hephaistos_bc_accuracy:.3f}"
        )

    h_de = [o for o in outcomes if o.cohort == "hephaistos_de"]
    h_de_hits = sum(1 for o in h_de if o.predicted_verdict == VerdictCode.ARCHIVALLY_UNRESOLVABLE)
    h_de_acc = _ratio(h_de_hits, len(h_de))
    if h_de_acc is not None and h_de_acc < cfg.min_hephaistos_de_accuracy:
        failures.append(
            f"hephaistos_de_accuracy={h_de_acc:.3f} < {cfg.min_hephaistos_de_accuracy:.3f}"
        )

    return CharterGateReport(
        total_evaluated=len(outcomes),
        mimic_rejection_rate=mimic_rate,
        null_false_positive_rate=null_fpr,
        anomaly_recall=anomaly_recall,
        hephaistos_bc_accuracy=h_bc_acc,
        hephaistos_de_accuracy=h_de_acc,
        passed=len(failures) == 0,
        failures=failures,
    )


def audit_trajectory(
    records: list[StageExecutionRecord],
    *,
    network_tool_names: frozenset[str] = frozenset(
        {"literature_alias_clearance", "bounded_cutout_fetch"}
    ),
) -> list[str]:
    """Audit stage execution trajectory invariants without external tracing daemons."""
    violations: list[str] = []
    seen_verify = False
    referee_count = 0
    for rec in records:
        if rec.stage.startswith("tier25_verify"):
            seen_verify = True
        if rec.stage.startswith("tier3_referee"):
            referee_count += 1
            if not seen_verify:
                violations.append("tier3_referee executed without preceding tier25_verify")
            called_net = [tool for tool in rec.tool_calls if tool in network_tool_names]
            if called_net:
                violations.append(f"tier3_referee invoked network tools: {called_net}")
    if referee_count > 2:
        violations.append(f"referee loop cap violated: {referee_count} invocations (> 2)")
    return violations
