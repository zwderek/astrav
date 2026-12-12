"""Look-elsewhere trial corrections for the append-only TrialLedger (pure Python)."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field

from astrav.core.tools import ToolSpec


class TrialCorrectionInput(BaseModel):
    """Tool input for ``trial_ledger_bonferroni``."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    p_value: float = Field(ge=0.0, le=1.0)
    n_effective_trials: int = Field(ge=1, le=10**12)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)


class TrialCorrectionOutput(BaseModel):
    """Bonferroni and Sidak corrected p-values."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    p_value: float = Field(ge=0.0, le=1.0)
    n_effective_trials: int = Field(ge=1)
    alpha: float
    p_bonferroni: float = Field(ge=0.0, le=1.0)
    p_sidak: float = Field(ge=0.0, le=1.0)
    significant: bool


def correct_for_trials(inp: TrialCorrectionInput) -> TrialCorrectionOutput:
    """Return ``min(1, n p)`` (Bonferroni) and ``1 - (1 - p)^n`` (Sidak)."""
    n = inp.n_effective_trials
    p = inp.p_value
    p_bonf = min(1.0, p * n)
    p_sidak = 1.0 if p >= 1.0 else min(1.0, max(0.0, -math.expm1(n * math.log1p(-p))))
    return TrialCorrectionOutput(
        p_value=p,
        n_effective_trials=n,
        alpha=inp.alpha,
        p_bonferroni=p_bonf,
        p_sidak=p_sidak,
        significant=p_bonf < inp.alpha,
    )


TRIAL_CORRECTION_TOOL = ToolSpec(
    name="trial_ledger_bonferroni",
    description=(
        "Look-elsewhere correction for N effective trials recorded in the TrialLedger: "
        "returns Bonferroni and Sidak corrected p-values."
    ),
    input_model=TrialCorrectionInput,
    output_model=TrialCorrectionOutput,
    handler=correct_for_trials,
    network_required=False,
)
