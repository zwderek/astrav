"""HotDOG / crowded-field blend prior falsifier.

A mid-infrared excess seen in a large WISE beam can come from an unrelated background
source (for example a Hot Dust-Obscured Galaxy) inside the beam. This falsifier computes
the Poisson probability of one or more unrelated sources brighter than the excess flux
inside the beam, from integral source counts ``N(>S) = N_ref * (S / S_ref)^-slope``:

``p_chance = 1 - exp(-N(>S) * pi * (FWHM / 2)^2)``.

It also checks the optical/infrared centroid offset, Gaia neighbours inside the beam,
and secondary peaks in the local cutouts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from astrav.core.schemas import CandidateRecord, FalsifierOutput
from astrav.core.tools import ToolSpec
from astrav.guardrails import BLEND_FILE
from astrav.guardrails.cutouts import compute_cutout_metrics, find_cutouts, load_cutout

ARCSEC2_PER_DEG2 = 3600.0**2


class BlendInput(BaseModel):
    """Tool input for ``hotdog_blend_prior``."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    candidate_id: str = Field(min_length=1)
    excess_flux_mjy: float = Field(ge=1.0e-6, le=1.0e7)
    beam_fwhm_arcsec: float = Field(default=12.0, gt=0.0, le=120.0)
    n_ref_per_deg2: float = Field(default=1000.0, gt=0.0, le=1.0e8)
    s_ref_mjy: float = Field(default=1.0, ge=1.0e-6, le=1.0e7)
    count_slope: float = Field(default=1.5, gt=0.0, le=5.0)
    centroid_offset_arcsec: float = Field(default=0.0, ge=0.0, le=600.0)
    astrometric_sigma_arcsec: float = Field(default=1.0, gt=0.0, le=60.0)
    n_gaia_neighbors: int = Field(default=0, ge=0)
    n_secondary_peaks: int = Field(default=0, ge=0)
    p_chance_threshold: float = Field(default=0.01, gt=0.0, lt=1.0)
    offset_sigma_threshold: float = Field(default=3.0, gt=0.0)


def expected_contaminants(inp: BlendInput) -> float:
    """Return the expected number of unrelated sources brighter than the excess in the beam."""
    density = inp.n_ref_per_deg2 * (inp.excess_flux_mjy / inp.s_ref_mjy) ** (-inp.count_slope)
    beam_area_deg2 = math.pi * (inp.beam_fwhm_arcsec / 2.0) ** 2 / ARCSEC2_PER_DEG2
    return density * beam_area_deg2


def evaluate_blend_prior(inp: BlendInput) -> FalsifierOutput:
    """Evaluate the blend prior and return a ``FalsifierOutput``."""
    mu = expected_contaminants(inp)
    p_chance = -math.expm1(-mu)
    offset_sigma = inp.centroid_offset_arcsec / inp.astrometric_sigma_arcsec
    flags: list[str] = []
    if p_chance >= inp.p_chance_threshold:
        flags.append("CHANCE_BLEND_PROBABLE")
    if offset_sigma >= inp.offset_sigma_threshold:
        flags.append("CENTROID_OFFSET")
    if inp.n_gaia_neighbors > 0:
        flags.append("GAIA_NEIGHBOR_IN_BEAM")
    if inp.n_secondary_peaks > 0:
        flags.append("SECONDARY_PEAK")
    passed = not flags
    return FalsifierOutput(
        falsifier_name=HotDogBlendFalsifier.name,
        candidate_id=inp.candidate_id,
        passed=passed,
        triggered_mimic=not passed,
        metrics={
            "expected_contaminants": mu,
            "p_chance_blend": p_chance,
            "centroid_offset_sigma": offset_sigma,
            "beam_fwhm_arcsec": inp.beam_fwhm_arcsec,
            "excess_flux_mjy": inp.excess_flux_mjy,
            "n_gaia_neighbors": float(inp.n_gaia_neighbors),
            "n_secondary_peaks": float(inp.n_secondary_peaks),
        },
        flags=sorted(flags),
        summary=(
            f"p_chance={p_chance:.3g} (threshold {inp.p_chance_threshold:g}); "
            f"offset={offset_sigma:.2f} sigma; flags={len(flags)}."
        ),
    )


class HotDogBlendFalsifier:
    """``astrav.falsifiers`` entry point ``hotdog_blend_prior``."""

    name: str = "hotdog_blend_prior"
    description: str = (
        "HotDOG / crowded-field blend prior: Poisson chance of an unrelated source brighter "
        "than the excess inside the beam, plus centroid-offset, Gaia-neighbour, and "
        "secondary-peak checks."
    )

    def run(self, candidate: CandidateRecord, artifact_dir: Path) -> FalsifierOutput:
        """Read ``blend.json`` and, if needed, count secondary peaks in local cutouts."""
        path = artifact_dir / BLEND_FILE
        if not path.is_file():
            return FalsifierOutput(
                falsifier_name=self.name,
                candidate_id=candidate.candidate_id,
                passed=False,
                flags=["NO_BLEND_INPUTS"],
                summary="No blend.json was found.",
            )
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return FalsifierOutput(
                falsifier_name=self.name,
                candidate_id=candidate.candidate_id,
                passed=False,
                flags=["INVALID_BLEND_INPUTS"],
                summary=f"blend.json failed JSON parsing ({type(exc).__name__}).",
            )
        if not isinstance(raw, dict):
            raw = {}
        raw["candidate_id"] = candidate.candidate_id
        artifacts = [BLEND_FILE]
        if "n_secondary_peaks" not in raw:
            cutouts = find_cutouts(artifact_dir)
            raw["n_secondary_peaks"] = max(
                (compute_cutout_metrics(load_cutout(p)).n_secondary_peaks for p in cutouts),
                default=0,
            )
            artifacts.extend(p.name for p in cutouts)
        try:
            inp = BlendInput.model_validate(raw)
        except ValidationError as exc:
            return FalsifierOutput(
                falsifier_name=self.name,
                candidate_id=candidate.candidate_id,
                passed=False,
                flags=["INVALID_BLEND_INPUTS"],
                summary=f"blend.json failed validation ({exc.error_count()} error(s)).",
            )
        output = evaluate_blend_prior(inp)
        return output.model_copy(update={"artifact_paths": artifacts})

    def to_tool_spec(self) -> ToolSpec:
        """Expose the falsifier as an offline ``ToolSpec``."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_model=BlendInput,
            output_model=FalsifierOutput,
            handler=evaluate_blend_prior,
            network_required=False,
        )
