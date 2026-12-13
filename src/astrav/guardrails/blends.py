"""HotDOG / crowded-field blend prior falsifier and deterministic auto-veto rules.

A mid-infrared excess seen in a large WISE beam can come from an unrelated background
source (for example a Hot Dust-Obscured Galaxy) inside the beam. This falsifier computes:

1. Beam-level Poisson blend probability ``p_chance = 1 - exp(-N(>S) * pi * (FWHM / 2)^2)``.
2. Sub-arcsec Hot DOG chance-alignment prior ``P_blend(theta < theta_PSF)`` when
   ``deblending_resolution_arcsec`` is provided, emitting ``PSF_BACKGROUND_BLEND_CEILING``
   when it exceeds ``psf_blend_ceiling_threshold``.
3. Deterministic auto-veto flags ``AUTO_MIMIC_WISE_ARTIFACT``,
   ``AUTO_MIMIC_OPTICAL_BLEND``, and ``AUTO_MIMIC_RADIO_AGN`` when optional survey
   quality/residual/radio inputs trigger them.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from astrav.core.schemas import CandidateRecord, FalsifierOutput
from astrav.core.tools import ToolSpec
from astrav.guardrails import BLEND_FILE
from astrav.guardrails.cutouts import (
    DEFAULT_RESIDUAL_SEARCH_RADIUS_PX,
    band_name,
    compute_cutout_metrics,
    detect_off_source_residuals,
    find_cutouts,
    is_radio_band,
    load_cutout,
)

ARCSEC2_PER_DEG2 = 3600.0**2
DEFAULT_HOTDOG_N_REF_PER_DEG2 = 1000.0
DEFAULT_HOTDOG_S_REF_MJY = 1.0
DEFAULT_HOTDOG_COUNT_SLOPE = 1.5
_HARD_WISE_CC_CODES = frozenset({"D", "P", "H", "O"})


class BlendInput(BaseModel):
    """Tool input for ``hotdog_blend_prior`` (backward-compatible with ``smoke_3star``)."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    candidate_id: str = Field(min_length=1)
    excess_flux_mjy: float = Field(ge=1.0e-6, le=1.0e7)
    beam_fwhm_arcsec: float = Field(default=12.0, gt=0.0, le=120.0)
    n_ref_per_deg2: float = Field(default=DEFAULT_HOTDOG_N_REF_PER_DEG2, gt=0.0, le=1.0e8)
    s_ref_mjy: float = Field(default=DEFAULT_HOTDOG_S_REF_MJY, ge=1.0e-6, le=1.0e7)
    count_slope: float = Field(default=DEFAULT_HOTDOG_COUNT_SLOPE, gt=0.0, le=5.0)
    centroid_offset_arcsec: float = Field(default=0.0, ge=0.0, le=600.0)
    astrometric_sigma_arcsec: float = Field(default=1.0, gt=0.0, le=60.0)
    n_gaia_neighbors: int = Field(default=0, ge=0)
    n_secondary_peaks: int = Field(default=0, ge=0)
    p_chance_threshold: float = Field(default=0.01, gt=0.0, lt=1.0)
    offset_sigma_threshold: float = Field(default=3.0, gt=0.0)
    has_measured_excess: bool = Field(default=True)

    # Optional sub-arcsec Hot DOG PSF blend prior inputs.
    deblending_resolution_arcsec: float | None = Field(default=None, gt=0.0, le=60.0)
    hotdog_n_ref_per_deg2: float = Field(default=DEFAULT_HOTDOG_N_REF_PER_DEG2, gt=0.0, le=1.0e8)
    hotdog_s_ref_mjy: float = Field(default=DEFAULT_HOTDOG_S_REF_MJY, ge=1.0e-6, le=1.0e7)
    hotdog_count_slope: float = Field(default=DEFAULT_HOTDOG_COUNT_SLOPE, gt=0.0, le=5.0)
    psf_blend_ceiling_threshold: float = Field(default=0.01, gt=0.0, lt=1.0)

    # Optional WISE artifact auto-veto inputs.
    wise_cc_flags: str | None = Field(default=None, min_length=4, max_length=4)
    wise_ext_flg: int | None = Field(default=None, ge=0, le=5)
    wise_moon_lev: str | None = Field(default=None, min_length=4, max_length=4)
    wise_w4_cirrus_var: float | None = Field(default=None, ge=0.0)
    wise_cirrus_var_threshold: float = Field(default=5.0, gt=0.0)
    wise_artifact_detected: bool | None = None

    # Optional optical/Gaia/residual blend auto-veto inputs.
    optical_residual_n_sources: int | None = Field(default=None, ge=0)
    optical_residual_peak_snr: float | None = Field(default=None, ge=0.0)
    optical_residual_snr_threshold: float = Field(default=5.0, gt=0.0)
    gaia_ruwe: float | None = Field(default=None, ge=0.0)
    gaia_ipd_frac_multi_peak: float | None = Field(default=None, ge=0.0, le=100.0)
    gaia_nss_two_body_orbit: bool | None = None
    gaia_neighbor_3arcsec_flux_ratio: float | None = Field(default=None, ge=0.0)
    gaia_neighbor_10arcsec_flux_ratio: float | None = Field(default=None, ge=0.0)
    optical_blend_detected: bool | None = None

    # Optional radio AGN auto-veto inputs.
    radio_peak_snr: float | None = Field(default=None, ge=0.0)
    radio_snr_threshold: float = Field(default=5.0, gt=0.0)
    radio_flux_mjy: float | None = Field(default=None, ge=0.0)
    radio_flux_threshold_mjy: float = Field(default=1.0, gt=0.0)
    radio_agn_detected: bool | None = None


def expected_contaminants(inp: BlendInput) -> float:
    """Return the expected number of unrelated sources brighter than the excess in the beam."""
    density = inp.n_ref_per_deg2 * (inp.excess_flux_mjy / inp.s_ref_mjy) ** (-inp.count_slope)
    beam_area_deg2 = math.pi * (inp.beam_fwhm_arcsec / 2.0) ** 2 / ARCSEC2_PER_DEG2
    return density * beam_area_deg2


def hotdog_psf_blend_probability(
    excess_flux_mjy: float,
    theta_psf_arcsec: float,
    *,
    n_ref_per_deg2: float = DEFAULT_HOTDOG_N_REF_PER_DEG2,
    s_ref_mjy: float = DEFAULT_HOTDOG_S_REF_MJY,
    count_slope: float = DEFAULT_HOTDOG_COUNT_SLOPE,
) -> float:
    """Return Poisson chance-alignment prior ``P_blend(theta < theta_PSF)``."""
    if not (math.isfinite(excess_flux_mjy) and excess_flux_mjy > 0.0):
        msg = f"excess_flux_mjy must be finite and > 0, got {excess_flux_mjy!r}"
        raise ValueError(msg)
    if not (math.isfinite(theta_psf_arcsec) and theta_psf_arcsec > 0.0):
        msg = f"theta_psf_arcsec must be finite and > 0, got {theta_psf_arcsec!r}"
        raise ValueError(msg)
    density = n_ref_per_deg2 * (excess_flux_mjy / s_ref_mjy) ** (-count_slope)
    psf_area_deg2 = math.pi * (theta_psf_arcsec**2) / ARCSEC2_PER_DEG2
    mu_psf = density * psf_area_deg2
    return float(-math.expm1(-mu_psf))


def _triggers_wise_artifact(inp: BlendInput) -> bool:
    if inp.wise_artifact_detected is True:
        return True
    if inp.wise_cc_flags is not None:
        cc = inp.wise_cc_flags
        if cc[2] != "0" or cc[3] != "0" or any(ch in _HARD_WISE_CC_CODES for ch in cc):
            return True
    if inp.wise_ext_flg is not None and inp.wise_ext_flg >= 2:
        return True
    if inp.wise_moon_lev is not None:
        w3_w4_moon = inp.wise_moon_lev[2:4]
        if any(ch.isdigit() and int(ch) >= 5 for ch in w3_w4_moon):
            return True
    return (
        inp.wise_w4_cirrus_var is not None
        and inp.wise_w4_cirrus_var >= inp.wise_cirrus_var_threshold
    )


def _triggers_optical_blend(inp: BlendInput) -> bool:
    if inp.optical_blend_detected is True:
        return True
    if inp.optical_residual_n_sources is not None and inp.optical_residual_n_sources >= 1:
        return True
    if (
        inp.optical_residual_peak_snr is not None
        and inp.optical_residual_peak_snr >= inp.optical_residual_snr_threshold
    ):
        return True
    if (
        inp.gaia_neighbor_3arcsec_flux_ratio is not None
        and inp.gaia_neighbor_3arcsec_flux_ratio >= 0.05
    ):
        return True
    if (
        inp.gaia_neighbor_10arcsec_flux_ratio is not None
        and inp.gaia_neighbor_10arcsec_flux_ratio >= 0.10
    ):
        return True
    if inp.gaia_ipd_frac_multi_peak is not None and inp.gaia_ipd_frac_multi_peak >= 10.0:
        return True
    if inp.gaia_ruwe is not None:
        if inp.gaia_ruwe >= 2.5:
            return True
        if inp.gaia_ruwe >= 1.4 and (
            (inp.gaia_ipd_frac_multi_peak is not None and inp.gaia_ipd_frac_multi_peak >= 2.0)
            or inp.gaia_nss_two_body_orbit is True
        ):
            return True
    return False


def _triggers_radio_agn(inp: BlendInput) -> bool:
    if inp.radio_agn_detected is True:
        return True
    if inp.radio_peak_snr is not None and inp.radio_peak_snr >= inp.radio_snr_threshold:
        return True
    return (
        inp.radio_peak_snr is None
        and inp.radio_flux_mjy is not None
        and inp.radio_flux_mjy >= inp.radio_flux_threshold_mjy
    )


def evaluate_blend_prior(inp: BlendInput) -> FalsifierOutput:
    """Evaluate the blend prior, PSF blend ceiling, and auto-veto rules."""
    if inp.has_measured_excess:
        mu = expected_contaminants(inp)
        p_chance = -math.expm1(-mu)
    else:
        mu = 0.0
        p_chance = 0.0
    offset_sigma = inp.centroid_offset_arcsec / inp.astrometric_sigma_arcsec
    flags: list[str] = []
    if inp.has_measured_excess and p_chance >= inp.p_chance_threshold:
        flags.append("CHANCE_BLEND_PROBABLE")
    if offset_sigma >= inp.offset_sigma_threshold:
        flags.append("CENTROID_OFFSET")
    if inp.n_gaia_neighbors > 0:
        flags.append("GAIA_NEIGHBOR_IN_BEAM")
    if inp.n_secondary_peaks > 0:
        flags.append("SECONDARY_PEAK")

    metrics: dict[str, float] = {
        "expected_contaminants": mu,
        "p_chance_blend": p_chance,
        "centroid_offset_sigma": offset_sigma,
        "beam_fwhm_arcsec": inp.beam_fwhm_arcsec,
        "excess_flux_mjy": inp.excess_flux_mjy,
        "n_gaia_neighbors": float(inp.n_gaia_neighbors),
        "n_secondary_peaks": float(inp.n_secondary_peaks),
    }

    if inp.deblending_resolution_arcsec is not None:
        if inp.has_measured_excess:
            p_blend_psf = hotdog_psf_blend_probability(
                inp.excess_flux_mjy,
                inp.deblending_resolution_arcsec,
                n_ref_per_deg2=inp.hotdog_n_ref_per_deg2,
                s_ref_mjy=inp.hotdog_s_ref_mjy,
                count_slope=inp.hotdog_count_slope,
            )
            if p_blend_psf >= inp.psf_blend_ceiling_threshold:
                flags.append("PSF_BACKGROUND_BLEND_CEILING")
        else:
            p_blend_psf = 0.0
        metrics["deblending_resolution_arcsec"] = inp.deblending_resolution_arcsec
        metrics["p_blend_psf"] = p_blend_psf

    if _triggers_wise_artifact(inp):
        flags.append("AUTO_MIMIC_WISE_ARTIFACT")
    if _triggers_optical_blend(inp):
        flags.append("AUTO_MIMIC_OPTICAL_BLEND")
    if _triggers_radio_agn(inp):
        flags.append("AUTO_MIMIC_RADIO_AGN")

    optional_metrics: dict[str, float | int | None] = {
        "wise_ext_flg": inp.wise_ext_flg,
        "wise_w4_cirrus_var": inp.wise_w4_cirrus_var,
        "optical_residual_n_sources": inp.optical_residual_n_sources,
        "optical_residual_peak_snr": inp.optical_residual_peak_snr,
        "gaia_ruwe": inp.gaia_ruwe,
        "gaia_ipd_frac_multi_peak": inp.gaia_ipd_frac_multi_peak,
        "gaia_neighbor_3arcsec_flux_ratio": inp.gaia_neighbor_3arcsec_flux_ratio,
        "gaia_neighbor_10arcsec_flux_ratio": inp.gaia_neighbor_10arcsec_flux_ratio,
        "radio_peak_snr": inp.radio_peak_snr,
        "radio_flux_mjy": inp.radio_flux_mjy,
    }
    for key, val in optional_metrics.items():
        if val is not None:
            metrics[key] = float(val)

    passed = not flags
    return FalsifierOutput(
        falsifier_name=HotDogBlendFalsifier.name,
        candidate_id=inp.candidate_id,
        passed=passed,
        triggered_mimic=not passed,
        metrics=metrics,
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
        "than the excess inside the beam and PSF ceiling, plus centroid-offset, Gaia-neighbour, "
        "secondary-peak, and deterministic auto-veto checks."
    )

    def run(self, candidate: CandidateRecord, artifact_dir: Path) -> FalsifierOutput:
        """Read ``blend.json`` and inspect local cutouts for secondary peaks and residuals."""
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
        cutouts = find_cutouts(artifact_dir)
        non_resid_cutouts = [
            p
            for p in cutouts
            if "resid" not in band_name(p).lower() and not is_radio_band(band_name(p))
        ]
        resid_cutouts = [p for p in cutouts if "resid" in band_name(p).lower()]

        if "n_secondary_peaks" not in raw:
            raw["n_secondary_peaks"] = max(
                (
                    compute_cutout_metrics(load_cutout(p)).n_secondary_peaks
                    for p in non_resid_cutouts
                ),
                default=0,
            )
            artifacts.extend(p.name for p in non_resid_cutouts)

        if (
            resid_cutouts
            and "optical_residual_n_sources" not in raw
            and "optical_residual_peak_snr" not in raw
        ):
            res_results = [
                detect_off_source_residuals(
                    load_cutout(p), search_radius_px=DEFAULT_RESIDUAL_SEARCH_RADIUS_PX
                )
                for p in resid_cutouts
            ]
            raw["optical_residual_n_sources"] = sum(r.n_off_source_detections for r in res_results)
            raw["optical_residual_peak_snr"] = max(
                (r.max_off_source_snr for r in res_results), default=0.0
            )
            for p in resid_cutouts:
                if p.name not in artifacts:
                    artifacts.append(p.name)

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
