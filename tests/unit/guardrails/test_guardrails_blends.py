"""HotDOG / crowded-field blend prior tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from guardrails_testkit import gaussian_image, write_fits_fz
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from astrav.core.schemas import CandidateRecord
from astrav.guardrails.blends import (
    BlendInput,
    HotDogBlendFalsifier,
    evaluate_blend_prior,
    expected_contaminants,
)

pytestmark = pytest.mark.unit


def blend(**kwargs: float) -> BlendInput:
    params: dict[str, float | str] = {"candidate_id": "c1", "excess_flux_mjy": 5.0}
    params.update(kwargs)
    return BlendInput.model_validate(params)


def test_isolated_bright_excess_passes() -> None:
    out = evaluate_blend_prior(blend())
    assert out.passed
    assert not out.triggered_mimic
    assert out.flags == []
    assert out.metrics["p_chance_blend"] < 0.01


def test_expected_contaminants_matches_closed_form() -> None:
    inp = blend(excess_flux_mjy=4.0, beam_fwhm_arcsec=12.0, n_ref_per_deg2=1000.0)
    area_deg2 = math.pi * 6.0**2 / 3600.0**2
    assert expected_contaminants(inp) == pytest.approx(1000.0 * 4.0**-1.5 * area_deg2)


def test_faint_excess_in_large_beam_is_a_probable_blend() -> None:
    out = evaluate_blend_prior(blend(excess_flux_mjy=0.05, beam_fwhm_arcsec=30.0))
    assert not out.passed
    assert out.triggered_mimic
    assert "CHANCE_BLEND_PROBABLE" in out.flags


def test_offset_neighbour_and_secondary_peak_flags() -> None:
    out = evaluate_blend_prior(
        blend(
            centroid_offset_arcsec=4.0,
            astrometric_sigma_arcsec=1.0,
            n_gaia_neighbors=2,
            n_secondary_peaks=1,
        )
    )
    assert out.flags == ["CENTROID_OFFSET", "GAIA_NEIGHBOR_IN_BEAM", "SECONDARY_PEAK"]
    assert out.metrics["centroid_offset_sigma"] == 4.0
    assert out.triggered_mimic


def test_input_bounds_are_enforced() -> None:
    with pytest.raises(ValidationError):
        blend(beam_fwhm_arcsec=500.0)
    with pytest.raises(ValidationError):
        blend(excess_flux_mjy=0.0)
    with pytest.raises(ValidationError):
        blend(p_chance_threshold=1.0)


def test_falsifier_run_uses_blend_json_and_cutouts(tmp_path: Path) -> None:
    plugin = HotDogBlendFalsifier()
    cand = CandidateRecord(candidate_id="c9", ra_deg=3.0, dec_deg=4.0)
    assert plugin.run(cand, tmp_path).flags == ["NO_BLEND_INPUTS"]
    (tmp_path / "blend.json").write_text(json.dumps({"excess_flux_mjy": 5.0}))
    clean = plugin.run(cand, tmp_path)
    assert clean.passed
    assert clean.candidate_id == "c9"
    image = gaussian_image() + gaussian_image(25.0, 8.0, 400.0, background=0.0)
    write_fits_fz(tmp_path / "wise_w4.fits.fz", np.rint(image).astype(np.int32))
    blended = plugin.run(cand, tmp_path)
    assert blended.flags == ["SECONDARY_PEAK"]
    assert blended.artifact_paths == ["blend.json", "wise_w4.fits.fz"]
    (tmp_path / "blend.json").write_text(json.dumps({"excess_flux_mjy": -1.0}))
    assert plugin.run(cand, tmp_path).flags == ["INVALID_BLEND_INPUTS"]


def test_tool_spec_is_offline() -> None:
    spec = HotDogBlendFalsifier().to_tool_spec()
    assert spec.network_required is False
    assert spec.input_model is BlendInput


fluxes = st.floats(min_value=0.01, max_value=1000.0)
beams = st.floats(min_value=1.0, max_value=60.0)


@settings(max_examples=100, deadline=None)
@given(flux=fluxes, beam=beams, factor=st.floats(min_value=1.01, max_value=10.0))
def test_p_chance_is_monotonic(flux: float, beam: float, factor: float) -> None:
    base = evaluate_blend_prior(blend(excess_flux_mjy=flux, beam_fwhm_arcsec=beam))
    p = base.metrics["p_chance_blend"]
    assert 0.0 <= p <= 1.0
    brighter = evaluate_blend_prior(blend(excess_flux_mjy=flux * factor, beam_fwhm_arcsec=beam))
    assert brighter.metrics["p_chance_blend"] <= p
    if beam * factor <= 120.0:
        wider = evaluate_blend_prior(blend(excess_flux_mjy=flux, beam_fwhm_arcsec=beam * factor))
        assert wider.metrics["p_chance_blend"] >= p


@settings(max_examples=100, deadline=None)
@given(flux=fluxes, beam=beams)
def test_triggered_mimic_is_exactly_not_passed(flux: float, beam: float) -> None:
    out = evaluate_blend_prior(blend(excess_flux_mjy=flux, beam_fwhm_arcsec=beam))
    assert out.triggered_mimic is (not out.passed)
    assert out.passed is (out.flags == [])
