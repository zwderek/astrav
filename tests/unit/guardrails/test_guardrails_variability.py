"""Offline unit tests for NEOWISE 10.6-year correlated variability and empirical ranks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from astrav.guardrails.variability import (
    VariabilityControlRef,
    VariabilityEpoch,
    VariabilityPayload,
    compute_linear_slope_mag_yr,
    compute_stetson_j,
    empirical_percentile_rank,
    evaluate_variability,
    load_variability,
    mad_clip_mask,
)

pytestmark = pytest.mark.unit


def test_stetson_j_and_linear_slope_math() -> None:
    # Correlated simultaneous brightening/fading yields strongly positive Stetson J.
    mjds = [56700.0 + i * 182.625 for i in range(20)]
    w1_mags = [11.0 + 0.03 * (i / 2.0) for i in range(20)]
    w2_mags = [10.8 + 0.03 * (i / 2.0) for i in range(20)]
    errs = [0.02] * 20

    sj = compute_stetson_j(w1_mags, errs, w2_mags, errs)
    assert sj is not None and sj > 2.0

    # Linear slope recovers +0.03 mag/yr (0.015 per 0.5 yr step -> 0.03 mag/yr).
    slope_w1 = compute_linear_slope_mag_yr(mjds, w1_mags, errs)
    assert slope_w1 == pytest.approx(0.03, rel=1e-6)

    # Anti-correlated bands yield negative Stetson J.
    w2_anti = [10.8 - 0.03 * (i / 2.0) for i in range(20)]
    sj_anti = compute_stetson_j(w1_mags, errs, w2_anti, errs)
    assert sj_anti is not None and sj_anti < -2.0

    # Fewer than 2 epochs returns None.
    assert compute_stetson_j([11.0], [0.02], [10.8], [0.02]) is None
    assert compute_linear_slope_mag_yr([56700.0], [11.0], [0.02]) is None


def test_empirical_percentile_rank_and_summary_evaluation() -> None:
    ctrl_j = [-0.20 + 0.006 * i for i in range(100)]  # max ~ 0.394
    ctrl_slope = [0.0005 * i for i in range(100)]  # max ~ 0.0495
    assert empirical_percentile_rank(0.55, ctrl_j) == pytest.approx(100.0)
    assert empirical_percentile_rank(-1.0, ctrl_j) == pytest.approx(0.0)

    payload = VariabilityPayload(
        stetson_j_w1_w2=0.82,
        w1_slope_mag_yr=-0.06,
        w2_slope_mag_yr=-0.055,
        baseline_years=10.5,
        n_epochs_clean=240,
        n_paired_epochs=230,
        control_ref=VariabilityControlRef(
            stetson_j_samples=ctrl_j,
            w1_abs_slope_samples=ctrl_slope,
            w2_abs_slope_samples=ctrl_slope,
        ),
        gaia_phot_variable_flag="VARIABLE",
        gaia_vari_rotation_modulation=True,
    )
    res = evaluate_variability(payload)
    assert res.is_stetson_j_p99 is True
    assert res.variability_dust_claim_vetoed is False
    assert res.gaia_youth_activity_correlate is True
    assert res.stetson_j_pct == pytest.approx(100.0)
    assert res.w1_slope_pct == pytest.approx(100.0)
    assert res.w2_slope_pct == pytest.approx(100.0)
    assert "VAR_STETSON_J_P99" in res.flags
    assert "VAR_GAIA_YOUTH_ACTIVITY_CORRELATE" in res.flags
    assert "VAR_GAIA_ROTATION_MODULATION_CORRELATE" in res.flags
    assert "VAR_EB_NON_DUST" not in res.flags
    # Never emit formal per-epoch slope sigmas.
    assert not any("sigma" in k or "slope_err" in k for k in res.metrics)


def test_variability_raw_epochs_and_eb_non_dust_veto(tmp_path: Path) -> None:
    epochs = [
        VariabilityEpoch(
            mjd=56700.0 + i * 182.625,
            w1_mag=11.0 + 0.02 * (i / 2.0),
            w1_err=0.02,
            w2_mag=10.7 + 0.02 * (i / 2.0),
            w2_err=0.02,
        )
        for i in range(16)
    ]
    payload = VariabilityPayload(
        epochs=epochs,
        gaia_phot_variable_flag="VARIABLE",
        gaia_vari_eclipsing_binary=True,
    )
    (tmp_path / "variability.json").write_text(
        json.dumps(payload.model_dump(mode="json", exclude_none=True)),
        encoding="utf-8",
    )
    loaded = load_variability(tmp_path)
    assert loaded is not None
    res = evaluate_variability(loaded)
    assert res.n_epochs_clean == 16
    assert res.n_paired_epochs == 16
    assert res.baseline_years == pytest.approx(7.5, rel=1e-3)
    assert res.w1_slope_mag_yr == pytest.approx(0.02, rel=1e-6)
    assert res.is_stetson_j_p99 is True
    assert res.variability_dust_claim_vetoed is True
    assert "VAR_STETSON_J_P99" in res.flags
    assert "VAR_EB_NON_DUST" in res.flags
    assert res.metrics["variability_dust_claim_vetoed"] == 1.0

    # VarWISE EB class and Gaia DR4 best_class="ECL" both trigger VAR_EB_NON_DUST.
    eb_varwise = evaluate_variability(
        VariabilityPayload(stetson_j_w1_w2=0.2, n_epochs_clean=50, varwise_class="EB")
    )
    assert eb_varwise.variability_dust_claim_vetoed is True
    assert "VAR_EB_NON_DUST" in eb_varwise.flags

    eb_gaia_ecl = evaluate_variability(
        VariabilityPayload(
            stetson_j_w1_w2=0.9,
            n_epochs_clean=80,
            baseline_years=10.0,
            gaia_phot_variable_flag="VARIABLE",
            gaia_phot_variable_best_class="ECL",
            gaia_phot_variable_score=0.999992,
            gaia_vari_eclipsing_binary=False,
        )
    )
    assert eb_gaia_ecl.variability_dust_claim_vetoed is True
    assert "VAR_EB_NON_DUST" in eb_gaia_ecl.flags
    assert eb_gaia_ecl.metrics["gaia_phot_variable_score"] == pytest.approx(0.999992)

    # Insufficient epochs suppresses VAR_STETSON_J_P99.
    sparse = evaluate_variability(
        VariabilityPayload(
            stetson_j_w1_w2=1.5,
            n_epochs_clean=4,
            baseline_years=0.5,
            min_epochs_for_flag=10,
        )
    )
    assert sparse.is_stetson_j_p99 is False
    assert "VAR_STETSON_J_P99" not in sparse.flags
    assert load_variability(tmp_path / "missing") is None


def test_frozen_stetson_j_p99_precedence_over_discrete_sample_rank() -> None:
    # N=249 discrete control samples where 3 tail samples sit above the candidate
    # (rank 246/249 = 98.795% < 99.0%) while candidate exceeds frozen np.percentile p99.
    samples = [0.001 * i for i in range(246)] + [0.32, 0.35, 0.40]
    res = evaluate_variability(
        VariabilityPayload(
            stetson_j_w1_w2=0.305175,
            n_epochs_clean=120,
            baseline_years=10.2,
            control_ref=VariabilityControlRef(
                stetson_j_samples=samples,
                stetson_j_p99=0.285516,
            ),
        )
    )
    assert res.stetson_j_pct is not None and res.stetson_j_pct < 99.0
    assert res.is_stetson_j_p99 is True
    assert "VAR_STETSON_J_P99" in res.flags

    # Below frozen p99 stays False.
    below = evaluate_variability(
        VariabilityPayload(
            stetson_j_w1_w2=0.280000,
            n_epochs_clean=120,
            baseline_years=10.2,
            control_ref=VariabilityControlRef(
                stetson_j_samples=samples,
                stetson_j_p99=0.285516,
            ),
        )
    )
    assert below.is_stetson_j_p99 is False
    assert "VAR_STETSON_J_P99" not in below.flags


def test_mad_clipping_rejects_cosmic_ray_spikes_and_preserves_trends() -> None:
    # 40 epochs over ~10 yr with true +0.005 mag/yr drift plus one unflagged 6.0 mag spike.
    mjds = [56700.0 + i * 91.3125 for i in range(40)]
    w1_mags = [11.0 + 0.005 * (i * 0.25) for i in range(40)]
    w2_mags = [10.8 + 0.005 * (i * 0.25) for i in range(40)]
    errs = [0.02] * 40
    w2_spiked = list(w2_mags)
    w2_spiked[-1] += 6.0

    # Without MAD clipping, the 6 mag spike severely corrupts the linear slope (~18x inflation).
    unclipped_slope = compute_linear_slope_mag_yr(mjds, w2_spiked, errs, mad_clip_sigma=None)
    assert unclipped_slope is not None and abs(unclipped_slope) > 0.08

    # Default 5-sigma MAD clipping rejects the cosmic-ray spike and recovers +0.005 mag/yr.
    clipped_slope = compute_linear_slope_mag_yr(mjds, w2_spiked, errs)
    assert clipped_slope == pytest.approx(0.005, abs=1e-6)

    # Stetson J also rejects simultaneous cosmic-ray spikes cleanly.
    w1_spiked = list(w1_mags)
    w1_spiked[-1] += 6.0
    sj_clean = compute_stetson_j(w1_mags[:-1], errs[:-1], w2_mags[:-1], errs[:-1])
    sj_spiked = compute_stetson_j(w1_spiked, errs, w2_spiked, errs)
    assert sj_clean is not None and sj_spiked == pytest.approx(sj_clean, rel=1e-6)

    # evaluate_variability recomputes from MAD-clipped epochs even if stale summaries exist.
    epochs = [
        VariabilityEpoch(
            mjd=mjds[i],
            w1_mag=w1_mags[i],
            w1_err=errs[i],
            w2_mag=w2_spiked[i],
            w2_err=errs[i],
        )
        for i in range(40)
    ]
    res = evaluate_variability(
        VariabilityPayload(
            stetson_j_w1_w2=9.5,
            w2_slope_mag_yr=-0.269,
            epochs=epochs,
        )
    )
    assert res.n_epochs_clipped == 1
    assert res.n_paired_epochs == 39
    assert res.w1_slope_mag_yr == pytest.approx(0.005, abs=1e-6)
    assert res.w2_slope_mag_yr == pytest.approx(0.005, abs=1e-6)
    assert res.metrics["n_epochs_clipped"] == 1.0
    assert not any("sigma" in k or "slope_err" in k for k in res.metrics)

    # Clean ramp has zero clipped points.
    mask = mad_clip_mask(w1_mags, sigma=5.0, min_scale=0.02)
    assert bool(mask.all()) is True
