"""Fast offline unit tests for host limits, calibrated staging, fitter, health gate, and UI log."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import (
    CandidateRecord,
    FetchStatus,
    SandboxBatchRequest,
    SandboxBatchResult,
    SurveyPayload,
)
from astrav.core.settings import AstraSettings, StorageSettings, SurveySettings
from astrav.guardrails import ASTROMETRY_FILE, BLEND_FILE, PHOTOMETRY_FILE, VARIABILITY_FILE
from astrav.guardrails.cli import run_batch as run_plane_b_batch
from astrav.pipeline.calibration import (
    WISE_SNR3_PH_QUAL,
    ControlCalibrationSample,
    clopper_pearson_interval,
    clopper_pearson_upper_bound,
    extract_calibration_samples,
    fit_calibration_reference,
    fit_color_locus,
    fit_residual_dipole_g_bins,
    is_wise_detection,
    load_calibration_reference,
    save_calibration_reference,
    summarize_false_positive_rate,
)
from astrav.pipeline.harvest import harvest_batch
from astrav.pipeline.runtime import (
    CONSERVATIVE_HOST_LIMITS,
    DEFAULT_CONSERVATIVE_HOST_RATE_PER_S,
    DEFAULT_CONSERVATIVE_HOST_SLOTS,
    build_runtime,
    build_survey_client,
)
from astrav.pipeline.staging import (
    SUB_SOURCE_HEALTH_GATE_FILE,
    SubSourceHealthGateError,
    check_sub_source_health,
    classify_calibrated_disposition,
    execute_plane_b_batch,
    stage_plane_b_batch,
    summarize_sub_source_health,
)
from astrav.stores.artifacts import LocalArtifactStore
from astrav.stores.state_sqlite import InProcessRateLimitLease, SqliteStateStore
from astrav.surveys.client import SurveyClient
from astrav.surveys.moc_router import MocSurveyRouter
from astrav.ui.data import (
    append_human_decision,
    load_human_decisions,
    load_review_summary,
    resolve_decisions_log_path,
)

pytestmark = pytest.mark.unit


class _FastInProcessSandboxRunner:
    """Zero-PNG in-process ``SandboxRunner`` double keeping unit tests sub-second."""

    def run_batch(self, request: SandboxBatchRequest) -> SandboxBatchResult:
        out_dir = Path(request.output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "_req" / "batch.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(request.to_strict_json() + "\n", encoding="utf-8")
        run_plane_b_batch(manifest_path, out_dir, contact_sheets=False)
        return SandboxBatchResult.model_validate_json(
            (out_dir / "result.json").read_text(encoding="utf-8")
        )

    def container_digest(self) -> str:
        return "in-process:calibrated-test"


class _ClosingArchiveSpy:
    """Offline ``ArchiveClient`` spy recording ``aclose()`` invocations."""

    def __init__(self) -> None:
        self.aclose_count = 0

    async def aclose(self) -> None:
        self.aclose_count += 1

    async def query_tap(
        self,
        endpoint: str,
        adql: str,
        *,
        maxrec: int,
        timeout_s: float = 30.0,
    ) -> tuple[FetchStatus, list[dict[str, Any]]]:
        _ = (endpoint, adql, maxrec, timeout_s)
        return FetchStatus.OK, []

    async def fetch_bytes(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        timeout_s: float = 30.0,
    ) -> tuple[FetchStatus, bytes]:
        _ = (url, params, timeout_s)
        return FetchStatus.EMPTY_VERIFIED, b""


class _NoopPlugin:
    name = "gaia_dr4"
    host = "gea.esac.esa.int"

    async def fetch(
        self,
        candidate: CandidateRecord,
        client: SurveyClientProtocol,
    ) -> SurveyPayload:
        _ = client
        return SurveyPayload(
            survey_name=self.name,
            candidate_id=candidate.candidate_id,
            status=FetchStatus.OK,
            row_count=1,
            records=[{"phot_g_mean_mag": 14.2, "bp_rp": 0.85}],
        )


def test_conservative_per_host_limits_and_unlisted_defaults(tmp_path: Path) -> None:
    """Host rate leases and ``SurveyClient`` enforce conservative slots (never 32)."""
    irsa_slots, irsa_rate = CONSERVATIVE_HOST_LIMITS["irsa.ipac.caltech.edu"]
    assert 3 <= irsa_slots <= 4
    assert irsa_rate <= 4.0

    cadc_slots, _ = CONSERVATIVE_HOST_LIMITS["ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca"]
    assert 2 <= cadc_slots <= 3

    casda_slots, _ = CONSERVATIVE_HOST_LIMITS["casda.csiro.au"]
    assert 2 <= casda_slots <= 3

    gaia_slots, _ = CONSERVATIVE_HOST_LIMITS["gea.esac.esa.int"]
    assert 1 <= gaia_slots <= 3

    assert 1 <= DEFAULT_CONSERVATIVE_HOST_SLOTS <= 4
    assert DEFAULT_CONSERVATIVE_HOST_RATE_PER_S <= 4.0

    settings = AstraSettings(
        storage=StorageSettings(
            artifact_uri=f"file://{(tmp_path / 'runs').as_posix()}",
            sqlite_path=str(tmp_path / "runs" / "astrav.db"),
            cache_dir=str(tmp_path / "cache"),
        ),
        surveys=SurveySettings(gaia_max_concurrent_jobs=5),
    )
    runtime = build_runtime(settings, run_id="limits_test", initialize_store=False)
    try:
        assert runtime.survey_client.max_concurrent_jobs_per_host <= 4
        assert isinstance(runtime.rate_limit_lease, InProcessRateLimitLease)
        lease = runtime.rate_limit_lease
        # Gaia must remain capped at <= 3 even when settings ask for 5.
        gaia_sem, _ = lease._get_controls("gea.esac.esa.int")
        assert gaia_sem._value <= 3
        irsa_sem, _ = lease._get_controls("irsa.ipac.caltech.edu")
        assert 3 <= irsa_sem._value <= 4
        cadc_sem, _ = lease._get_controls("ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca")
        assert 2 <= cadc_sem._value <= 3
        casda_sem, _ = lease._get_controls("casda.csiro.au")
        assert 2 <= casda_sem._value <= 3
        unlisted_sem, _ = lease._get_controls("unlisted.archive.example.org")
        assert 1 <= unlisted_sem._value <= 4

        standalone_client = build_survey_client(settings)
        assert standalone_client.max_concurrent_jobs_per_host <= 4
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_survey_client_aclose_lifecycle_on_harvest_and_runtime(tmp_path: Path) -> None:
    """``harvest_batch`` and ``PipelineRuntime.aclose()`` close ``SurveyClient`` cleanly."""
    art = LocalArtifactStore(tmp_path / "runs")
    state = SqliteStateStore(
        tmp_path / "runs" / "astrav.db", run_id="close_run", artifact_store=art
    )
    state.initialize()
    state.connection.execute("PRAGMA synchronous = OFF")

    spy = _ClosingArchiveSpy()
    client = SurveyClient(archive_client=spy, cache_dir=tmp_path / "cache")
    cand = CandidateRecord(candidate_id="C_CLOSE_1", ra_deg=120.0, dec_deg=15.0)
    try:
        await harvest_batch(
            run_id="close_run",
            candidates=[cand],
            plugins=[_NoopPlugin()],
            survey_client=client,
            artifact_store=art,
            state_store=state,
            router=MocSurveyRouter(),
        )
        assert spy.aclose_count == 1
    finally:
        state.close()

    settings = AstraSettings(
        storage=StorageSettings(
            artifact_uri=f"file://{(tmp_path / 'runs2').as_posix()}",
            sqlite_path=str(tmp_path / "runs2" / "astrav.db"),
            cache_dir=str(tmp_path / "cache2"),
        )
    )
    rt = build_runtime(settings, run_id="rt_aclose", initialize_store=False)
    rt_spy = _ClosingArchiveSpy()
    rt.survey_client.archive_client = rt_spy
    async with rt:
        pass
    assert rt_spy.aclose_count == 1


def test_control_only_calibration_fitter_and_anti_leakage_guards() -> None:
    """``fit_calibration_reference`` fits control-only references and blocks holdout leaks."""
    samples: list[ControlCalibrationSample] = []
    for i in range(40):
        bprp = 0.55 + 0.02 * i
        w1 = 12.5 + 0.02 * (i % 5)
        ks = w1 + (0.03 + 0.04 * (bprp - 0.55))
        w2 = ks - (0.02 + 0.02 * (bprp - 0.55))
        w3 = w1 - (0.04 + 0.03 * bprp) if i % 2 == 0 else None
        samples.append(
            ControlCalibrationSample(
                candidate_id=f"CTRL_{i:04d}",
                source_catalog="gaia_dr4_control_500",
                split="calibrate",
                bp_rp=round(bprp, 4),
                g_mag=13.2 + 0.06 * i,
                ks_mag=round(ks, 4),
                w1_mag=round(w1, 4),
                w2_mag=round(w2, 4),
                w3_mag=round(w3, 4) if w3 is not None else None,
                residual_peak_snr=2.0 + 0.08 * i,
                stetson_j_w1_w2=-0.10 + 0.01 * i,
                w1_slope_mag_yr=0.001 * ((i % 7) - 3),
                w2_slope_mag_yr=0.0015 * ((i % 5) - 2),
                baseline_years=10.1,
                n_epochs_clean=240,
            )
        )

    ref_a = fit_calibration_reference(samples, n_color_knots=4, n_dipole_g_bins=3)
    ref_b = fit_calibration_reference(list(reversed(samples)), n_color_knots=4, n_dipole_g_bins=3)
    assert ref_a.model_dump(mode="json") == ref_b.model_dump(mode="json")
    assert len(ref_a.color_locus.knots) == 4
    assert len(ref_a.residual_dipole_g_bins) == 3
    assert len(ref_a.variability_control_ref.stetson_j_samples) == 40
    assert ref_a.variability_control_ref.stetson_j_p99 is not None
    assert ref_a.variability_control_ref.w1_abs_slope_p99 is not None
    assert ref_a.variability_control_ref.w2_abs_slope_p99 is not None
    assert ref_a.cohort_summary is not None
    assert ref_a.cohort_summary.n_controls == 40
    assert ref_a.cohort_summary.n_w3_detected_stars == 20

    # Reject validation split leakage.
    bad_val = [*samples[:5], samples[5].model_copy(update={"split": "validate"})]
    with pytest.raises(ValueError, match="Holdout split"):
        fit_calibration_reference(bad_val)

    # Reject CH53 target leakage.
    bad_ch = [*samples[:5], samples[5].model_copy(update={"candidate_id": "CH24_39"})]
    with pytest.raises(ValueError, match="Target star"):
        fit_calibration_reference(bad_ch)

    # Reject excess-enriched control catalog leakage into clean locus fitting.
    bad_exc = [
        *samples[:5],
        samples[5].model_copy(update={"source_catalog": "gaia_dr4_control_excess_150"}),
    ]
    with pytest.raises(ValueError, match="Excess-enriched"):
        fit_calibration_reference(bad_exc)


def test_clopper_pearson_exact_binomial_bounds() -> None:
    """Clopper-Pearson bounds match exact Beta quantiles for k=0 and k>0."""
    zero_one_sided = clopper_pearson_upper_bound(0, 250, confidence=0.95, one_sided=True)
    assert zero_one_sided == pytest.approx(1.0 - 0.05 ** (1.0 / 250.0), rel=1e-9)

    lo_two, hi_two = clopper_pearson_interval(0, 250, confidence=0.95)
    assert lo_two == 0.0
    assert hi_two == pytest.approx(1.0 - 0.025 ** (1.0 / 250.0), rel=1e-9)
    assert clopper_pearson_upper_bound(0, 250, confidence=0.95, one_sided=False) == pytest.approx(
        hi_two
    )
    assert clopper_pearson_upper_bound(250, 250, confidence=0.95) == 1.0

    summary = summarize_false_positive_rate(2, 250, confidence=0.95)
    assert summary.rate == pytest.approx(0.008)
    assert 0.008 < summary.upper_one_sided < summary.upper_two_sided < 0.04

    with pytest.raises(ValueError, match="0 <= k <= n"):
        clopper_pearson_upper_bound(-1, 10)
    with pytest.raises(ValueError, match="0 <= k <= n"):
        clopper_pearson_upper_bound(11, 10)
    with pytest.raises(ValueError, match="confidence"):
        clopper_pearson_upper_bound(0, 10, confidence=1.0)


def test_sub_source_health_gate_ignores_not_run_and_flags_over_20pct() -> None:
    """``check_sub_source_health`` ignores ``NOT_RUN`` disabled archives and gates ``> 20%``."""
    healthy_payloads: list[dict[str, Any]] = [
        {
            "gaia_dr4": {"status": "OK"},
            "neowise": {"status": "OK"},
            "legacy_dr10": {
                "status": "OK",
                "records": [
                    {
                        "tier_statuses": {
                            "hst_jwst": "NOT_RUN",
                            "euclid_dr1": "OK",
                            "legacy_dr10": "OK",
                        }
                    }
                ],
            },
            "vetting": {
                "status": "EMPTY_VERIFIED",
                "records": [
                    {
                        "sub_statuses": {
                            "5xmm_dr15": "NOT_RUN",
                            "vsx": "NOT_RUN",
                            "simbad": "OK",
                            "skybot": "EMPTY_VERIFIED",
                            "ads": "EMPTY_VERIFIED",
                        }
                    }
                ],
            },
        }
        for _ in range(5)
    ]
    # Inject 1/5 (20.0%) transient failure on simbad -> still <= 20% threshold, must pass.
    healthy_payloads[0]["vetting"]["records"][0]["sub_statuses"]["simbad"] = "TIMEOUT_UNVERIFIED"
    ok_report = check_sub_source_health(
        healthy_payloads, max_failure_rate=0.20, raise_on_failure=True
    )
    assert ok_report.passed is True
    assert set(ok_report.ignored_not_run_sources) == {
        "legacy_dr10.hst_jwst",
        "vetting.5xmm_dr15",
        "vetting.vsx",
    }
    assert ok_report.enabled_sources["vetting.simbad"] == pytest.approx(0.20)
    assert ok_report.failing_sources == {}

    # Inject a 2nd failure (2/5 = 40.0% > 20%) -> must fail and raise SubSourceHealthGateError.
    healthy_payloads[1]["vetting"]["records"][0]["sub_statuses"]["simbad"] = "CLIENT_ERROR"
    bad_report = check_sub_source_health(healthy_payloads, max_failure_rate=0.20)
    assert bad_report.passed is False
    assert bad_report.failing_sources == {"vetting.simbad": pytest.approx(0.40)}
    with pytest.raises(SubSourceHealthGateError, match=r"vetting\.simbad=40\.0%"):
        check_sub_source_health(healthy_payloads, max_failure_rate=0.20, raise_on_failure=True)


def test_calibrated_staging_variability_handoff_and_plane_b_execution(tmp_path: Path) -> None:
    """Calibrated staging wires ``photometry.json``, ``blend.json``, and ``variability.json``."""
    art = LocalArtifactStore(tmp_path / "runs")
    blobs = tmp_path / "blobs"
    blobs.mkdir(parents=True)

    yy, xx = np.indices((24, 24), dtype=np.float32)
    psf = (100.0 + 700.0 * np.exp(-((xx - 11.5) ** 2 + (yy - 11.5) ** 2) / (2.0 * 1.6**2))).astype(
        np.float32
    )
    opt_hdu = fits.PrimaryHDU(psf)
    opt_hdu.header["CDELT1"] = -0.262 / 3600.0
    opt_hdu.header["CDELT2"] = 0.262 / 3600.0
    opt_fits = blobs / "opt.fits"
    opt_hdu.writeto(opt_fits)

    resid_arr = (((7 * xx + 11 * yy) % 9) - 4).astype(np.float32)
    resid_hdu = fits.PrimaryHDU(resid_arr)
    resid_hdu.header["PIXSCALE"] = 0.262
    resid_fits = blobs / "resid.fits"
    resid_hdu.writeto(resid_fits)

    # Fit a frozen calibration reference from 4 clean synthetic calibration controls.
    ctrl_cands: list[CandidateRecord] = []
    ctrl_run = "ctrl_cal_run"
    for idx in range(4):
        cid = f"CTRL_CAL_{idx:02d}"
        bprp = 0.70 + 0.03 * idx
        cand_c = CandidateRecord(
            candidate_id=cid,
            ra_deg=100.0 + idx * 0.1,
            dec_deg=10.0,
            source_catalog="gaia_dr4_control_500",
            metadata={"split": "calibrate", "ks_m": 12.54},
        )
        ctrl_cands.append(cand_c)
        art.write_json(
            ctrl_run,
            f"{cid}/raw/gaia_dr4.json",
            {"status": "OK", "records": [{"phot_g_mean_mag": 14.0 + 0.1 * idx, "bp_rp": bprp}]},
        )
        art.write_json(
            ctrl_run,
            f"{cid}/raw/neowise.json",
            {
                "status": "OK",
                "records": [
                    {
                        "w1mpro": 12.50,
                        "w1sigmpro": 0.025,
                        "w2mpro": 12.52,
                        "w2sigmpro": 0.030,
                        "w3mpro": 12.48,
                        "w3sigmpro": 0.080,
                        "ph_qual": "AABU",
                        "lightcurve_stats": {
                            "n_epochs_clean": 180,
                            "baseline_years": 10.2,
                            "w1_slope_mag_yr": 0.0005 * (idx - 6),
                            "w2_slope_mag_yr": -0.0004 * (idx - 6),
                            "stetson_j_w1_w2": -0.05 + 0.015 * idx,
                        },
                    }
                ],
            },
        )
        art.write_json(
            ctrl_run,
            f"{cid}/raw/legacy_dr10.json",
            {
                "status": "OK",
                "records": [{"optical_tier": "legacy_dr10", "has_residual": True}],
                "artifacts": {"optical_fits": str(opt_fits), "residual_fits": str(resid_fits)},
            },
        )

    ctrl_stage_in = tmp_path / "runs" / ctrl_run / "stage_in"
    stage_plane_b_batch(
        run_id=ctrl_run,
        candidates=ctrl_cands,
        artifact_store=art,
        input_dir=ctrl_stage_in,
        output_dir=tmp_path / "runs" / ctrl_run / "stage_out",
    )
    extracted = extract_calibration_samples(
        ctrl_cands, art, ctrl_run, staged_input_dir=ctrl_stage_in
    )
    frozen_ref = fit_calibration_reference(
        extracted, n_color_knots=2, n_dipole_g_bins=2, min_bin_points=2
    )
    frozen_path = save_calibration_reference(frozen_ref, tmp_path / "frozen_cal.json")
    reloaded_ref = load_calibration_reference(frozen_path)
    assert reloaded_ref == frozen_ref

    # Stage an evolving EDD candidate with DR4 NSS acceleration, rotation, and active otype.
    target_run = "target_cal_run"
    target = CandidateRecord(
        candidate_id="EDD_CAND_01",
        ra_deg=150.0,
        dec_deg=-15.0,
        source_catalog="contardo_hogg_2024",
        metadata={
            "j_m": 12.90,
            "j_msigcom": 0.025,
            "h_m": 12.60,
            "h_msigcom": 0.025,
            "ks_m": 12.54,
            "ks_msigcom": 0.025,
        },
    )
    art.write_json(
        target_run,
        "EDD_CAND_01/raw/gaia_dr4.json",
        {
            "status": "OK",
            "records": [
                {
                    "ra": 150.0,
                    "dec": -15.0,
                    "ref_epoch": 2017.5,
                    "parallax": 2.5,
                    "parallax_error": 0.03,
                    "phot_g_mean_mag": 14.1,
                    "phot_bp_mean_mag": 14.4,
                    "phot_rp_mean_mag": 13.58,
                    "bp_rp": 0.82,
                    "ruwe": 1.05,
                    "ipd_frac_multi_peak": 0.0,
                    "has_nss_two_body_orbit": False,
                    "has_nss_acceleration_astro": True,
                    "gaia_phot_variable_flag": "VARIABLE",
                    "has_vari_eclipsing_binary": False,
                    "has_vari_rotation_modulation": True,
                    "neighbor_count_3arcsec": 0,
                    "neighbor_flux_ratio_3arcsec": 0.0,
                }
            ],
        },
    )
    art.write_json(
        target_run,
        "EDD_CAND_01/raw/neowise.json",
        {
            "status": "OK",
            "records": [
                {
                    "allwise": {
                        "ra": 150.0,
                        "dec": -15.0,
                        "w1mpro": 12.10,
                        "w1sigmpro": 0.023,
                        "w2mpro": 11.40,
                        "w2sigmpro": 0.022,
                        "w3mpro": 8.90,
                        "w3sigmpro": 0.030,
                        "w4mpro": 7.10,
                        "w4sigmpro": None,
                        "cc_flags": "000D",
                        "ext_flg": 0,
                        "ph_qual": "AAAU",
                    },
                    "ph_qual": "AAAU",
                    "cc_flags": "000D",
                    "ext_flg": 0,
                    "w4_cirrus_2arcmin_variance": 9.5,
                    "stetson_j_w1_w2": 2.45,
                    "w1_slope_mag_yr": -0.025,
                    "w2_slope_mag_yr": -0.031,
                    "lightcurve_stats": {
                        "n_epochs_clean": 220,
                        "n_paired_epochs": 215,
                        "baseline_years": 10.4,
                        "stetson_j_w1_w2": 2.45,
                        "w1_slope_mag_yr": -0.025,
                        "w2_slope_mag_yr": -0.031,
                    },
                }
            ],
        },
    )
    art.write_json(
        target_run,
        "EDD_CAND_01/raw/legacy_dr10.json",
        {
            "status": "OK",
            "records": [
                {
                    "best_tier": "legacy_dr10",
                    "optical_tier": "legacy_dr10",
                    "has_residual": True,
                    "tier_statuses": {"hst_jwst": "NOT_RUN", "legacy_dr10": "OK"},
                }
            ],
            "artifacts": {"optical_fits": str(opt_fits), "residual_fits": str(resid_fits)},
        },
    )
    art.write_json(
        target_run,
        "EDD_CAND_01/raw/vetting.json",
        {
            "status": "OK",
            "records": [
                {
                    "simbad_otypes": ["RotV*"],
                    "sub_statuses": {"5xmm_dr15": "NOT_RUN", "vsx": "NOT_RUN", "simbad": "OK"},
                }
            ],
        },
    )

    t_in = tmp_path / "runs" / target_run / "sandbox_in"
    t_out = tmp_path / "runs" / target_run / "sandbox_out"
    req = stage_plane_b_batch(
        run_id=target_run,
        candidates=[target],
        artifact_store=art,
        input_dir=t_in,
        output_dir=t_out,
        calibration_ref=frozen_path,
        enforce_health_gate=True,
    )

    cand_dir = t_in / "EDD_CAND_01"
    phot_json = json.loads((cand_dir / PHOTOMETRY_FILE).read_text(encoding="utf-8"))
    assert phot_json["calibration_mode"] is True
    assert len(phot_json["color_locus"]["knots"]) == 2
    assert (cand_dir / ASTROMETRY_FILE).is_file()

    blend_json = json.loads((cand_dir / BLEND_FILE).read_text(encoding="utf-8"))
    assert blend_json["calibrated_veto_mode"] is True
    assert blend_json["wise_ph_qual"] == "AAAU"
    assert blend_json["gaia_g_mag"] == pytest.approx(14.1)
    assert blend_json["gaia_nss_two_body_orbit"] is False
    assert blend_json["gaia_nss_acceleration_astro"] is True
    assert blend_json["gaia_vari_rotation_modulation"] is True
    assert blend_json["gaia_vari_eclipsing_binary"] is False
    assert blend_json["simbad_otype"] == "RotV*"
    assert blend_json["excess_band"] == "W3"
    assert blend_json["excess_snr"] > 10.0
    assert blend_json["w3_excess_snr"] > 10.0
    assert blend_json["excess_flux_err_mjy"] > 0.0
    assert "optical_pixel_scale_arcsec" not in blend_json
    assert "residual_pixel_scale_arcsec" not in blend_json
    assert "optical_secondary_peaks_in_6as" not in blend_json
    assert len(blend_json["residual_dipole_g_bins"]) == 2

    with fits.open(cand_dir / "ls_dr10.fits.fz") as hdul:
        assert hdul[1].header["PIXSCALE"] == pytest.approx(0.262, rel=1e-3)
    with fits.open(cand_dir / "ls_dr10_resid.fits.fz") as hdul:
        assert hdul[1].header["PIXSCALE"] == pytest.approx(0.262, rel=1e-3)

    var_json = json.loads((cand_dir / VARIABILITY_FILE).read_text(encoding="utf-8"))
    assert var_json["stetson_j_w1_w2"] == pytest.approx(2.45)
    assert var_json["w1_slope_mag_yr"] == pytest.approx(-0.025)
    assert var_json["w2_slope_mag_yr"] == pytest.approx(-0.031)
    assert var_json["baseline_years"] == pytest.approx(10.4)
    assert var_json["n_epochs_clean"] == 220
    assert var_json["n_paired_epochs"] == 215
    assert var_json["gaia_phot_variable_flag"] == "VARIABLE"
    assert var_json["gaia_vari_eclipsing_binary"] is False
    assert var_json["gaia_vari_rotation_modulation"] is True
    assert len(var_json["control_ref"]["stetson_j_samples"]) == 4

    gate_saved = art.read_json(art.resolve_uri(target_run, SUB_SOURCE_HEALTH_GATE_FILE))
    assert gate_saved["passed"] is True

    packets, _ = execute_plane_b_batch(req, _FastInProcessSandboxRunner())
    pkt = packets["EDD_CAND_01"]
    # Undetected W4 cc_flags='D' ('U') and W3 excess SNR > 3 override W4 cirrus -> 0 hard vetoes.
    assert all(not r.triggered_mimic for r in pkt.falsifier_results)
    assert "sed_grid_bic:EXCESS_REQUIRED" in pkt.flags
    assert "sed_grid_bic:COLOR_LOCUS_EXCESS" in pkt.flags
    assert "hotdog_blend_prior:SOFT_GAIA_NSS_ORBIT" in pkt.flags
    assert "hotdog_blend_prior:SOFT_GAIA_ROTATION_MODULATION" in pkt.flags
    assert "hotdog_blend_prior:SOFT_SIMBAD_ACTIVE_OTYPE" in pkt.flags
    assert "variability:VAR_STETSON_J_P99" in pkt.flags
    assert "variability:VAR_GAIA_YOUTH_ACTIVITY_CORRELATE" in pkt.flags
    assert pkt.metrics["variability.stetson_j_pct"] == pytest.approx(100.0)


def test_marimo_human_decision_logger_is_append_only_without_mutating_artifacts(
    tmp_path: Path,
) -> None:
    """``append_human_decision`` writes JSONL to ``runs/human_decisions/decisions.jsonl`` only."""
    runs_dir = tmp_path / "runs"
    pkt_dir = runs_dir / "run_01" / "CH24_39" / "tier15_physics"
    pkt_dir.mkdir(parents=True)
    pkt_file = pkt_dir / "evidence_packet.json"
    pkt_file.write_text('{"run_id": "run_01", "candidate": {"candidate_id": "CH24_39"}}\n')

    state = SqliteStateStore(runs_dir / "astrav.db", run_id="run_01")
    state.initialize()
    state.close()
    db_file = runs_dir / "astrav.db"

    pkt_sha_before = hashlib.sha256(pkt_file.read_bytes()).hexdigest()
    db_sha_before = hashlib.sha256(db_file.read_bytes()).hexdigest()

    rec1 = append_human_decision(
        candidate_id="CH24_39",
        label="variable_edd",
        reason="VISIR-confirmed EDD with Stetson J > p99 and clean optical stamp.",
        elapsed_minutes=2.5,
        runs_dir=runs_dir,
        recorded_utc="2026-12-13T22:00:00Z",
    )
    rec2 = append_human_decision(
        candidate_id="CH24_50",
        label="variable_edd",
        reason="Confirmed warm disk positive control.",
        elapsed_minutes=1.75,
        runs_dir=runs_dir,
    )

    log_path = resolve_decisions_log_path(runs_dir)
    assert log_path == runs_dir / "human_decisions" / "decisions.jsonl"
    assert log_path.is_file()

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert set(lines[0]) == {
        "candidate_id",
        "label",
        "reason",
        "elapsed_minutes",
        "recorded_utc",
    }
    assert lines[0]["candidate_id"] == "CH24_39"
    assert lines[0]["label"] == "variable_edd"
    assert lines[0]["elapsed_minutes"] == pytest.approx(2.5)
    assert lines[0]["recorded_utc"] == "2026-12-13T22:00:00Z"
    assert lines[1]["candidate_id"] == "CH24_50"

    loaded = load_human_decisions(runs_dir)
    assert loaded == [rec1, rec2]
    summary = load_review_summary(runs_dir)
    assert len(summary["human_decisions"]) == 2

    # Run artifacts and SQLite DB must remain bit-for-bit untouched.
    assert hashlib.sha256(pkt_file.read_bytes()).hexdigest() == pkt_sha_before
    assert hashlib.sha256(db_file.read_bytes()).hexdigest() == db_sha_before

    with pytest.raises(ValueError, match="candidate_id"):
        append_human_decision(
            candidate_id="   ",
            label="clean_edd",
            reason="invalid",
            elapsed_minutes=1.0,
            runs_dir=runs_dir,
        )


def test_nested_harvest_health_gate_and_cli_harvest_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nested ``harvest_batch`` payloads trigger ``check_sub_source_health`` in API and CLI."""
    from astrav.cli import main as cli_main

    timed_out = [
        [
            SurveyPayload(
                survey_name="gaia_dr4",
                candidate_id=f"C_{idx}",
                status=FetchStatus.TIMEOUT_UNVERIFIED,
                row_count=0,
                records=[],
            ),
            SurveyPayload(
                survey_name="neowise",
                candidate_id=f"C_{idx}",
                status=FetchStatus.TIMEOUT_UNVERIFIED,
                row_count=0,
                records=[],
            ),
        ]
        for idx in range(3)
    ]
    summary = summarize_sub_source_health(timed_out)
    assert summary["gaia_dr4"]["total"] == 3
    assert summary["gaia_dr4"]["failure_rate"] == pytest.approx(1.0)

    report = check_sub_source_health(timed_out, max_failure_rate=0.20)
    assert report.passed is False
    assert report.overall_enabled_requests == 6
    assert report.overall_enabled_failures == 6
    with pytest.raises(SubSourceHealthGateError, match=r"gaia_dr4=100\.0%"):
        check_sub_source_health(timed_out, max_failure_rate=0.20, raise_on_failure=True)

    table_csv = tmp_path / "cands.csv"
    table_csv.write_text("candidate_id,ra_deg,dec_deg\nC_0,10.0,5.0\n", encoding="utf-8")
    settings = AstraSettings(
        storage=StorageSettings(
            artifact_uri=f"file://{(tmp_path / 'runs').as_posix()}",
            sqlite_path=str(tmp_path / "runs" / "astrav.db"),
            cache_dir=str(tmp_path / "cache"),
        )
    )

    async def _fake_harvest_batch(**_: Any) -> dict[str, list[SurveyPayload]]:
        return {"C_0": timed_out[0]}

    monkeypatch.setattr(cli_main, "_load_settings", lambda *_, **__: settings)
    monkeypatch.setattr(cli_main, "harvest_batch", _fake_harvest_batch)
    with pytest.raises(SubSourceHealthGateError, match=r"gaia_dr4=100\.0%"):
        cli_main.harvest(
            table=table_csv,
            run_id="cli_gate_test",
            max_concurrency=1,
            moc_dir=tmp_path / "mocs",
            enforce_health_gate=True,
            profile=None,
        )


def test_falsy_zero_magnitudes_colors_and_coordinates_preserved(tmp_path: Path) -> None:
    """``0.0`` values in ``bp_rp``, magnitudes, RV, and ``(ra, dec)`` are never falsy-dropped."""
    art = LocalArtifactStore(tmp_path / "runs")
    run_id = "zero_preserve_run"
    cand = CandidateRecord(
        candidate_id="CTRL_ZERO_01",
        ra_deg=0.5,
        dec_deg=0.5,
        source_catalog="gaia_dr4_control_500",
        metadata={
            "split": "calibrate",
            "bp_rp": 1.65,
            "phot_g_mean_mag": 13.8,
            "radial_velocity_km_s": 42.5,
            "w1mpro": 12.1,
            "w2mpro": 12.0,
            "w3mpro": 11.9,
            "ks_m": 0.0,
        },
    )
    art.write_json(
        run_id,
        "CTRL_ZERO_01/raw/gaia_dr4.json",
        {
            "status": "OK",
            "records": [
                {
                    "ra": 0.0,
                    "dec": 0.0,
                    "ref_epoch": 2016.0,
                    "pmra": 0.0,
                    "pmdec": 0.0,
                    "radial_velocity": 0.0,
                    "phot_g_mean_mag": 0.0,
                    "phot_bp_mean_mag": 0.0,
                    "phot_rp_mean_mag": 0.0,
                    "bp_rp": 0.0,
                }
            ],
        },
    )
    art.write_json(
        run_id,
        "CTRL_ZERO_01/raw/neowise.json",
        {
            "status": "OK",
            "records": [
                {
                    "ph_qual": "AAAA",
                    "w1mpro": 0.0,
                    "w1sigmpro": 0.02,
                    "w2mpro": 0.0,
                    "w2sigmpro": 0.02,
                    "w3mpro": 0.0,
                    "w3sigmpro": 0.05,
                    "allwise": {"ra": 0.0, "dec": 0.0, "ph_qual": "AAAA"},
                    "lightcurve_stats": {
                        "n_epochs_clean": 120,
                        "baseline_years": 9.5,
                        "stetson_j_w1_w2": 0.0,
                        "w1_slope_mag_yr": 0.0,
                        "w2_slope_mag_yr": 0.0,
                    },
                }
            ],
        },
    )

    samples = extract_calibration_samples([cand], art, run_id)
    assert len(samples) == 1
    sample = samples[0]
    assert sample.bp_rp == pytest.approx(0.0)
    assert sample.g_mag == pytest.approx(0.0)
    assert sample.ks_mag == pytest.approx(0.0)
    assert sample.w1_mag == pytest.approx(0.0)
    assert sample.w2_mag == pytest.approx(0.0)
    assert sample.w3_mag == pytest.approx(0.0)

    cal_ref = fit_calibration_reference(
        [
            sample,
            sample.model_copy(update={"candidate_id": "CTRL_ZERO_02", "bp_rp": 0.4, "g_mag": 5.0}),
        ],
        n_color_knots=2,
        n_dipole_g_bins=1,
        min_bin_points=1,
    )
    in_dir = tmp_path / "stage_zero_in"
    stage_plane_b_batch(
        run_id=run_id,
        candidates=[cand],
        artifact_store=art,
        input_dir=in_dir,
        output_dir=tmp_path / "stage_zero_out",
        calibration_ref=cal_ref,
    )
    cand_dir = in_dir / "CTRL_ZERO_01"
    phot_doc = json.loads((cand_dir / PHOTOMETRY_FILE).read_text(encoding="utf-8"))
    astro_doc = json.loads((cand_dir / ASTROMETRY_FILE).read_text(encoding="utf-8"))
    blend_doc = json.loads((cand_dir / BLEND_FILE).read_text(encoding="utf-8"))
    assert phot_doc["bp_rp"] == pytest.approx(0.0)
    assert astro_doc["radial_velocity_km_s"] == pytest.approx(0.0)
    assert blend_doc["gaia_g_mag"] == pytest.approx(0.0)
    assert blend_doc["centroid_offset_arcsec"] == pytest.approx(0.0)


def test_eb_classification_and_euclid_mer_neighbor_forwarding(tmp_path: Path) -> None:
    """Gaia ``ECL``, VarWISE ``EW``, SIMBAD ``EB?``, and Euclid neighbors wire to Plane B."""
    art = LocalArtifactStore(tmp_path / "runs")
    run_id = "eb_euclid_run"
    ctrl_samples = [
        ControlCalibrationSample(
            candidate_id=f"CTRL_EB_{i}",
            source_catalog="gaia_dr4_control_500",
            split="calibrate",
            bp_rp=0.75 + 0.05 * i,
            g_mag=13.5 + 0.2 * i,
            ks_mag=12.0,
            w1_mag=11.96,
            w2_mag=11.98,
            w3_mag=11.92,
            residual_peak_snr=2.4 + 0.1 * i,
            stetson_j_w1_w2=0.02 * i,
            w1_slope_mag_yr=0.0005 * i,
            w2_slope_mag_yr=0.0006 * i,
            baseline_years=10.0,
            n_epochs_clean=200,
        )
        for i in range(4)
    ]
    cal_ref = fit_calibration_reference(
        ctrl_samples, n_color_knots=2, n_dipole_g_bins=2, min_bin_points=2
    )

    cand = CandidateRecord(
        candidate_id="CH24_26_LIKE",
        ra_deg=210.0,
        dec_deg=12.0,
        source_catalog="contardo_hogg_2024",
        metadata={"ks_m": 12.10, "varwise_class": "EW"},
    )
    art.write_json(
        run_id,
        "CH24_26_LIKE/raw/gaia_dr4.json",
        {
            "status": "OK",
            "records": [
                {
                    "ra": 210.0,
                    "dec": 12.0,
                    "phot_g_mean_mag": 13.7,
                    "bp_rp": 0.84,
                    "gaia_phot_variable_flag": "VARIABLE",
                    "gaia_phot_variable_best_class": "ECL",
                    "gaia_phot_variable_score": 0.999992,
                    "has_vari_eclipsing_binary": False,
                    "has_vari_rotation_modulation": False,
                }
            ],
        },
    )
    art.write_json(
        run_id,
        "CH24_26_LIKE/raw/neowise.json",
        {
            "status": "OK",
            "records": [
                {
                    "ph_qual": "AAAU",
                    "w1mpro": 11.95,
                    "w1sigmpro": 0.024,
                    "w2mpro": 11.30,
                    "w2sigmpro": 0.025,
                    "w3mpro": 9.10,
                    "w3sigmpro": 0.035,
                    "stetson_j_w1_w2": 4.20,
                    "lightcurve_stats": {
                        "n_epochs_clean": 210,
                        "n_paired_epochs": 205,
                        "baseline_years": 10.3,
                        "stetson_j_w1_w2": 4.20,
                    },
                }
            ],
        },
    )
    art.write_json(
        run_id,
        "CH24_26_LIKE/raw/legacy_dr10.json",
        {
            "status": "OK",
            "records": [
                {
                    "best_tier": "euclid_dr1",
                    "euclid_vis_det": True,
                    "euclid_mer_count": 2,
                    "euclid_mer_nearest_arcsec": 0.04,
                    "euclid_mer_neighbor_within_1p5arcsec": True,
                }
            ],
        },
    )
    art.write_json(
        run_id,
        "CH24_26_LIKE/raw/vetting.json",
        {"status": "OK", "records": [{"simbad_otypes": ["EB?"]}]},
    )

    in_dir = tmp_path / "eb_in"
    out_dir = tmp_path / "eb_out"
    req = stage_plane_b_batch(
        run_id=run_id,
        candidates=[cand],
        artifact_store=art,
        input_dir=in_dir,
        output_dir=out_dir,
        calibration_ref=cal_ref,
    )
    cand_dir = in_dir / "CH24_26_LIKE"
    var_doc = json.loads((cand_dir / VARIABILITY_FILE).read_text(encoding="utf-8"))
    blend_doc = json.loads((cand_dir / BLEND_FILE).read_text(encoding="utf-8"))
    assert var_doc["gaia_phot_variable_best_class"] == "ECL"
    assert var_doc["gaia_phot_variable_score"] == pytest.approx(0.999992)
    assert var_doc["varwise_is_eb"] is True
    assert var_doc["varwise_class"] == "EW"
    assert blend_doc["gaia_phot_variable_best_class"] == "ECL"
    assert blend_doc["gaia_phot_variable_score"] == pytest.approx(0.999992)
    assert blend_doc["varwise_is_eb"] is True
    assert blend_doc["simbad_otype"] == "EB?"
    assert blend_doc["euclid_mer_neighbor_within_1p5arcsec"] is True

    packets, _ = execute_plane_b_batch(req, _FastInProcessSandboxRunner())
    pkt = packets["CH24_26_LIKE"]
    assert "variability:VAR_EB_NON_DUST" in pkt.flags
    assert pkt.metrics["variability.variability_dust_claim_vetoed"] == pytest.approx(1.0)
    assert "hotdog_blend_prior:SOFT_GAIA_EB_VARIABILITY" in pkt.flags
    assert "hotdog_blend_prior:SOFT_SIMBAD_ACTIVE_OTYPE" in pkt.flags
    assert "hotdog_blend_prior:EUCLID_NEIGHBOR_1P5ARCSEC" in pkt.flags
    assert any(r.triggered_mimic for r in pkt.falsifier_results)


def test_unified_is_wise_detection_and_clean_w1_w3_locus_with_pm_fallback() -> None:
    """``is_wise_detection`` rejects upper limits and ``fit_color_locus`` keeps clean W3 stars."""
    from astrav.guardrails.photometry import (
        DEFAULT_LOCUS_W1_W3_SIGMA,
        interpolate_pecaut_mamajek,
    )
    from astrav.pipeline import staging as staging_mod

    assert staging_mod._is_wise_detection is is_wise_detection
    assert is_wise_detection("AABU", 2, 0.08) is True
    assert is_wise_detection("AAUU", 2, 0.05) is False
    assert is_wise_detection("AAXU", 2, 0.05) is False
    assert is_wise_detection("AACU", 2, 0.25, allowed_qual=WISE_SNR3_PH_QUAL) is False
    assert is_wise_detection("AABU", 2, 0.25, allowed_qual=WISE_SNR3_PH_QUAL) is True
    assert is_wise_detection(None, 2, 0.08, require_ph_qual=True) is False
    assert is_wise_detection(None, 2, 0.08, require_ph_qual=False) is True

    samples: list[ControlCalibrationSample] = []
    # Lower BP-RP bin (~0.70..0.85): 6 clean ph_qual[2] in ('A','B') photospheres + contaminated.
    for i in range(6):
        bprp = 0.70 + 0.025 * i
        pm = interpolate_pecaut_mamajek(bprp)
        w1 = 11.40
        samples.append(
            ControlCalibrationSample(
                candidate_id=f"CLEAN_BLUE_{i:02d}",
                source_catalog="gaia_dr4_control_500",
                split="calibrate",
                bp_rp=round(bprp, 4),
                g_mag=12.6,
                ks_mag=round(w1 + pm.ks_minus_w1, 4),
                w1_mag=w1,
                w2_mag=round(w1 + pm.ks_minus_w1 - pm.ks_minus_w2, 4),
                w3_mag=round(w1 - (pm.w1_minus_w3 + 0.04), 4),
                wise_ph_qual="AABU" if i % 2 == 0 else "AAAU",
                w3_snr=6.5,
            )
        )
    # Upper BP-RP bin (~1.20..1.45): only contaminated W3 points ('C', 'U', vetoed, Malmquist +1.6).
    contaminated_specs = [
        ("AACU", 2.4, False, False, 1.45),
        ("AAUU", 1.2, False, False, 1.80),
        ("AABU", 4.1, True, False, 1.55),
        ("AABU", 4.2, False, True, 1.35),
        ("AABU", 3.6, False, False, 1.75),
        ("AABU", 2.8, False, False, 0.05),
    ]
    for j, (qual, snr3, vetoed, sed_exc, w1_w3_val) in enumerate(contaminated_specs):
        bprp = 1.20 + 0.04 * j
        pm = interpolate_pecaut_mamajek(bprp)
        w1 = 13.50
        samples.append(
            ControlCalibrationSample(
                candidate_id=f"CONTAM_RED_{j:02d}",
                source_catalog="gaia_dr4_control_500",
                split="calibrate",
                bp_rp=round(bprp, 4),
                g_mag=15.1,
                ks_mag=round(w1 + pm.ks_minus_w1, 4),
                w1_mag=w1,
                w2_mag=round(w1 + pm.ks_minus_w1 - pm.ks_minus_w2, 4),
                w3_mag=round(w1 - w1_w3_val, 4),
                wise_ph_qual=qual,
                w3_snr=snr3,
                is_hard_vetoed=vetoed,
                has_sed_excess=sed_exc,
            )
        )

    locus = fit_color_locus(samples, n_knots=2, min_bin_points=5)
    assert len(locus.knots) == 2
    blue_knot, red_knot = locus.knots
    blue_pm = interpolate_pecaut_mamajek(blue_knot.bp_rp)
    red_pm = interpolate_pecaut_mamajek(red_knot.bp_rp)
    # Blue bin fits the 6 clean A/B photospheres shifted by +0.04 mag from PM.
    assert blue_knot.w1_w3_median == pytest.approx(blue_pm.w1_minus_w3 + 0.04, abs=0.02)
    # Red bin has 0 clean photospheres (< min_bin_points=5) -> exact Pecaut-Mamajek fallback.
    assert red_knot.w1_w3_median == pytest.approx(red_pm.w1_minus_w3, abs=1e-6)
    assert red_knot.w1_w3_sigma == pytest.approx(DEFAULT_LOCUS_W1_W3_SIGMA, abs=1e-6)


def test_core_masked_bipolar_dipole_g_bins_and_mad_clipped_epochs_variability_ref(
    tmp_path: Path,
) -> None:
    """Monopole neighbor spikes do not inflate dipole p95 and 5-sigma MAD epochs clip slope p99."""
    dipole_samples = [
        ControlCalibrationSample(
            candidate_id=f"DIP_CTRL_{i:02d}",
            source_catalog="gaia_dr4_control_500",
            split="calibrate",
            bp_rp=0.80,
            g_mag=14.0 + 0.05 * i,
            residual_peak_snr=119316.0 if i == 0 else (2.2 + 0.2 * i),
            residual_is_bipolar_dipole=(i % 3 == 1),
        )
        for i in range(10)
    ]
    g_bins = fit_residual_dipole_g_bins(dipole_samples, n_bins=1, min_bin_points=3)
    assert len(g_bins) == 1
    assert g_bins[0].p95_peak_snr < 6.0

    art = LocalArtifactStore(tmp_path / "runs")
    run_id = "var_epochs_cal"
    cands: list[CandidateRecord] = []
    for idx in range(5):
        cid = f"VAR_CTRL_{idx:02d}"
        cands.append(
            CandidateRecord(
                candidate_id=cid,
                ra_deg=60.0 + idx * 0.1,
                dec_deg=-20.0,
                source_catalog="gaia_dr4_control_500",
                metadata={"split": "calibrate"},
            )
        )
        art.write_json(
            run_id,
            f"{cid}/raw/gaia_dr4.json",
            {"status": "OK", "records": [{"phot_g_mean_mag": 13.8, "bp_rp": 0.85}]},
        )
        epochs = [
            {
                "mjd": 57000.0 + 180.0 * k,
                "w1_mag": 12.10 + 0.004 * ((k % 3) - 1),
                "w1_err": 0.025,
                "w2_mag": 12.12 + 0.0004 * k + (2.8 if (idx == 0 and k == 19) else 0.0),
                "w2_err": 0.030,
            }
            for k in range(20)
        ]
        art.write_json(
            run_id,
            f"{cid}/raw/neowise.json",
            {
                "status": "OK",
                "records": [
                    {
                        "ph_qual": "AAUU",
                        "w1mpro": 12.10,
                        "w1sigmpro": 0.024,
                        "w2mpro": 12.12,
                        "w2sigmpro": 0.028,
                        # Unclipped raw slope would be 0.096 mag/yr; 5-sigma MAD epochs clip it.
                        "w2_slope_mag_yr": 0.096 if idx == 0 else 0.001,
                        "epochs": epochs,
                    }
                ],
            },
        )

    extracted = extract_calibration_samples(cands, art, run_id)
    cal_ref = fit_calibration_reference(extracted, n_color_knots=2, n_dipole_g_bins=1)
    assert cal_ref.variability_control_ref.w2_abs_slope_p99 is not None
    assert cal_ref.variability_control_ref.w2_abs_slope_p99 < 0.015


def test_strict_k2_fail_closed_coverage_and_physical_dust_gating() -> None:
    """``classify_calibrated_disposition`` enforces required veto execution and physical dust."""
    from astrav.core.schemas import EvidencePacket, FalsifierOutput

    full_cov = {
        "astrometry": "EXECUTED",
        "photometry": "EXECUTED",
        "optical_deblending": "EXECUTED",
        "radio": "EXECUTED",
        "vetting": "EXECUTED",
    }
    base_cand = CandidateRecord(
        candidate_id="K2_GATE_01",
        ra_deg=180.0,
        dec_deg=-10.0,
        metadata={"modality_coverage": full_cov, "all_required_vetoes_executed": True},
    )
    base_pkt = EvidencePacket(
        candidate=base_cand,
        run_id="k2_gate_run",
        survey_statuses={
            "gaia_dr4": FetchStatus.OK,
            "neowise": FetchStatus.OK,
            "legacy_dr10": FetchStatus.OK,
            "radio_cutout": FetchStatus.OK,
            "vetting": FetchStatus.OK,
        },
        falsifier_results=[
            FalsifierOutput(
                falsifier_name="hotdog_blend_prior",
                candidate_id="K2_GATE_01",
                passed=True,
                triggered_mimic=False,
                metrics={},
                flags=[],
                summary="clean",
            )
        ],
        metrics={
            "sed_grid_bic.sed_physical_dust_valid": 1.0,
            "sed_grid_bic.best_t_disk_opt_k": 471.5,
            "sed_grid_bic.excess_only_l_ir_over_l_star": 0.0082,
            "hotdog_blend_prior.gaia_ruwe": 1.03,
            "hotdog_blend_prior.gaia_ipd_frac_multi_peak": 0.0,
        },
        flags=["sed_grid_bic:EXCESS_REQUIRED", "sed_grid_bic:COLOR_LOCUS_EXCESS"],
        provenance_numbers={"sed_grid_bic.best_t_disk_opt_k": 471.5},
        artifact_manifest_sha256="a" * 64,
    )

    clean_disp = classify_calibrated_disposition(base_pkt)
    assert clean_disp.disposition == "K2_CLEAN_EDD_CANDIDATE"
    assert clean_disp.survives_frozen_rules is True
    assert clean_disp.k2_static_clean is True
    assert clean_disp.k2_variable_clean is False

    var_pkt = base_pkt.model_copy(
        update={"flags": [*base_pkt.flags, "variability:VAR_STETSON_J_P99"]}
    )
    var_disp = classify_calibrated_disposition(var_pkt)
    assert var_disp.disposition == "K2_VARIABLE_EDD_CANDIDATE"
    assert var_disp.k2_static_clean is True
    assert var_disp.k2_variable_clean is True

    eb_var_pkt = var_pkt.model_copy(
        update={"flags": [*var_pkt.flags, "variability:VAR_EB_NON_DUST"]}
    )
    eb_disp = classify_calibrated_disposition(eb_var_pkt)
    assert eb_disp.disposition == "K2_CLEAN_EDD_CANDIDATE"
    assert eb_disp.k2_static_clean is True
    assert eb_disp.k2_variable_clean is False
    assert eb_disp.is_eb_non_dust is True

    # Missing or unverified required veto modality blocks K2 survival fail-closed.
    unv_pkt = var_pkt.model_copy(
        update={
            "survey_statuses": {
                **var_pkt.survey_statuses,
                "legacy_dr10": FetchStatus.TIMEOUT_UNVERIFIED,
            }
        }
    )
    unv_disp = classify_calibrated_disposition(
        unv_pkt,
        coverage={
            "modalities": {**full_cov, "optical_deblending": "UNVERIFIED"},
            "all_required_vetoes_executed": False,
        },
    )
    assert unv_disp.disposition == "INCOMPLETE_VETO_COVERAGE"
    assert unv_disp.survives_frozen_rules is False
    assert unv_disp.k2_static_clean is False
    assert unv_disp.k2_variable_clean is False
    assert "optical_deblending:UNVERIFIED" in unv_disp.missing_veto_modalities

    # Unphysical cold collapse (T_disk_opt <= 55 K or L_IR/L_* > 1.0) blocks K2 survival.
    cold_pkt = var_pkt.model_copy(
        update={
            "flags": [*var_pkt.flags, "sed_grid_bic:SED_UNPHYSICAL_COLD_COLLAPSE"],
            "metrics": {
                **var_pkt.metrics,
                "sed_grid_bic.sed_physical_dust_valid": 0.0,
                "sed_grid_bic.best_t_disk_opt_k": 50.0,
            },
        }
    )
    cold_disp = classify_calibrated_disposition(cold_pkt)
    assert cold_disp.disposition == "SED_UNPHYSICAL_COLD_COLLAPSE"
    assert cold_disp.survives_frozen_rules is False
    assert cold_disp.k2_static_clean is False
    assert cold_disp.k2_variable_clean is False


def test_unwise_xray_radio_5arcsec_epochs_staging_and_tier15_packet_sync(
    tmp_path: Path,
) -> None:
    """Staging forwards unWISE, X-ray, 5-arcsec radio, epochs, and syncs per-star packets."""
    art = LocalArtifactStore(tmp_path / "runs")
    blobs = tmp_path / "blobs"
    blobs.mkdir(parents=True)

    yy, xx = np.indices((24, 24), dtype=np.float32)
    psf = (100.0 + 700.0 * np.exp(-((xx - 11.5) ** 2 + (yy - 11.5) ** 2) / (2.0 * 1.5**2))).astype(
        np.float32
    )
    opt_hdu = fits.PrimaryHDU(psf)
    opt_hdu.header["PIXSCALE"] = 0.262
    opt_fits = blobs / "opt.fits"
    opt_hdu.writeto(opt_fits)

    ctrl_samples = [
        ControlCalibrationSample(
            candidate_id=f"CTRL_S_{i}",
            source_catalog="gaia_dr4_control_500",
            split="calibrate",
            bp_rp=0.70 + 0.15 * i,
            g_mag=13.5 + 0.2 * i,
            ks_mag=12.0,
            w1_mag=11.96,
            w2_mag=11.98,
            w3_mag=11.94,
            wise_ph_qual="AAAU",
            w3_snr=8.0,
            residual_peak_snr=2.5,
            residual_is_bipolar_dipole=True,
            stetson_j_w1_w2=0.05 * i,
            w1_slope_mag_yr=0.001 * i,
            w2_slope_mag_yr=0.001 * i,
            baseline_years=10.0,
            n_epochs_clean=180,
        )
        for i in range(4)
    ]
    cal_ref = fit_calibration_reference(
        ctrl_samples, n_color_knots=2, n_dipole_g_bins=1, min_bin_points=2
    )

    run_id = "forward_sync_run"
    yso_cand = CandidateRecord(
        candidate_id="YSO_CAND_33",
        ra_deg=165.0,
        dec_deg=-60.0,
        source_catalog="contardo_hogg_2024",
        metadata={"j_m": 12.10, "h_m": 11.45, "ks_m": 10.85},
    )
    unwise_cand = CandidateRecord(
        candidate_id="UNWISE_CAND_09",
        ra_deg=210.0,
        dec_deg=-10.0,
        source_catalog="contardo_hogg_2024",
        metadata={"j_m": 13.40, "h_m": 13.05, "ks_m": 12.95},
    )

    # 1. YSO candidate with eROSITA X-ray luminosity + SIMBAD Em* + strong L_IR/L_* >= 0.05.
    art.write_json(
        run_id,
        "YSO_CAND_33/raw/gaia_dr4.json",
        {
            "status": "OK",
            "records": [
                {
                    "ra": 165.0,
                    "dec": -60.0,
                    "parallax": 2.5,
                    "parallax_error": 0.03,
                    "phot_g_mean_mag": 13.8,
                    "phot_bp_mean_mag": 14.3,
                    "phot_rp_mean_mag": 13.1,
                    "bp_rp": 1.20,
                    "ruwe": 1.05,
                }
            ],
        },
    )
    art.write_json(
        run_id,
        "YSO_CAND_33/raw/neowise.json",
        {
            "status": "OK",
            "records": [
                {
                    "ph_qual": "AAAA",
                    "w1mpro": 9.80,
                    "w1sigmpro": 0.023,
                    "w2mpro": 8.95,
                    "w2sigmpro": 0.021,
                    "w3mpro": 6.80,
                    "w3sigmpro": 0.018,
                    "w4mpro": 4.90,
                    "w4sigmpro": 0.030,
                }
            ],
        },
    )
    art.write_json(
        run_id,
        "YSO_CAND_33/raw/legacy_dr10.json",
        {
            "status": "OK",
            "records": [{"best_tier": "legacy_dr10", "optical_tier": "legacy_dr10"}],
            "artifacts": {"optical_fits": str(opt_fits)},
        },
    )
    art.write_json(
        run_id,
        "YSO_CAND_33/raw/vetting.json",
        {
            "status": "OK",
            "records": [
                {
                    "xray_detected": True,
                    "erosita_de_dr2": {
                        "covered": True,
                        "status": "OK",
                        "match_count": 1,
                        "matches": [{"det_like_0": 102.64, "ml_flux_1": 1.103e-13}],
                    },
                    "simbad_otypes": ["Em*"],
                    "simbad_bibcodes": ["2018A&A...620A.172Z"],
                    "sub_statuses": {"erosita_de_dr2": "OK", "simbad": "OK"},
                }
            ],
        },
    )

    # 2. Chromatic unWISE W1->W2 shift + off-source 8.2" radio (5" SNR < 5) + raw NEOWISE epochs.
    art.write_json(
        run_id,
        "UNWISE_CAND_09/raw/gaia_dr4.json",
        {
            "status": "OK",
            "records": [
                {
                    "ra": 210.0,
                    "dec": -10.0,
                    "parallax": 1.5,
                    "parallax_error": 0.04,
                    "phot_g_mean_mag": 14.6,
                    "phot_bp_mean_mag": 15.0,
                    "phot_rp_mean_mag": 14.05,
                    "bp_rp": 0.95,
                    "ruwe": 1.02,
                }
            ],
        },
    )
    art.write_json(
        run_id,
        "UNWISE_CAND_09/raw/neowise.json",
        {
            "status": "OK",
            "records": [
                {
                    "ph_qual": "AAAA",
                    "w1mpro": 12.80,
                    "w1sigmpro": 0.025,
                    "w2mpro": 12.55,
                    "w2sigmpro": 0.027,
                    "w3mpro": 10.10,
                    "w3sigmpro": 0.065,
                    "w4mpro": 7.60,
                    "w4sigmpro": 0.140,
                    "unwise_w1_offset_arcsec": 0.22,
                    "unwise_w2_offset_arcsec": 1.34,
                    "unwise_w2_minus_w1_arcsec": 1.18,
                    "unwise_w2_minus_w1_sigma": 6.45,
                    "epochs": [
                        {
                            "mjd": 57000.0 + 180.0 * k,
                            "w1_mag": 12.80 + 0.01 * ((k % 2) - 0.5),
                            "w1_err": 0.025,
                            "w2_mag": 12.55 + 0.01 * ((k % 2) - 0.5),
                            "w2_err": 0.028,
                        }
                        for k in range(12)
                    ],
                }
            ],
        },
    )
    art.write_json(
        run_id,
        "UNWISE_CAND_09/raw/legacy_dr10.json",
        {
            "status": "OK",
            "records": [{"best_tier": "legacy_dr10", "optical_tier": "legacy_dr10"}],
            "artifacts": {"optical_fits": str(opt_fits)},
        },
    )
    art.write_json(
        run_id,
        "UNWISE_CAND_09/raw/radio_cutout.json",
        {
            "status": "OK",
            "records": [
                {
                    "primary_survey": "racs",
                    "peak_snr": 6.25,
                    "peak_snr_5arcsec": 2.15,
                    "peak_offset_arcsec": 8.20,
                    "radio_detected_5sigma": False,
                }
            ],
            "artifacts": {"radio_fits": str(opt_fits)},
        },
    )

    run_dir = tmp_path / "runs" / run_id
    # Seed a stale packet + downstream tier2_agents file to verify invalidation on update.
    stale_tier15 = run_dir / "YSO_CAND_33" / "tier15_physics" / "evidence_packet.json"
    stale_tier15.parent.mkdir(parents=True, exist_ok=True)
    stale_tier15.write_text('{"stale": true}\n', encoding="utf-8")
    stale_tier2 = run_dir / "YSO_CAND_33" / "tier2_agents" / "clearance.json"
    stale_tier2.parent.mkdir(parents=True, exist_ok=True)
    stale_tier2.write_text('{"stale_agent": true}\n', encoding="utf-8")

    in_dir = run_dir / "sandbox_in"
    out_dir = run_dir / "sandbox_out"
    req = stage_plane_b_batch(
        run_id=run_id,
        candidates=[yso_cand, unwise_cand],
        artifact_store=art,
        input_dir=in_dir,
        output_dir=out_dir,
        calibration_ref=cal_ref,
    )

    yso_blend = json.loads((in_dir / "YSO_CAND_33" / BLEND_FILE).read_text(encoding="utf-8"))
    assert yso_blend["xray_detected"] is True
    assert yso_blend["xray_det_like"] == pytest.approx(102.64)
    assert yso_blend["xray_lum_erg_s"] > 1.0e29
    assert yso_blend["simbad_otype"] == "Em*"
    assert yso_blend["excess_l_ir_over_l_star"] > 0.05
    assert req.candidates[0].metadata["vetting_summary"]["simbad_bibcodes"] == [
        "2018A&A...620A.172Z"
    ]

    unw_blend = json.loads((in_dir / "UNWISE_CAND_09" / BLEND_FILE).read_text(encoding="utf-8"))
    assert unw_blend["unwise_w1_offset_arcsec"] == pytest.approx(0.22)
    assert unw_blend["unwise_w2_offset_arcsec"] == pytest.approx(1.34)
    assert unw_blend["unwise_w2_minus_w1_arcsec"] == pytest.approx(1.18)
    assert unw_blend["unwise_w2_minus_w1_sigma"] == pytest.approx(6.45)
    assert unw_blend["w3_minus_w4_mag"] == pytest.approx(2.50)
    assert unw_blend["radio_peak_offset_arcsec"] == pytest.approx(8.20)
    assert unw_blend["radio_peak_snr_5arcsec"] == pytest.approx(2.15)

    unw_var = json.loads((in_dir / "UNWISE_CAND_09" / VARIABILITY_FILE).read_text(encoding="utf-8"))
    assert unw_var["mad_clip_sigma"] == pytest.approx(5.0)
    assert len(unw_var["epochs"]) == 12

    packets, _ = execute_plane_b_batch(req, _FastInProcessSandboxRunner(), artifact_store=art)
    assert "hotdog_blend_prior:AUTO_MIMIC_CLASS_II_YSO" in packets["YSO_CAND_33"].flags
    assert "hotdog_blend_prior:AUTO_MIMIC_UNWISE_CHROMATIC_BLEND" in packets["UNWISE_CAND_09"].flags
    assert "hotdog_blend_prior:AUTO_MIMIC_RADIO_AGN" not in packets["UNWISE_CAND_09"].flags

    # Per-star tier15_physics/evidence_packet.json matches sandbox_out/evidence_packets/<id>.json.
    for cid in ("YSO_CAND_33", "UNWISE_CAND_09"):
        batch_bytes = (out_dir / "evidence_packets" / f"{cid}.json").read_bytes()
        tier15_bytes = (run_dir / cid / "tier15_physics" / "evidence_packet.json").read_bytes()
        assert tier15_bytes == batch_bytes
    assert not stale_tier2.exists()


def test_integer_zero_cc_flags_preserved_over_stale_metadata_fallback(tmp_path: Path) -> None:
    """Integer ``cc_flags = 0`` in ``neowise.json`` normalizes to ``'0000'`` without fallback."""
    art = LocalArtifactStore(tmp_path / "runs")
    run_id = "int_zero_cc_run"
    cand = CandidateRecord(
        candidate_id="CTRL_CC_INT0",
        ra_deg=45.0,
        dec_deg=-15.0,
        source_catalog="gaia_dr4_control_500",
        # Stale metadata contamination flag must NOT override integer 0 in neowise.json.
        metadata={"split": "calibrate", "cc_flags": "DDDD"},
    )
    art.write_json(
        run_id,
        "CTRL_CC_INT0/raw/gaia_dr4.json",
        {"status": "OK", "records": [{"phot_g_mean_mag": 13.5, "bp_rp": 0.80}]},
    )
    art.write_json(
        run_id,
        "CTRL_CC_INT0/raw/neowise.json",
        {
            "status": "OK",
            "records": [
                {
                    "ph_qual": "AAAU",
                    "cc_flags": 0,
                    "w1mpro": 12.0,
                    "w1sigmpro": 0.023,
                    "w2mpro": 12.02,
                    "w2sigmpro": 0.024,
                    "w3mpro": 11.98,
                    "w3sigmpro": 0.060,
                }
            ],
        },
    )

    samples = extract_calibration_samples([cand], art, run_id)
    assert len(samples) == 1
    assert samples[0].is_hard_vetoed is False

    in_dir = tmp_path / "int_zero_cc_in"
    stage_plane_b_batch(
        run_id=run_id,
        candidates=[cand],
        artifact_store=art,
        input_dir=in_dir,
        output_dir=tmp_path / "int_zero_cc_out",
    )
    blend_doc = json.loads((in_dir / "CTRL_CC_INT0" / BLEND_FILE).read_text(encoding="utf-8"))
    assert blend_doc["wise_cc_flags"] == "0000"
