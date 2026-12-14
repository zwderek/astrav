"""Offline unit tests for MOC-routed concurrent harvesting, multi-survey staging, CLI, and UI."""

from __future__ import annotations

import asyncio
import gzip
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from astropy.io import fits
from PIL import Image
from typer.testing import CliRunner

from astrav.cli import main as cli_main
from astrav.core.plugins import (
    SOURCE_ENTRY_POINT_GROUP,
    SURVEY_ENTRY_POINT_GROUP,
    SurveyClientProtocol,
    load_plugins,
)
from astrav.core.schemas import (
    CandidateRecord,
    ClearanceResult,
    EvidencePacket,
    FetchStatus,
    ForensicDossier,
    JobStatus,
    RefereeVerdict,
    SandboxBatchRequest,
    SandboxBatchResult,
    SurveyPayload,
    VerdictCode,
    VerifiedRefereeHandoff,
)
from astrav.core.settings import AstraSettings, ComputeSettings, StorageSettings
from astrav.guardrails import ASTROMETRY_FILE, BLEND_FILE, CONTACT_SHEETS_DIR, PHOTOMETRY_FILE
from astrav.guardrails.cli import run_batch as run_plane_b_batch
from astrav.guardrails.cutouts import MAX_CONTACT_SHEET_PX, MAX_CUTOUT_SIDE_PX, load_cutout
from astrav.pipeline import runtime as pipeline_runtime
from astrav.pipeline.harvest import harvest_batch, harvest_candidate, select_covering_plugins
from astrav.pipeline.orchestrator import CandidatePipeline
from astrav.pipeline.runtime import build_runtime
from astrav.pipeline.staging import (
    COVERAGE_FILE,
    SUB_SOURCE_HEALTH_FILE,
    execute_plane_b_batch,
    stage_plane_b_batch,
    summarize_sub_source_health,
)
from astrav.pipeline.stubs import NullDeterministicRunner
from astrav.stores.artifacts import FsspecS3ArtifactStore, LocalArtifactStore
from astrav.stores.ledgers import InMemoryCostLedger
from astrav.stores.state_sqlite import SqliteStateStore
from astrav.surveys.client import SurveyClient
from astrav.surveys.moc_router import MocSurveyRouter
from astrav.ui.data import (
    find_contact_sheet_path,
    load_candidate_evidence_packet,
    load_review_summary,
)

pytestmark = pytest.mark.unit


class _StubSurveyPlugin:
    """Offline deterministic SurveyPlugin test double recording invocations."""

    def __init__(
        self,
        name: str,
        *,
        host: str = "stub.local",
        records: list[dict[str, Any]] | None = None,
        delay_s: float = 0.0,
        router: MocSurveyRouter | None = None,
    ) -> None:
        self.name = name
        self.host = host
        self._records = list(records or [{"ok": True}])
        self._delay_s = delay_s
        self.router = router
        self.calls: list[str] = []

    async def fetch(
        self,
        candidate: CandidateRecord,
        client: SurveyClientProtocol,
    ) -> SurveyPayload:
        _ = client
        if self._delay_s > 0.0:
            await asyncio.sleep(self._delay_s)
        self.calls.append(candidate.candidate_id)
        return SurveyPayload(
            survey_name=self.name,
            candidate_id=candidate.candidate_id,
            status=FetchStatus.OK,
            row_count=len(self._records),
            records=self._records,
        )


class _BatchStubSurveyPlugin(_StubSurveyPlugin):
    """Offline SurveyPlugin test double exposing ``fetch_batch``."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.batch_calls: list[list[str]] = []

    async def fetch_batch(
        self,
        candidates: list[CandidateRecord],
        client: SurveyClient,
    ) -> dict[str, SurveyPayload]:
        _ = client
        ids = [c.candidate_id for c in candidates]
        self.batch_calls.append(ids)
        return {
            c.candidate_id: SurveyPayload(
                survey_name=self.name,
                candidate_id=c.candidate_id,
                status=FetchStatus.OK,
                row_count=1,
                records=[{"phot_g_mean_mag": 14.5, "bp_rp": 0.85, "ruwe": 1.02}],
            )
            for c in candidates
        }


class _InProcessSandboxRunner:
    """Fast in-process ``SandboxRunner`` double for offline pipeline unit tests."""

    def __init__(self, *, contact_sheets: bool = True, stub_png: bool = False) -> None:
        self._contact_sheets = contact_sheets
        self._stub_png = stub_png

    def run_batch(self, request: SandboxBatchRequest) -> SandboxBatchResult:
        output_dir = Path(request.output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = output_dir / "_request" / "batch.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(request.to_strict_json() + "\n", encoding="utf-8")
        run_plane_b_batch(manifest_path, output_dir, contact_sheets=self._contact_sheets)
        if self._stub_png:
            sheets_dir = output_dir / CONTACT_SHEETS_DIR
            sheets_dir.mkdir(parents=True, exist_ok=True)
            for cand in request.candidates:
                Image.new("RGB", (8, 8), color=(0, 0, 0)).save(
                    sheets_dir / f"{cand.candidate_id}.png"
                )
        return SandboxBatchResult.model_validate_json(
            (output_dir / "result.json").read_text(encoding="utf-8")
        )

    def container_digest(self) -> str:
        return "in-process:test"


def _make_store(
    tmp_path: Path, run_id: str = "test_run"
) -> tuple[LocalArtifactStore, SqliteStateStore]:
    art = LocalArtifactStore(tmp_path / "runs")
    state = SqliteStateStore(tmp_path / "runs" / "astrav.db", run_id=run_id, artifact_store=art)
    state.initialize()
    state.connection.execute("PRAGMA synchronous = OFF")
    return art, state


def _gaussian_2d(
    side: int, amplitude: float = 800.0, *, x0: float | None = None, y0: float | None = None
) -> np.ndarray:
    cx = (side - 1) / 2.0 if x0 is None else x0
    cy = (side - 1) / 2.0 if y0 is None else y0
    yy, xx = np.indices((side, side), dtype=np.float64)
    ix = np.arange(side)[None, :]
    iy = np.arange(side)[:, None]
    noise = (((7 * ix + 13 * iy) % 11) - 5).astype(np.float64)
    psf = amplitude * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 1.8**2))
    return 100.0 + psf + noise


def test_five_survey_entry_points_registered() -> None:
    """``pyproject.toml`` entry points must expose all Plane A survey and source plugins."""
    plugins = load_plugins(SURVEY_ENTRY_POINT_GROUP)
    assert set(plugins) == {"gaia_dr4", "neowise", "legacy_dr10", "radio_cutout", "vetting"}
    sources = load_plugins(SOURCE_ENTRY_POINT_GROUP)
    assert set(sources) == {"coldcase_table", "preregistered_sweep", "gaia_dr4_controls"}


@pytest.mark.asyncio
async def test_moc_routed_harvest_queries_only_covering_surveys(tmp_path: Path) -> None:
    """``harvest_candidate`` and ``harvest_batch`` must query only MOC-covering plugins."""
    router = MocSurveyRouter()
    router.register_cone("north_only", ra_deg=180.0, dec_deg=45.0, radius_deg=5.0, max_depth=8)
    router.register_cone("south_only", ra_deg=180.0, dec_deg=-45.0, radius_deg=5.0, max_depth=8)
    router.register_mask("vlass", lambda _ra, dec, _l, _b: dec > -40.0)

    all_sky = _StubSurveyPlugin("gaia_dr4")
    north = _StubSurveyPlugin("north_only", router=MocSurveyRouter())
    south = _StubSurveyPlugin("south_only")
    radio = _StubSurveyPlugin("radio_cutout")
    plugins: list[Any] = [all_sky, north, south, radio]

    cand_north = CandidateRecord(candidate_id="c_north", ra_deg=180.0, dec_deg=45.0)
    cand_south = CandidateRecord(candidate_id="c_south", ra_deg=180.0, dec_deg=-45.0)

    assert [p.name for p in select_covering_plugins(cand_north, plugins, router)] == [
        "gaia_dr4",
        "north_only",
        "radio_cutout",
    ]
    assert [p.name for p in select_covering_plugins(cand_south, plugins, router)] == [
        "gaia_dr4",
        "south_only",
    ]

    art, state = _make_store(tmp_path, run_id="moc_run")
    client = SurveyClient(cache_dir=tmp_path / "cache")
    try:
        single = await harvest_candidate(
            run_id="moc_run",
            candidate=cand_north,
            plugins=plugins,
            survey_client=client,
            artifact_store=art,
            state_store=state,
            router=router,
        )
        assert [p.survey_name for p in single] == ["gaia_dr4", "north_only", "radio_cutout"]
        assert south.calls == []
        # Caller plugin router reference must not be mutated in place.
        assert north.router is not router

        south_only_res = await harvest_candidate(
            run_id="moc_run",
            candidate=cand_south,
            plugins=plugins,
            survey_client=client,
            artifact_store=art,
            state_store=state,
            router=router,
        )
        assert [p.survey_name for p in south_only_res] == ["gaia_dr4", "south_only"]
        assert north.calls == ["c_north"]
        assert south.calls == ["c_south"]
        assert radio.calls == ["c_north"]
        assert not (art.root / "moc_run" / "c_north" / "raw" / "south_only.json").exists()
        assert not (art.root / "moc_run" / "c_south" / "raw" / "radio_cutout.json").exists()
    finally:
        state.close()


@pytest.mark.asyncio
async def test_harvest_batch_concurrency_and_batch_plugin_prefetch(tmp_path: Path) -> None:
    """``harvest_batch`` uses ``fetch_batch`` when available and preserves candidate order."""
    art, state = _make_store(tmp_path, run_id="batch_run")
    client = SurveyClient(cache_dir=tmp_path / "cache")
    router = MocSurveyRouter()

    batch_gaia = _BatchStubSurveyPlugin("gaia_dr4")
    fast_neowise = _StubSurveyPlugin(
        "neowise",
        records=[{"w1mpro": 12.1, "w2mpro": 12.0}],
        delay_s=0.001,
    )
    candidates = [
        CandidateRecord(candidate_id=f"star_{idx:02d}", ra_deg=10.0 + idx, dec_deg=5.0)
        for idx in range(6)
    ]

    try:
        with pytest.raises(ValueError, match="max_concurrency"):
            await harvest_batch(
                run_id="batch_run",
                candidates=candidates,
                plugins=[batch_gaia],
                survey_client=client,
                artifact_store=art,
                state_store=state,
                router=router,
                max_concurrency=0,
            )

        assert (
            await harvest_batch(
                run_id="batch_run",
                candidates=[],
                plugins=[batch_gaia],
                survey_client=client,
                artifact_store=art,
                state_store=state,
                router=router,
            )
            == {}
        )

        out = await harvest_batch(
            run_id="batch_run",
            candidates=candidates,
            plugins=[batch_gaia, fast_neowise],
            survey_client=client,
            artifact_store=art,
            state_store=state,
            router=router,
            max_concurrency=4,
        )
        assert list(out.keys()) == [c.candidate_id for c in candidates]
        assert len(batch_gaia.batch_calls) == 1
        assert batch_gaia.calls == []
        assert sorted(fast_neowise.calls) == [c.candidate_id for c in candidates]
        ready = state.list_candidates("batch_run", status=JobStatus.READY_PLANE_B)
        assert len(ready) == 6
    finally:
        state.close()


def test_multi_survey_staging_and_plane_b_contact_sheet_e2e(tmp_path: Path) -> None:
    """``stage_plane_b_batch`` maps all five Plane A payloads into Plane B JSONs and 3x2 sheet."""
    run_id = "stage_test"
    art = LocalArtifactStore(tmp_path / "runs")
    raw_blobs = tmp_path / "cache_blobs"
    raw_blobs.mkdir(parents=True)

    # 1. Build realistic multi-dimensional and oversized raw FITS blobs.
    opt_cube = np.stack([_gaussian_2d(32, 900.0) for _ in range(3)], axis=0).astype(np.float32)
    opt_fits = raw_blobs / "ls_dr10_cube.fits"
    fits.PrimaryHDU(opt_cube).writeto(opt_fits)

    euclid_fits = raw_blobs / "euclid.fits"
    fits.PrimaryHDU(_gaussian_2d(32, 1100.0).astype(np.float32)).writeto(euclid_fits)

    # Residual cutout with an off-source residual point source at (26, 6).
    resid_img = (_gaussian_2d(32, 0.0) - 100.0) + (_gaussian_2d(32, 180.0, x0=26.0, y0=6.0) - 100.0)
    resid_fits = raw_blobs / "ls_dr10_resid.fits"
    fits.PrimaryHDU(resid_img.astype(np.float32)).writeto(resid_fits)

    # Blank 100%-NaN HiPS tile outside NIR footprint -> must be skipped so NO DATA renders cleanly.
    blank_nir_fits = raw_blobs / "blank_nir.fits"
    fits.PrimaryHDU(np.full((32, 32), np.nan, dtype=np.float32)).writeto(blank_nir_fits)

    # 4-D oversized (1, 1, 260, 260) VLASS radio FITS -> must squeeze to 2-D and crop <= 256x256.
    vlass_4d = _gaussian_2d(260, 1200.0)[None, None, :, :].astype(np.float32)
    vlass_fits = raw_blobs / "vlass_4d.fits"
    fits.PrimaryHDU(vlass_4d).writeto(vlass_fits)

    cand = CandidateRecord(
        candidate_id="CH24_TEST",
        ra_deg=53.7098,
        dec_deg=-24.5265,
        source_catalog="contardo_hogg_2024",
        gaia_source_id=5085509597958589184,
        epoch_jyear=2016.0,
        pmra_mas_yr=-4.55,
        pmdec_mas_yr=-1.67,
        metadata={
            "j_m": "14.628",
            "j_msigcom": "0.034",
            "h_m": "14.294",
            "h_msigcom": "0.052",
            "ks_m": "14.236",
            "ks_msigcom": "0.088",
        },
    )

    art.write_json(
        run_id,
        "CH24_TEST/raw/gaia_dr4.json",
        {
            "status": "OK",
            "records": [
                {
                    "dr3_source_id": 5085509597958589184,
                    "dr4_source_id": 5085509597958589184,
                    "ra": 53.709826,
                    "dec": -24.526501,
                    "ref_epoch": 2017.5,
                    "pmra": -4.55,
                    "pmdec": -1.67,
                    "parallax": 0.739,
                    "parallax_error": 0.038,
                    "phot_g_mean_mag": 15.756,
                    "phot_bp_mean_flux": 8500.0,
                    "phot_rp_mean_flux": 11200.0,
                    "bp_rp": 0.829,
                    "ruwe": 1.01,
                    "ipd_frac_multi_peak": 0.0,
                    "has_nss_two_body_orbit": False,
                    "neighbor_count_3arcsec": 0,
                    "neighbor_flux_ratio_3arcsec": 0.0,
                    "neighbor_flux_ratio_10arcsec": 0.01,
                }
            ],
        },
    )
    art.write_json(
        run_id,
        "CH24_TEST/raw/neowise.json",
        {
            "status": "OK",
            "records": [
                {
                    "allwise": {
                        "ra": 53.709830,
                        "dec": -24.526498,
                        "w1mpro": 14.002,
                        "w1sigmpro": 0.025,
                        "w2mpro": 13.986,
                        "w2sigmpro": 0.037,
                        "w3mpro": 10.250,
                        "w3sigmpro": 0.085,
                        "w4mpro": 8.537,
                        "w4sigmpro": None,
                        "cc_flags": "00D0",
                        "ext_flg": 0,
                        "ph_qual": "AABU",
                        "moon_lev": "0011",
                    },
                    "w1mpro": 14.002,
                    "w2mpro": 13.986,
                    "w3mpro": 10.250,
                    "w4mpro": 8.537,
                    "cc_flags": "00D0",
                    "ext_flg": 0,
                    "ph_qual": "AABU",
                    "moon_lev": "0011",
                    "w4_cirrus_2arcmin_variance": 1.25,
                    "w1_reduced_chi2": 1.12,
                    "w2_reduced_chi2": 1.08,
                    "stetson_j_w1_w2": 0.14,
                    "comotion_gate_passed": False,
                }
            ],
        },
    )
    art.write_json(
        run_id,
        "CH24_TEST/raw/legacy_dr10.json",
        {
            "status": "OK",
            "records": [
                {
                    "best_tier": "euclid_dr1",
                    "deblending_resolution_arcsec": 0.16,
                    "optical_tier": "legacy_dr10",
                    "nir_tier": "vhs",
                    "has_residual": True,
                }
            ],
            "artifacts": {
                "euclid_fits": str(euclid_fits),
                "optical_fits": str(opt_fits),
                "CH24_TEST_legacy_dr10.fits": str(opt_fits),
                "residual_fits": str(resid_fits),
                "nir_fits": str(blank_nir_fits),
            },
        },
    )
    art.write_json(
        run_id,
        "CH24_TEST/raw/radio_cutout.json",
        {
            "status": "OK",
            "records": [
                {
                    "primary_survey": "vlass",
                    "peak_flux_jy": 0.0024,
                    "rms_jy": 0.00035,
                    "peak_snr": 6.8571,
                    "radio_detected_5sigma": True,
                }
            ],
            "artifacts": {
                "radio_fits": str(vlass_fits),
                "CH24_TEST_vlass.fits": str(vlass_fits),
            },
        },
    )
    art.write_json(
        run_id,
        "CH24_TEST/raw/vetting.json",
        {
            "status": "TIMEOUT_UNVERIFIED",
            "records": [
                {
                    "xray_detected": False,
                    "simbad_main_id": "UCAC4 328-004123",
                    "simbad_otypes": ["*"],
                    "simbad": {"matches": [{"main_id": "UCAC4 328-004123", "rvz_radvel": 18.4}]},
                    "is_vsx_variable": False,
                    "skybot_solar_system_hit": False,
                    "ads_bibcodes": ["2024AJ....168..109C"],
                    "sub_statuses": {"simbad": "OK", "5xmm_dr15": "TIMEOUT_UNVERIFIED"},
                }
            ],
        },
    )

    in_dir = tmp_path / "runs" / run_id / "sandbox_in"
    out_dir = tmp_path / "runs" / run_id / "sandbox_out"
    request = stage_plane_b_batch(
        run_id=run_id,
        candidates=[cand],
        artifact_store=art,
        input_dir=in_dir,
        output_dir=out_dir,
    )

    cand_in = in_dir / "CH24_TEST"
    staged_fz = sorted(p.name for p in cand_in.glob("*.fits.fz"))
    # Duplicate optical/radio keys deduplicated; 100%-NaN blank NIR skipped.
    assert staged_fz == [
        "euclid_vis.fits.fz",
        "ls_dr10.fits.fz",
        "ls_dr10_resid.fits.fz",
        "vlass.fits.fz",
    ]
    vlass_arr = load_cutout(cand_in / "vlass.fits.fz")
    assert vlass_arr.shape == (MAX_CUTOUT_SIDE_PX, MAX_CUTOUT_SIDE_PX)

    phot_data = json.loads((cand_in / PHOTOMETRY_FILE).read_text(encoding="utf-8"))
    assert phot_data["compare_mimic_models"] is True
    bands = [pt["band"] for pt in phot_data["photometry"]]
    # W4 has ph_qual == 'U' with no w4sigmpro -> upper limit excluded; 9 real detections staged.
    assert bands == [
        "GAIA_BP",
        "GAIA_G",
        "GAIA_RP",
        "2MASS_J",
        "2MASS_H",
        "2MASS_KS",
        "WISE_W1",
        "WISE_W2",
        "WISE_W3",
    ]

    astro_data = json.loads((cand_in / ASTROMETRY_FILE).read_text(encoding="utf-8"))
    assert astro_data["epoch_jyear"] == pytest.approx(2017.5)
    assert astro_data["radial_velocity_km_s"] == pytest.approx(18.4)
    assert astro_data["parallax_mas"] == pytest.approx(0.739)

    blend_data = json.loads((cand_in / BLEND_FILE).read_text(encoding="utf-8"))
    assert blend_data["has_measured_excess"] is True
    assert blend_data["deblending_resolution_arcsec"] == pytest.approx(0.16)
    assert blend_data["wise_cc_flags"] == "00D0"
    assert blend_data["radio_peak_snr"] == pytest.approx(6.8571)
    assert blend_data["radio_flux_mjy"] == pytest.approx(2.4)
    assert blend_data["radio_agn_detected"] is True

    packets, metrics_sha = execute_plane_b_batch(request, _InProcessSandboxRunner())
    assert len(metrics_sha) == 64
    pkt = packets["CH24_TEST"]
    assert "hotdog_blend_prior:AUTO_MIMIC_WISE_ARTIFACT" in pkt.flags
    assert "hotdog_blend_prior:AUTO_MIMIC_RADIO_AGN" in pkt.flags
    assert "hotdog_blend_prior:AUTO_MIMIC_OPTICAL_BLEND" in pkt.flags
    assert "hotdog_blend_prior.p_blend_psf" in pkt.metrics
    assert "sed_grid_bic.bic_star_disk" in pkt.metrics
    assert pkt.metrics["astrometry.distance_pc"] > 0.0
    assert pkt.survey_statuses["gaia_dr4"] == FetchStatus.OK
    assert pkt.survey_statuses["vetting"] == FetchStatus.TIMEOUT_UNVERIFIED
    assert pkt.candidate.metadata["vetting_summary"]["ads_bibcodes"] == ["2024AJ....168..109C"]
    assert (
        pkt.candidate.metadata["vetting_summary"]["sub_statuses"]["5xmm_dr15"]
        == "TIMEOUT_UNVERIFIED"
    )

    sheet_path = out_dir / CONTACT_SHEETS_DIR / "CH24_TEST.png"
    assert sheet_path.is_file()
    with Image.open(sheet_path) as img:
        width, height = img.size
    assert width <= MAX_CONTACT_SHEET_PX
    assert height <= MAX_CONTACT_SHEET_PX


def test_cli_parquet_and_yaml_manifest_run_and_review_ui(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``astrav run --plane-b-only`` handles Parquet/YAML inputs and populates Tier-4 UI data."""
    parquet_path = tmp_path / "controls.parquet"
    pl.DataFrame(
        {
            "candidate_id": ["CTRL_T01"],
            "ra_deg": [150.0],
            "dec_deg": [2.0],
            "source_catalog": ["gaia_dr4_control_200"],
            "gaia_source_id": [123456789],
            "epoch_jyear": [2017.5],
            "pmra_mas_yr": [2.5],
            "pmdec_mas_yr": [-3.1],
            "phot_g_mean_mag": [14.2],
            "bp_rp": [0.82],
            "ruwe": [1.01],
        }
    ).write_parquet(parquet_path)

    bad_yaml = tmp_path / "bad_manifest.yaml"
    bad_yaml.write_text(
        "manifest_id: bad\n"
        f"locked_sha256: {'a' * 64}\n"
        "cuts:\n"
        f"  table_path: {parquet_path.as_posix()}\n",
        encoding="utf-8",
    )
    with pytest.raises(cli_main.typer.BadParameter, match="SHA-256 mismatch"):
        cli_main._load_candidates_from_table(bad_yaml, "bad_run")

    runs_dir = tmp_path / "runs"
    test_settings = AstraSettings(
        storage=StorageSettings(
            artifact_uri=f"file://{runs_dir.resolve().as_posix()}",
            state_backend="sqlite",
            sqlite_path=str((runs_dir / "astrav.db").resolve()),
            cache_dir=str((tmp_path / "cache").resolve()),
        ),
        compute=ComputeSettings(sandbox_backend="local_venv"),
    )

    monkeypatch.setattr(
        cli_main,
        "_load_settings",
        lambda _profile, *, sandbox_backend=None: test_settings,
    )
    monkeypatch.setattr(
        pipeline_runtime,
        "_build_sandbox_runner",
        lambda _settings, *, sif_path=None: _InProcessSandboxRunner(
            contact_sheets=False, stub_png=True
        ),
    )
    stub_plugins = {
        "gaia_dr4": _StubSurveyPlugin(
            "gaia_dr4",
            records=[
                {
                    "phot_g_mean_mag": 14.2,
                    "phot_bp_mean_flux": 32000.0,
                    "phot_rp_mean_flux": 41000.0,
                    "bp_rp": 0.82,
                    "ruwe": 1.01,
                    "parallax": 1.2,
                    "parallax_error": 0.03,
                }
            ],
        ),
        "neowise": _StubSurveyPlugin(
            "neowise",
            records=[
                {
                    "w1mpro": 12.6,
                    "w2mpro": 12.6,
                    "w3mpro": 12.1,
                    "w4mpro": 8.9,
                    "ph_qual": "AAUU",
                    "cc_flags": "0000",
                    "ext_flg": 0,
                }
            ],
        ),
    }
    monkeypatch.setattr(cli_main, "load_plugins", lambda _group: stub_plugins)

    runner = CliRunner()
    res = runner.invoke(
        cli_main.app,
        [
            "run",
            "--table",
            str(parquet_path),
            "--run-id",
            "ctrl_cli_run",
            "--plane-b-only",
            "--sandbox-backend",
            "local_venv",
        ],
    )
    assert res.exit_code == 0, res.output

    summary = load_review_summary(runs_dir)
    assert len(summary["jobs"]) == 1
    assert summary["jobs"][0]["status"] == "COMPLETED"
    assert len(summary["contact_sheets"]) == 1
    assert len(summary["falsification_rows"]) == 1
    row = summary["falsification_rows"][0]
    assert row["candidate_id"] == "CTRL_T01"
    assert row["delta_bic"] is not None
    assert find_contact_sheet_path(runs_dir, "ctrl_cli_run", "CTRL_T01") is not None
    loaded_pkt = load_candidate_evidence_packet(runs_dir, "ctrl_cli_run", "CTRL_T01")
    assert loaded_pkt is not None
    assert "hotdog_blend_prior:CHANCE_BLEND_PROBABLE" not in loaded_pkt["flags"]

    rt = build_runtime(test_settings, run_id="ctrl_cli_run")
    rt.close()


@pytest.mark.asyncio
async def test_remote_fsspec_artifact_store_cutout_persistence_and_scaled_fits(
    tmp_path: Path,
) -> None:
    """Remote ``FsspecS3ArtifactStore`` persists and stages cutouts without local cache files."""
    remote_store = FsspecS3ArtifactStore("memory://astrav-remote-bucket")
    assert (
        remote_store.resolve_uri("remote_run", "C_REM/raw/gaia_dr4.json")
        == "memory://astrav-remote-bucket/remote_run/C_REM/raw/gaia_dr4.json"
    )

    state = SqliteStateStore(
        tmp_path / "remote_state.db",
        run_id="remote_run",
        artifact_store=remote_store,
    )
    state.initialize()
    client = SurveyClient(cache_dir=tmp_path / "cache")

    # Write a scaled int16 FITS (BZERO/BSCALE) to exercise memmap fallback + remote blob staging.
    raw_scaled = tmp_path / "scaled_ls_dr10.fits"
    scaled_hdu = fits.PrimaryHDU(_gaussian_2d(32, 600.0).astype(np.int16))
    scaled_hdu.header["BSCALE"] = 1.0
    scaled_hdu.header["BZERO"] = 100.0
    scaled_hdu.writeto(raw_scaled)

    class _CutoutPlugin:
        name = "legacy_dr10"
        host = "stub.local"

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
                records=[{"optical_tier": "legacy_dr10", "deblending_resolution_arcsec": 1.25}],
                artifacts={
                    "optical_fits": str(raw_scaled),
                    f"{candidate.candidate_id}_legacy_dr10.fits": str(raw_scaled),
                },
            )

    cand = CandidateRecord(candidate_id="C_REM", ra_deg=180.0, dec_deg=10.0)
    try:
        payloads = await harvest_candidate(
            run_id="remote_run",
            candidate=cand,
            plugins=[_CutoutPlugin()],
            survey_client=client,
            artifact_store=remote_store,
            state_store=state,
            router=MocSurveyRouter(),
        )
        assert (
            payloads[0]
            .artifacts["optical_fits"]
            .startswith("memory://astrav-remote-bucket/remote_run/C_REM/raw/cutouts/")
        )
        # Remove local source FITS to simulate staging on a separate Cloud/HPC worker node.
        raw_scaled.unlink()
        assert not raw_scaled.exists()

        in_dir = tmp_path / "remote_sandbox_in"
        out_dir = tmp_path / "remote_sandbox_out"
        req = stage_plane_b_batch(
            run_id="remote_run",
            candidates=[cand],
            artifact_store=remote_store,
            input_dir=in_dir,
            output_dir=out_dir,
        )
        staged_cutout = in_dir / "C_REM" / "ls_dr10.fits.fz"
        assert staged_cutout.is_file()
        assert load_cutout(staged_cutout).shape == (32, 32)
        assert req.candidates[0].metadata["survey_statuses"] == {"legacy_dr10": "OK"}
        assert remote_store.exists(remote_store.resolve_uri("remote_run", f"C_REM/{COVERAGE_FILE}"))
    finally:
        state.close()


def test_fail_closed_nan_euclid_guard_and_html_cutout_rejection(tmp_path: Path) -> None:
    """Dropped all-NaN Euclid cutouts never leak ``0.16\"`` and HTML blobs never stage as FITS."""
    run_id = "fail_closed_stage"
    art = LocalArtifactStore(tmp_path / "runs")
    blobs = tmp_path / "blobs"
    blobs.mkdir(parents=True)

    nan_euclid = blobs / "nan_euclid.fits"
    fits.PrimaryHDU(np.full((16, 16), np.nan, dtype=np.float32)).writeto(nan_euclid)

    valid_opt = blobs / "valid_ls_dr10.fits"
    fits.PrimaryHDU(_gaussian_2d(16, 500.0).astype(np.float32)).writeto(valid_opt)

    html_radio = blobs / "lotss_error.fits"
    html_radio.write_text("<html><body>502 Bad Gateway</body></html>", encoding="utf-8")

    # Gzipped FITS cutout with >90-byte embedded filename header (deflate block starts >64 bytes).
    raw_ps1_buf = io.BytesIO()
    fits.PrimaryHDU(_gaussian_2d(16, 450.0).astype(np.float32)).writeto(raw_ps1_buf)
    gz_ps1_buf = io.BytesIO()
    with gzip.GzipFile(
        filename="archive_cutout_panstarrs1_dr1_i_" + ("x" * 90) + ".fits",
        mode="wb",
        fileobj=gz_ps1_buf,
    ) as gz_handle:
        gz_handle.write(raw_ps1_buf.getvalue())
    gzip_ps1 = blobs / "ps1_long_header_gzip.fits"
    gzip_ps1.write_bytes(gz_ps1_buf.getvalue())

    cand_fallback = CandidateRecord(candidate_id="C_FALLBACK", ra_deg=40.0, dec_deg=10.0)
    cand_nan_only = CandidateRecord(candidate_id="C_NAN_ONLY", ra_deg=41.0, dec_deg=11.0)
    cand_vhs_drop = CandidateRecord(candidate_id="C_VHS_DROP", ra_deg=42.0, dec_deg=-35.0)

    art.write_json(
        run_id,
        "C_FALLBACK/raw/gaia_dr4.json",
        {"status": "OK", "records": [{"phot_g_mean_mag": 14.0, "bp_rp": 0.8, "parallax": 1.1}]},
    )
    art.write_json(
        run_id,
        "C_FALLBACK/raw/neowise.json",
        {"status": "OK", "records": [{"w1mpro": 12.5, "w2mpro": 12.5, "ph_qual": "AAUU"}]},
    )
    art.write_json(
        run_id,
        "C_FALLBACK/raw/legacy_dr10.json",
        {
            "status": "OK",
            "records": [
                {
                    "best_tier": "euclid_dr1",
                    "deblending_resolution_arcsec": 0.16,
                    "optical_tier": "legacy_dr10",
                    "tier_statuses": {"euclid_dr1": "CLIENT_ERROR", "legacy_dr10": "OK"},
                }
            ],
            "artifacts": {
                "euclid_fits": str(nan_euclid),
                "optical_fits": str(valid_opt),
            },
        },
    )
    art.write_json(
        run_id,
        "C_FALLBACK/raw/radio_cutout.json",
        {
            "status": "OK",
            "records": [
                {
                    "primary_survey": "lotss",
                    "per_survey": {"lotss": {"status": "CLIENT_ERROR"}},
                }
            ],
            "artifacts": {"radio_fits": str(html_radio)},
        },
    )

    art.write_json(
        run_id,
        "C_NAN_ONLY/raw/legacy_dr10.json",
        {
            "status": "CLIENT_ERROR",
            "records": [
                {
                    "best_tier": "euclid_dr1",
                    "deblending_resolution_arcsec": 0.16,
                    "tier_statuses": {"euclid_dr1": "CLIENT_ERROR"},
                }
            ],
            "artifacts": {"euclid_fits": str(nan_euclid)},
        },
    )

    art.write_json(
        run_id,
        "C_VHS_DROP/raw/gaia_dr4.json",
        {"status": "OK", "records": [{"phot_g_mean_mag": 14.5, "bp_rp": 0.9, "parallax": 0.9}]},
    )
    art.write_json(
        run_id,
        "C_VHS_DROP/raw/neowise.json",
        {"status": "OK", "records": [{"w1mpro": 13.0, "w2mpro": 12.9, "ph_qual": "AAUU"}]},
    )
    art.write_json(
        run_id,
        "C_VHS_DROP/raw/legacy_dr10.json",
        {
            "status": "OK",
            "records": [
                {
                    "best_tier": "vhs_ukidss",
                    "deblending_resolution_arcsec": 0.90,
                    "optical_tier": "panstarrs1",
                    "nir_tier": "vhs",
                    "tier_statuses": {"panstarrs1": "OK", "vhs_ukidss": "OK"},
                }
            ],
            "artifacts": {
                "optical_fits": str(gzip_ps1),
                "nir_fits": str(nan_euclid),
            },
        },
    )
    art.write_json(
        run_id,
        "C_VHS_DROP/raw/radio_cutout.json",
        {
            "status": "EMPTY_VERIFIED",
            "records": [
                {
                    "surveys_attempted": ["racs"],
                    "surveys_succeeded": [],
                    "per_survey": {"racs": {"status": "EMPTY_VERIFIED"}},
                }
            ],
            "artifacts": {},
        },
    )

    in_dir = tmp_path / "runs" / run_id / "sandbox_in"
    out_dir = tmp_path / "runs" / run_id / "sandbox_out"
    req = stage_plane_b_batch(
        run_id=run_id,
        candidates=[cand_fallback, cand_nan_only, cand_vhs_drop],
        artifact_store=art,
        input_dir=in_dir,
        output_dir=out_dir,
    )

    # Candidate A: all-NaN Euclid and HTML radio rejected; falls back to Legacy DR10 1.10".
    assert not (in_dir / "C_FALLBACK" / "euclid_vis.fits.fz").exists()
    assert not (in_dir / "C_FALLBACK" / "lotss.fits.fz").exists()
    assert (in_dir / "C_FALLBACK" / "ls_dr10.fits.fz").is_file()
    blend_fb = json.loads((in_dir / "C_FALLBACK" / BLEND_FILE).read_text(encoding="utf-8"))
    assert blend_fb["deblending_resolution_arcsec"] == pytest.approx(1.1)

    cov_fb = json.loads((in_dir / "C_FALLBACK" / COVERAGE_FILE).read_text(encoding="utf-8"))
    assert cov_fb["modalities"] == {
        "astrometry": "EXECUTED",
        "photometry": "EXECUTED",
        "optical_deblending": "EXECUTED",
        "radio": "UNVERIFIED",
        "vetting": "NOT_RUN",
    }
    assert cov_fb["all_required_vetoes_executed"] is False
    assert art.exists(art.resolve_uri(run_id, f"C_FALLBACK/{COVERAGE_FILE}"))

    # Candidate B: zero finite optical/Euclid cutouts -> deblending_resolution_arcsec omitted.
    blend_nan = json.loads((in_dir / "C_NAN_ONLY" / BLEND_FILE).read_text(encoding="utf-8"))
    assert "deblending_resolution_arcsec" not in blend_nan
    cov_nan = req.candidates[1].metadata["modality_coverage"]
    assert cov_nan["optical_deblending"] == "UNVERIFIED"
    assert cov_nan["astrometry"] == "NOT_RUN"
    assert cov_nan["photometry"] == "NOT_RUN"
    assert cov_nan["radio"] == "NOT_RUN"

    # Candidate C: gzipped FITS (>64B header) stages; dropped VHS does not leak 0.9";
    # EMPTY_VERIFIED radio without cutout stays NOT_RUN (never fail-open EXECUTED).
    assert (in_dir / "C_VHS_DROP" / "panstarrs1.fits.fz").is_file()
    assert not (in_dir / "C_VHS_DROP" / "vhs_nir.fits.fz").exists()
    blend_vhs = json.loads((in_dir / "C_VHS_DROP" / BLEND_FILE).read_text(encoding="utf-8"))
    assert blend_vhs["deblending_resolution_arcsec"] == pytest.approx(1.25)
    cov_vhs = json.loads((in_dir / "C_VHS_DROP" / COVERAGE_FILE).read_text(encoding="utf-8"))
    assert cov_vhs["modalities"]["optical_deblending"] == "EXECUTED"
    assert cov_vhs["modalities"]["radio"] == "NOT_RUN"
    assert cov_vhs["all_required_vetoes_executed"] is False

    health = art.read_json(art.resolve_uri(run_id, SUB_SOURCE_HEALTH_FILE))
    assert health["legacy_dr10.euclid_dr1"]["CLIENT_ERROR"] == 2
    assert health["legacy_dr10.euclid_dr1"]["failure_rate"] == pytest.approx(1.0)
    assert health["radio_cutout.lotss"]["CLIENT_ERROR"] == 1


def test_legacy_zero_channel_drop_euclid_pc_pixscale_zero_core_reject_and_vhs_fallback(
    tmp_path: Path,
) -> None:
    """Staging drops 100%-zero cube slices, extracts Euclid PC PIXSCALE, and allows 0.9\" VHS."""
    run_id = "cutout_hygiene_run"
    art = LocalArtifactStore(tmp_path / "runs")
    blobs = tmp_path / "blobs"
    blobs.mkdir(parents=True)

    # 1. 4-channel Legacy DR10 cube where 3 channels are 100% zero and channel 0 has peak ~1000.
    ch0 = _gaussian_2d(24, 900.0).astype(np.float32)
    zero_ch = np.zeros((24, 24), dtype=np.float32)
    cube_4ch = np.stack([ch0, zero_ch, zero_ch, zero_ch], axis=0)
    cube_hdu = fits.PrimaryHDU(cube_4ch)
    cube_hdu.header["CDELT1"] = -0.262 / 3600.0
    cube_hdu.header["CDELT2"] = 0.262 / 3600.0
    cube_fits = blobs / "legacy_4ch_zero.fits"
    cube_hdu.writeto(cube_fits)

    # 2. Euclid WCS.to_header()-style cutout: CDELT=1.0 with PC1_1/PC2_2 = 0.10"/px.
    euclid_good = _gaussian_2d(32, 1200.0).astype(np.float32)
    euc_good_hdu = fits.PrimaryHDU(euclid_good)
    euc_good_hdu.header["CDELT1"] = 1.0
    euc_good_hdu.header["CDELT2"] = 1.0
    euc_good_hdu.header["PC1_1"] = -0.10 / 3600.0
    euc_good_hdu.header["PC2_2"] = 0.10 / 3600.0
    euc_good_fits = blobs / "euclid_pc_good.fits"
    euc_good_hdu.writeto(euc_good_fits)

    # 3. Euclid zero-masked-core cutout: finite outer field, central r <= 5 px literally 0.0.
    euclid_zero_core = _gaussian_2d(32, 600.0).astype(np.float32)
    yy, xx = np.indices((32, 32), dtype=np.float32)
    euclid_zero_core[(xx - 15.5) ** 2 + (yy - 15.5) ** 2 <= 25.0] = 0.0
    euc_zero_hdu = fits.PrimaryHDU(euclid_zero_core)
    euc_zero_hdu.header["CDELT1"] = 1.0
    euc_zero_hdu.header["CDELT2"] = 1.0
    euc_zero_hdu.header["PC1_1"] = -0.10 / 3600.0
    euc_zero_hdu.header["PC2_2"] = 0.10 / 3600.0
    euc_zero_fits = blobs / "euclid_pc_zero_core.fits"
    euc_zero_hdu.writeto(euc_zero_fits)

    # 4. Valid VHS NIR cutout (0.34"/px, 0.90" seeing).
    vhs_hdu = fits.PrimaryHDU(_gaussian_2d(24, 700.0).astype(np.float32))
    vhs_hdu.header["PIXSCALE"] = 0.34
    vhs_fits = blobs / "vhs_valid.fits"
    vhs_hdu.writeto(vhs_fits)

    c_euc_ok = CandidateRecord(candidate_id="C_EUCLID_OK", ra_deg=250.0, dec_deg=35.0)
    c_euc_zero = CandidateRecord(candidate_id="C_EUCLID_ZERO_CORE", ra_deg=251.0, dec_deg=36.0)
    c_bulge_vhs = CandidateRecord(candidate_id="C_BULGE_VHS", ra_deg=276.8, dec_deg=-37.8)

    for cid, euc_path in (
        ("C_EUCLID_OK", euc_good_fits),
        ("C_EUCLID_ZERO_CORE", euc_zero_fits),
    ):
        art.write_json(
            run_id,
            f"{cid}/raw/gaia_dr4.json",
            {
                "status": "OK",
                "records": [{"phot_g_mean_mag": 14.2, "bp_rp": 0.85, "parallax": 1.5}],
            },
        )
        art.write_json(
            run_id,
            f"{cid}/raw/neowise.json",
            {"status": "OK", "records": [{"w1mpro": 12.6, "w2mpro": 12.5, "ph_qual": "AAUU"}]},
        )
        art.write_json(
            run_id,
            f"{cid}/raw/legacy_dr10.json",
            {
                "status": "OK",
                "records": [
                    {
                        "best_tier": "euclid_dr1",
                        "deblending_resolution_arcsec": 0.16,
                        "optical_tier": "legacy_dr10",
                        "tier_statuses": {"euclid_dr1": "OK", "legacy_dr10": "OK"},
                    }
                ],
                "artifacts": {
                    "euclid_fits": str(euc_path),
                    "optical_fits": str(cube_fits),
                },
            },
        )

    art.write_json(
        run_id,
        "C_BULGE_VHS/raw/gaia_dr4.json",
        {"status": "OK", "records": [{"phot_g_mean_mag": 14.9, "bp_rp": 1.1, "parallax": 1.0}]},
    )
    art.write_json(
        run_id,
        "C_BULGE_VHS/raw/neowise.json",
        {"status": "OK", "records": [{"w1mpro": 12.2, "w2mpro": 12.0, "ph_qual": "AAUU"}]},
    )
    art.write_json(
        run_id,
        "C_BULGE_VHS/raw/legacy_dr10.json",
        {
            "status": "TIMEOUT_UNVERIFIED",
            "records": [
                {
                    "best_tier": "vhs_ukidss",
                    "deblending_resolution_arcsec": 0.90,
                    "nir_tier": "vhs",
                    "tier_statuses": {
                        "legacy_dr10": "TIMEOUT_UNVERIFIED",
                        "vhs_ukidss": "OK",
                    },
                }
            ],
            "artifacts": {"nir_fits": str(vhs_fits)},
        },
    )

    in_dir = tmp_path / "runs" / run_id / "sandbox_in"
    out_dir = tmp_path / "runs" / run_id / "sandbox_out"
    stage_plane_b_batch(
        run_id=run_id,
        candidates=[c_euc_ok, c_euc_zero, c_bulge_vhs],
        artifact_store=art,
        input_dir=in_dir,
        output_dir=out_dir,
    )

    # 1. Zero channels dropped before nanmean -> peak matches channel 0 (not diluted by 4x).
    staged_opt = load_cutout(in_dir / "C_EUCLID_OK" / "ls_dr10.fits.fz")
    assert float(np.nanmax(staged_opt)) == pytest.approx(float(np.nanmax(ch0)), rel=1e-3)

    # 2. Valid Euclid cutout writes PIXSCALE=0.10 from PC1_1/PC2_2 and keeps 0.16" resolution.
    with fits.open(in_dir / "C_EUCLID_OK" / "euclid_vis.fits.fz") as hdul:
        assert hdul[1].header["PIXSCALE"] == pytest.approx(0.10, rel=1e-3)
    blend_ok = json.loads((in_dir / "C_EUCLID_OK" / BLEND_FILE).read_text(encoding="utf-8"))
    assert blend_ok["deblending_resolution_arcsec"] == pytest.approx(0.16)

    # 3. Zero-masked-core Euclid cutout is rejected and falls back to Legacy DR10 1.10".
    assert not (in_dir / "C_EUCLID_ZERO_CORE" / "euclid_vis.fits.fz").exists()
    blend_zero = json.loads(
        (in_dir / "C_EUCLID_ZERO_CORE" / BLEND_FILE).read_text(encoding="utf-8")
    )
    assert blend_zero["deblending_resolution_arcsec"] == pytest.approx(1.10)

    # 4. Bulge hole with valid VHS NIR resolves 0.90" while keeping optical_deblending UNVERIFIED.
    assert (in_dir / "C_BULGE_VHS" / "vhs_nir.fits.fz").is_file()
    blend_vhs = json.loads((in_dir / "C_BULGE_VHS" / BLEND_FILE).read_text(encoding="utf-8"))
    assert blend_vhs["deblending_resolution_arcsec"] == pytest.approx(0.90)
    cov_vhs = json.loads((in_dir / "C_BULGE_VHS" / COVERAGE_FILE).read_text(encoding="utf-8"))
    assert cov_vhs["modalities"]["optical_deblending"] == "UNVERIFIED"
    assert cov_vhs["all_required_vetoes_executed"] is False


@pytest.mark.asyncio
async def test_fail_closed_verdicts_client_error_and_sub_source_health(tmp_path: Path) -> None:
    """``NullDeterministicRunner`` and ``CandidatePipeline`` enforce fail-closed verdicts."""
    health = summarize_sub_source_health(
        [
            {
                "gaia_dr4": {"status": "OK"},
                "neowise": {"status": "TRUNCATED_ABORT"},
                "radio_cutout": {
                    "status": "CLIENT_ERROR",
                    "records": [
                        {
                            "per_survey": {
                                "vlass": {"status": "TIMEOUT_UNVERIFIED"},
                                "lotss": {"status": "CLIENT_ERROR"},
                            }
                        }
                    ],
                },
                "vetting": {
                    "status": "EMPTY_VERIFIED",
                    "records": [
                        {"sub_statuses": {"simbad": "EMPTY_VERIFIED", "vsx": "CLIENT_ERROR"}}
                    ],
                },
            },
            {
                "gaia_dr4": {"status": "OK"},
                "neowise": {"status": "OK"},
                "radio_cutout": {
                    "status": "EMPTY_VERIFIED",
                    "records": [{"per_survey": {"vlass": {"status": "EMPTY_VERIFIED"}}}],
                },
                "vetting": {
                    "status": "OK",
                    "records": [{"sub_statuses": {"simbad": "OK", "vsx": "OK"}}],
                },
            },
        ]
    )
    assert health["neowise"] == {
        "total": 2,
        "OK": 1,
        "EMPTY_VERIFIED": 0,
        "TIMEOUT_UNVERIFIED": 0,
        "CLIENT_ERROR": 0,
        "TRUNCATED_ABORT": 1,
        "failure_count": 1,
        "failure_rate": 0.5,
    }
    assert health["radio_cutout.lotss"]["CLIENT_ERROR"] == 1
    assert health["vetting.vsx"]["failure_rate"] == pytest.approx(0.5)

    _, state = _make_store(tmp_path, run_id="verdict_run")
    ledger = InMemoryCostLedger()
    null_runner = NullDeterministicRunner()

    class _OptimisticPassRunner:
        async def run_tier2a_clearance(self, packet: EvidencePacket) -> ClearanceResult:
            return ClearanceResult(
                candidate_id=packet.candidate.candidate_id,
                is_cleared_known_mimic=False,
                confidence=0.9,
                citations=[f"run:{packet.run_id}"],
                rationale="No mimic flag.",
            )

        async def run_tier2b_dossier(
            self,
            packet: EvidencePacket,
            *,
            attempt: int,
        ) -> ForensicDossier:
            return ForensicDossier(
                candidate_id=packet.candidate.candidate_id,
                attempt=attempt,
                summary="Attempted optimistic escalation despite missing radio veto.",
                hypotheses=["Candidate excess."],
                claimed_numbers=[],
                citations=[f"run:{packet.run_id}"],
                recommended_verdict=VerdictCode.ESCALATE_TIER4,
            )

        async def run_tier3_referee(self, handoff: VerifiedRefereeHandoff) -> RefereeVerdict:
            return RefereeVerdict(
                candidate_id=handoff.candidate_id,
                attempt=handoff.attempt,
                verdict=VerdictCode.ESCALATE_TIER4,
                confidence=0.9,
                rationale="Optimistic pass.",
                citations=[f"provenance:{handoff.provenance_sha256}"],
            )

    try:
        # 1. Incomplete required veto modality -> NEEDS_MORE_DATA under NullDeterministicRunner.
        cand_unv = CandidateRecord(
            candidate_id="C_UNVERIFIED_RADIO",
            ra_deg=10.0,
            dec_deg=5.0,
            metadata={
                "modality_coverage": {
                    "astrometry": "EXECUTED",
                    "photometry": "EXECUTED",
                    "optical_deblending": "EXECUTED",
                    "radio": "UNVERIFIED",
                    "vetting": "EXECUTED",
                }
            },
        )
        pkt_unv = EvidencePacket(
            candidate=cand_unv,
            run_id="verdict_run",
            survey_statuses={"gaia_dr4": FetchStatus.OK, "radio_cutout": FetchStatus.CLIENT_ERROR},
            metrics={"delta_bic": 18.5},
            provenance_numbers={"delta_bic": 18.5},
            artifact_manifest_sha256="b" * 64,
        )
        v_null = await CandidatePipeline(
            store=state,
            runner=null_runner,
            ledger=ledger,
            physics_fn=lambda _c: pkt_unv,
        ).run(cand_unv)
        assert v_null.verdict == VerdictCode.NEEDS_MORE_DATA

        # 2. CandidatePipeline also blocks an optimistic runner from escalating on NOT_RUN veto.
        cand_opt = CandidateRecord(
            candidate_id="C_NOT_RUN_OPTICAL",
            ra_deg=12.0,
            dec_deg=6.0,
            metadata={
                "modality_coverage": {
                    "astrometry": "EXECUTED",
                    "photometry": "EXECUTED",
                    "optical_deblending": "NOT_RUN",
                    "radio": "EXECUTED",
                    "vetting": "EXECUTED",
                }
            },
        )
        pkt_opt = EvidencePacket(
            candidate=cand_opt,
            run_id="verdict_run",
            survey_statuses={"gaia_dr4": FetchStatus.OK},
            metrics={"delta_bic": 22.0},
            provenance_numbers={"delta_bic": 22.0},
            artifact_manifest_sha256="c" * 64,
        )
        v_guarded = await CandidatePipeline(
            store=state,
            runner=_OptimisticPassRunner(),
            ledger=ledger,
            physics_fn=lambda _c: pkt_opt,
        ).run(cand_opt)
        assert v_guarded.verdict == VerdictCode.NEEDS_MORE_DATA

        # 3. Backward-compatible packet without modality_coverage maps CLIENT_ERROR -> unresolvable.
        cand_legacy = CandidateRecord(candidate_id="C_CLIENT_ERR", ra_deg=15.0, dec_deg=-2.0)
        pkt_legacy = EvidencePacket(
            candidate=cand_legacy,
            run_id="verdict_run",
            survey_statuses={"gaia_dr4": FetchStatus.OK, "radio_cutout": FetchStatus.CLIENT_ERROR},
            metrics={"delta_bic": 9.0},
            provenance_numbers={"delta_bic": 9.0},
            artifact_manifest_sha256="d" * 64,
        )
        v_legacy = await CandidatePipeline(
            store=state,
            runner=null_runner,
            ledger=ledger,
            physics_fn=lambda _c: pkt_legacy,
        ).run(cand_legacy)
        assert v_legacy.verdict == VerdictCode.ARCHIVALLY_UNRESOLVABLE

        # 4. All required veto modalities EXECUTED + clean statuses -> DETERMINISTIC_ONLY.
        cand_ok = CandidateRecord(
            candidate_id="C_ALL_EXECUTED",
            ra_deg=20.0,
            dec_deg=1.0,
            metadata={
                "modality_coverage": {
                    "astrometry": "EXECUTED",
                    "photometry": "EXECUTED",
                    "optical_deblending": "EXECUTED",
                    "radio": "EXECUTED",
                    "vetting": "EXECUTED",
                }
            },
        )
        pkt_ok = EvidencePacket(
            candidate=cand_ok,
            run_id="verdict_run",
            survey_statuses={
                "gaia_dr4": FetchStatus.OK,
                "radio_cutout": FetchStatus.EMPTY_VERIFIED,
            },
            metrics={"delta_bic": 30.0},
            provenance_numbers={"delta_bic": 30.0},
            artifact_manifest_sha256="e" * 64,
        )
        v_ok = await CandidatePipeline(
            store=state,
            runner=null_runner,
            ledger=ledger,
            physics_fn=lambda _c: pkt_ok,
        ).run(cand_ok)
        assert v_ok.verdict == VerdictCode.DETERMINISTIC_ONLY
    finally:
        state.close()
