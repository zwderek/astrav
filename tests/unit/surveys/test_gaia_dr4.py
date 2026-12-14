"""Offline respx and ArchiveClient unit tests for GaiaDr4SurveyPlugin."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from astrav.core.schemas import CandidateRecord, FetchStatus
from astrav.surveys.builtin.gaia_dr4 import (
    DR3_NEIGHBOURHOOD_TABLE,
    GAIA_DR4_TAP_ASYNC_ENDPOINT,
    GAIA_DR4_TAP_ENDPOINT,
    GAIA_LOGIN_ENDPOINT,
    GaiaDr4SurveyPlugin,
    build_dr3_upload_votable,
    compute_neighbor_ratios,
)
from astrav.surveys.client import SurveyClient
from astrav.surveys.http_archive import HttpxArchiveClient


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gaia_dr4_auth_indexed_lookups_nss_excess_and_neighbors(tmp_path: Path) -> None:
    """Authenticate from .env, split DR3->source->NSS+neighbors, compute excess and ratios."""
    env_file = tmp_path / ".env"
    env_file.write_text("GAIA_ARCHIVE_USER=test_user\nGAIA_ARCHIVE_PASSWORD=test_pass\n")

    cand = CandidateRecord(
        candidate_id="CH24_01",
        ra_deg=53.709826,
        dec_deg=-24.526501,
        gaia_source_id=5085509597958589184,
    )
    plugin = GaiaDr4SurveyPlugin(maxrec=50, env_path=env_file, auto_authenticate=True)

    dr3_rows = [
        {
            "dr3_source_id": 5085509597958589184,
            "dr4_source_id": 5085509597958589184,
            "angular_distance": 0.01,
            "probable_match": True,
        }
    ]
    source_rows = [
        {
            "source_id": 5085509597958589184,
            "ra": 53.709826,
            "dec": -24.526501,
            "ruwe": 1.12,
            "ipd_frac_multi_peak": 2,
            "phot_g_mean_mag": 14.0,
            "phot_g_mean_flux": 1000.0,
            "phot_bp_mean_flux": 610.0,
            "phot_rp_mean_flux": 640.0,
            "phot_variable_flag": "VARIABLE",
            "phot_variable_best_class": "SOLARLIKE",
            "phot_variable_score": 0.992,
            "observation_time": 1.95e15,
        }
    ]
    nss_rows = [
        {
            "source_id": 5085509597958589184,
            "nss_solution_type": "Orbital",
            "nss_period_days": 412.5,
            "nss_eccentricity": 0.25,
            "nss_significance": 18.4,
            "nss_semi_major_axis": 0.9,
        }
    ]
    nss_accel_rows = [
        {
            "source_id": 5085509597958589184,
            "nss_accel_solution_type": "Acceleration7",
            "nss_accel_significance": 8.2,
            "nss_accel_ra": -0.015,
            "nss_accel_dec": 0.092,
        }
    ]
    vari_summary_rows = [
        {
            "source_id": 5085509597958589184,
            "num_selected_g_fov": 95,
            "std_dev_mag_g_fov": 0.042,
            "range_mag_g_fov": 0.18,
            "stetson_mag_g_fov": 12.5,
            "in_vari_eclipsing_binary": True,
            "in_vari_rotation_modulation": True,
        }
    ]
    vari_eb_rows = [
        {
            "source_id": 5085509597958589184,
            "frequency": 0.25,
            "model_type": "TWOGAUSSIANS",
            "classification_score": 0.87,
        }
    ]
    vari_rot_rows = [
        {
            "source_id": 5085509597958589184,
            "best_rotation_period": 3.52,
            "best_rotation_period_fap": 1e-6,
            "max_activity_index_g": 0.14,
            "num_segments": 5,
        }
    ]
    neighbor_rows = [
        {
            "source_id": 5085509597958589184,
            "ra": 53.709826,
            "dec": -24.526501,
            "phot_g_mean_mag": 14.0,
            "phot_g_mean_flux": 1000.0,
            "sep_arcsec": 0.0,
        },
        {
            "source_id": 111,
            "ra": 53.7100,
            "dec": -24.5265,
            "phot_g_mean_mag": 16.5,
            "phot_g_mean_flux": 100.0,
            "sep_arcsec": 2.1,
        },
        {
            "source_id": 222,
            "ra": 53.7115,
            "dec": -24.5265,
            "phot_g_mean_mag": 15.5,
            "phot_g_mean_flux": 250.0,
            "sep_arcsec": 7.5,
        },
        {
            "source_id": 333,
            "ra": 53.7150,
            "dec": -24.5265,
            "phot_g_mean_mag": 14.75,
            "phot_g_mean_flux": 500.0,
            "sep_arcsec": 22.0,
        },
    ]

    def _tap_dispatch(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", errors="replace")
        if "dr3_neighbourhood" in body:
            return httpx.Response(200, json={"rows": dr3_rows})
        if "nss_two_body_orbit" in body:
            return httpx.Response(200, json={"rows": nss_rows})
        if "nss_acceleration_astro" in body:
            return httpx.Response(200, json={"rows": nss_accel_rows})
        if "vari_summary" in body:
            return httpx.Response(200, json={"rows": vari_summary_rows})
        if "vari_eclipsing_binary" in body:
            return httpx.Response(200, json={"rows": vari_eb_rows})
        if "vari_rotation_modulation" in body:
            return httpx.Response(200, json={"rows": vari_rot_rows})
        if "sep_arcsec" in body:
            return httpx.Response(200, json={"rows": neighbor_rows})
        return httpx.Response(200, json={"rows": source_rows})

    with respx.mock(assert_all_called=True) as router:
        login_route = router.post(GAIA_LOGIN_ENDPOINT).mock(
            return_value=httpx.Response(200, headers={"Set-Cookie": "JSESSIONID=abc123; Path=/"})
        )
        tap_route = router.post(GAIA_DR4_TAP_ENDPOINT).mock(side_effect=_tap_dispatch)
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
            )
            payload = await plugin.fetch(cand, client)

    assert login_route.call_count == 1
    assert tap_route.call_count == 8
    assert payload.status == FetchStatus.OK
    assert "gaia_dr4_obmt_ns_bug_corrected" in payload.warnings

    rec = payload.records[0]
    assert rec["ruwe"] == pytest.approx(1.12)
    assert rec["ipd_frac_multi_peak"] == 2
    assert rec["phot_bp_rp_excess_factor"] == pytest.approx(1.25)
    assert rec["gaia_phot_variable_flag"] == "VARIABLE"
    assert rec["gaia_phot_variable_best_class"] == "SOLARLIKE"
    assert rec["gaia_phot_variable_score"] == pytest.approx(0.992)
    assert rec["has_vari_summary"] is True
    assert rec["vari_num_selected_g_fov"] == 95
    assert rec["vari_std_dev_mag_g_fov"] == pytest.approx(0.042)
    assert rec["has_vari_eclipsing_binary"] is True
    assert rec["vari_eb_period_days"] == pytest.approx(4.0)
    assert rec["has_vari_rotation_modulation"] is True
    assert rec["vari_rot_period_days"] == pytest.approx(3.52)
    assert rec["vari_rot_activity_index_g"] == pytest.approx(0.14)
    assert rec["has_nss_two_body_orbit"] is True
    assert rec["nss_solution_type"] == "Orbital"
    assert rec["has_nss_acceleration_astro"] is True
    assert rec["nss_accel_solution_type"] == "Acceleration7"
    assert rec["nss_accel_significance"] == pytest.approx(8.2)
    assert rec["neighbor_count_3arcsec"] == 1
    assert rec["neighbor_count_10arcsec"] == 2
    assert rec["neighbor_count_30arcsec"] == 3
    assert rec["neighbor_flux_ratio_3arcsec"] == pytest.approx(0.1)
    assert rec["neighbor_flux_ratio_10arcsec"] == pytest.approx(0.35)
    assert rec["neighbor_flux_ratio_30arcsec"] == pytest.approx(0.85)
    assert rec["nearest_neighbor_arcsec"] == pytest.approx(2.1)
    assert rec["gaia_release"] == "gaiadr4"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gaia_dr4_direct_control_and_batched_tap_upload_with_neighbors(
    tmp_path: Path,
) -> None:
    """Batch resolves DR3 via TAP_UPLOAD, direct DR4 controls via PK, NSS, and neighbors."""
    with pytest.raises(ValueError, match="max_concurrent_jobs"):
        GaiaDr4SurveyPlugin(max_concurrent_jobs=4)

    cands = [
        CandidateRecord(
            candidate_id="CH24_01",
            ra_deg=10.0,
            dec_deg=20.0,
            source_catalog="contardo_hogg_2024",
            gaia_source_id=1001,
        ),
        CandidateRecord(
            candidate_id="CTRL_001",
            ra_deg=11.0,
            dec_deg=21.0,
            source_catalog="gaia_dr4_control_200",
            gaia_source_id=9001,
        ),
    ]
    votable = build_dr3_upload_votable([cands[0]])
    assert "dr3_source_id" in votable
    assert "1001" in votable

    plugin = GaiaDr4SurveyPlugin(
        maxrec=50,
        auto_authenticate=False,
        max_concurrent_jobs=3,
        fetch_neighbors=True,
        fetch_nss=True,
    )
    assert DR3_NEIGHBOURHOOD_TABLE in plugin.build_batch_upload_adql("dr3_targets_0")

    job_url_0 = f"{GAIA_DR4_TAP_ASYNC_ENDPOINT}/job_0"

    def _sync_dispatch(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", errors="replace")
        if "nss_two_body_orbit" in body:
            return httpx.Response(
                200, json={"rows": [{"source_id": 2001, "nss_solution_type": "SB1"}]}
            )
        if "nss_acceleration_astro" in body:
            return httpx.Response(
                200,
                json={
                    "rows": [
                        {
                            "source_id": 9001,
                            "nss_accel_solution_type": "JerkColour",
                            "nss_accel_significance": 7.7,
                        }
                    ]
                },
            )
        if "vari_summary" in body:
            return httpx.Response(
                200,
                json={
                    "rows": [
                        {
                            "source_id": 2001,
                            "num_selected_g_fov": 80,
                            "in_vari_eclipsing_binary": False,
                            "in_vari_rotation_modulation": True,
                        }
                    ]
                },
            )
        if "vari_eclipsing_binary" in body:
            return httpx.Response(200, json={"rows": []})
        if "vari_rotation_modulation" in body:
            return httpx.Response(
                200,
                json={"rows": [{"source_id": 2001, "best_rotation_period": 4.1}]},
            )
        if "sep_arcsec" in body:
            return httpx.Response(
                200,
                json={"rows": [{"source_id": 555, "phot_g_mean_flux": 50.0, "sep_arcsec": 4.0}]},
            )
        return httpx.Response(
            200,
            json={
                "rows": [
                    {
                        "source_id": 2001,
                        "ra": 10.0,
                        "dec": 20.0,
                        "ruwe": 1.01,
                        "phot_g_mean_mag": 14.0,
                        "phot_g_mean_flux": 1000.0,
                        "phot_variable_flag": "VARIABLE",
                    },
                    {
                        "source_id": 9001,
                        "ra": 11.0,
                        "dec": 21.0,
                        "ruwe": 0.99,
                        "phot_g_mean_mag": 14.5,
                        "phot_g_mean_flux": 500.0,
                        "phot_variable_flag": "NON_VARIABLE",
                    },
                ]
            },
        )

    with respx.mock(assert_all_called=True) as router:
        router.post(GAIA_DR4_TAP_ASYNC_ENDPOINT).mock(
            return_value=httpx.Response(303, headers={"Location": job_url_0})
        )
        router.get(f"{job_url_0}/phase").mock(return_value=httpx.Response(200, text="COMPLETED"))
        router.get(f"{job_url_0}/results/result").mock(
            return_value=httpx.Response(
                200,
                json={
                    "rows": [
                        {
                            "candidate_id": "CH24_01",
                            "dr3_source_id": 1001,
                            "dr4_source_id": 2001,
                            "probable_match": True,
                            "angular_distance": 0.02,
                        }
                    ]
                },
            )
        )
        del0 = router.delete(job_url_0).mock(return_value=httpx.Response(200))
        router.post(GAIA_DR4_TAP_ENDPOINT).mock(side_effect=_sync_dispatch)

        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
            )
            results = await plugin.fetch_batch(
                cands,
                client,
                batch_size=50,
                async_mode=True,
                cleanup_job=True,
                poll_interval_s=0.0,
            )

    assert del0.call_count == 1
    assert results["CH24_01"].status == FetchStatus.OK
    assert results["CH24_01"].records[0]["dr4_source_id"] == 2001
    assert results["CH24_01"].records[0]["has_nss_two_body_orbit"] is True
    assert results["CH24_01"].records[0]["has_nss_acceleration_astro"] is False
    assert results["CH24_01"].records[0]["gaia_phot_variable_flag"] == "VARIABLE"
    assert results["CH24_01"].records[0]["has_vari_rotation_modulation"] is True
    assert results["CH24_01"].records[0]["has_vari_eclipsing_binary"] is False
    assert results["CH24_01"].records[0]["neighbor_count_10arcsec"] == 1
    assert results["CH24_01"].records[0]["neighbor_flux_ratio_10arcsec"] == pytest.approx(0.05)

    assert results["CTRL_001"].status == FetchStatus.OK
    assert results["CTRL_001"].records[0]["source_id"] == 9001
    assert results["CTRL_001"].records[0]["has_nss_acceleration_astro"] is True
    assert results["CTRL_001"].records[0]["gaia_phot_variable_flag"] == "NON_VARIABLE"
    assert results["CTRL_001"].records[0]["neighbor_count_10arcsec"] == 1
    assert results["CTRL_001"].records[0]["neighbor_flux_ratio_10arcsec"] == pytest.approx(0.10)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gaia_dr3_dev_fallback_and_neighbor_math(tmp_path: Path) -> None:
    """Explicit dev-only gaiadr3 fallback queries gaiadr3.gaia_source and emits warning."""
    cand = CandidateRecord(
        candidate_id="DEV_STAR",
        ra_deg=150.0,
        dec_deg=2.0,
        gaia_source_id=987654321,
    )
    plugin = GaiaDr4SurveyPlugin(
        use_dr3_fallback=True,
        auto_authenticate=False,
        fetch_neighbors=False,
        fetch_nss=False,
        maxrec=20,
    )
    adql = plugin.build_adql(cand)
    assert "gaiadr3.gaia_source" in adql
    assert DR3_NEIGHBOURHOOD_TABLE not in adql

    with respx.mock(assert_all_called=True) as router:
        router.post(GAIA_DR4_TAP_ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                json={
                    "rows": [
                        {
                            "source_id": 987654321,
                            "ruwe": 1.0,
                            "phot_bp_rp_excess_factor": 1.18,
                        }
                    ]
                },
            )
        )
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
            )
            payload = await plugin.fetch(cand, client)

    assert payload.status == FetchStatus.OK
    assert "gaia_dr3_dev_fallback_active" in payload.warnings
    assert payload.records[0]["gaia_release"] == "gaiadr3_dev_fallback"

    ratios = compute_neighbor_ratios(
        150.0,
        2.0,
        987654321,
        15.0,
        None,
        [{"source_id": 1, "ra": 150.001, "dec": 2.0, "phot_g_mean_mag": 15.0}],
    )
    assert ratios["neighbor_count_10arcsec"] == 1
    assert ratios["neighbor_flux_ratio_10arcsec"] == pytest.approx(1.0)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gaia_dr4_batch_propagates_aux_query_timeout_and_truncation(tmp_path: Path) -> None:
    """Batch auxiliary timeouts and truncations propagate fail-closed instead of returning OK."""
    cand = CandidateRecord(
        candidate_id="CTRL_001",
        ra_deg=11.0,
        dec_deg=21.0,
        source_catalog="gaia_dr4_control_500",
        gaia_source_id=9001,
    )
    plugin = GaiaDr4SurveyPlugin(
        maxrec=2,
        auto_authenticate=False,
        fetch_neighbors=False,
        fetch_nss=True,
        fetch_variability=True,
    )

    # Case 1: nss_acceleration_astro times out -> candidate status must be TIMEOUT_UNVERIFIED.
    def _timeout_dispatch(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", errors="replace")
        if "nss_acceleration_astro" in body:
            raise httpx.ReadTimeout("accel timeout")
        if any(
            t in body
            for t in (
                "nss_two_body_orbit",
                "vari_summary",
                "vari_eclipsing_binary",
                "vari_rotation_modulation",
            )
        ):
            return httpx.Response(200, json={"rows": []})
        return httpx.Response(
            200,
            json={
                "rows": [
                    {
                        "source_id": 9001,
                        "ra": 11.0,
                        "dec": 21.0,
                        "ruwe": 1.0,
                        "phot_g_mean_mag": 14.0,
                    }
                ]
            },
        )

    with respx.mock(assert_all_called=True) as router:
        router.post(GAIA_DR4_TAP_ENDPOINT).mock(side_effect=_timeout_dispatch)
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache_to",
                max_retries=0,
            )
            res_to = await plugin.fetch_batch([cand], client, batch_size=10)

    assert res_to["CTRL_001"].status == FetchStatus.TIMEOUT_UNVERIFIED

    # Case 2: vari_summary truncates (len(rows) == maxrec == 2) -> TRUNCATED_ABORT + warning.
    def _trunc_dispatch(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", errors="replace")
        if "vari_summary" in body:
            return httpx.Response(
                200,
                json={"rows": [{"source_id": 9001}, {"source_id": 9002}]},
            )
        if any(
            t in body
            for t in (
                "nss_two_body_orbit",
                "nss_acceleration_astro",
                "vari_eclipsing_binary",
                "vari_rotation_modulation",
            )
        ):
            return httpx.Response(200, json={"rows": []})
        return httpx.Response(
            200,
            json={
                "rows": [
                    {
                        "source_id": 9001,
                        "ra": 11.0,
                        "dec": 21.0,
                        "ruwe": 1.0,
                        "phot_g_mean_mag": 14.0,
                    }
                ]
            },
        )

    with respx.mock(assert_all_called=True) as router:
        router.post(GAIA_DR4_TAP_ENDPOINT).mock(side_effect=_trunc_dispatch)
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache_trunc",
                max_retries=0,
            )
            res_trunc = await plugin.fetch_batch([cand], client, batch_size=10)

    assert res_trunc["CTRL_001"].status == FetchStatus.TRUNCATED_ABORT
    assert any("tap_truncated_abort" in w for w in res_trunc["CTRL_001"].warnings)


@pytest.mark.unit
def test_gaia_dr3_control_routes_through_dr3_neighbourhood() -> None:
    """DR3-tagged CTRL_* candidates route through gaiadr4.dr3_neighbourhood, not direct DR4."""
    plugin = GaiaDr4SurveyPlugin(auto_authenticate=False)
    dr3_ctrl = CandidateRecord(
        candidate_id="CTRL_001",
        ra_deg=150.0,
        dec_deg=-45.0,
        source_catalog="gaia_dr3_control_500",
        gaia_source_id=123456789012345678,
    )
    dr4_ctrl = CandidateRecord(
        candidate_id="CTRL_002",
        ra_deg=150.0,
        dec_deg=-45.0,
        source_catalog="gaia_dr4_control_200",
        gaia_source_id=987654321098765432,
    )
    assert DR3_NEIGHBOURHOOD_TABLE in plugin.build_adql(dr3_ctrl)
    assert DR3_NEIGHBOURHOOD_TABLE not in plugin.build_adql(dr4_ctrl)

    # Verify default batching and polling defaults prevent 24 s UWS timeouts.
    import inspect

    sig = inspect.signature(plugin.fetch_batch)
    assert sig.parameters["batch_size"].default == 50
    assert sig.parameters["poll_interval_s"].default == pytest.approx(0.5)
