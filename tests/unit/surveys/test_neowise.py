"""Offline respx unit tests for AllWISE, W4 cirrus, NEOWISE-R 10.6-yr, and CatWISE2020 gate."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from astrav.core.schemas import CandidateRecord, FetchStatus
from astrav.surveys.builtin.neowise import (
    ALLWISE_SELCOLS,
    IRSA_GATOR_ENDPOINT,
    NEOWISE_TAP_ENDPOINT,
    NeowiseSurveyPlugin,
    compute_neowise_lightcurve_stats,
    compute_stetson_j,
    evaluate_comotion_gate,
)
from astrav.surveys.client import SurveyClient
from astrav.surveys.http_archive import HttpxArchiveClient


def _votable_xml(fields: list[str], rows: list[list[object]]) -> str:
    f_xml = "".join(f'<FIELD name="{f}"/>' for f in fields)
    r_xml = "".join("<TR>" + "".join(f"<TD>{v}</TD>" for v in row) + "</TR>" for row in rows)
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<VOTABLE version="1.3"><RESOURCE type="results">'
        '<INFO name="QUERY_STATUS" value="OK"/>'
        f"<TABLE>{f_xml}<DATA><TABLEDATA>{r_xml}</TABLEDATA></DATA></TABLE>"
        "</RESOURCE></VOTABLE>"
    )


def _irsa_votable_json(fields: list[str], rows: list[list[object]]) -> dict[str, object]:
    return {
        "VOTABLE": {
            "RESOURCE_ARRAY": [
                {
                    "INFO_ARRAY": [{"<xmlattr>": {"name": "QUERY_STATUS", "value": "OK"}}],
                    "TABLE": {
                        "FIELD_ARRAY": [{"<xmlattr>": {"name": f}} for f in fields],
                        "DATA": {"TABLEDATA": rows},
                    },
                }
            ]
        }
    }


@pytest.mark.unit
def test_stetson_j_and_comotion_gate_math() -> None:
    """Stetson J detects correlated W1/W2 drift and co-motion gate enforces exact cutoffs."""
    j_corr = compute_stetson_j(
        [12.0, 12.1, 12.2, 12.3, 12.4],
        [0.02, 0.02, 0.02, 0.02, 0.02],
        [11.5, 11.6, 11.7, 11.8, 11.9],
        [0.02, 0.02, 0.02, 0.02, 0.02],
    )
    assert j_corr is not None and j_corr > 5.0

    ok, pm, reason = evaluate_comotion_gate(13.5, 13.5, 60.0, 80.0)
    assert ok is True
    assert pm == pytest.approx(100.0)
    assert reason == "passed"

    faint_ok, _, faint_reason = evaluate_comotion_gate(13.51, 13.0, 120.0, 0.0)
    assert faint_ok is False
    assert faint_reason == "w1_or_w2_fainter_than_13.5"

    slow_ok, _, slow_reason = evaluate_comotion_gate(12.0, 12.0, 99.0, 0.0)
    assert slow_ok is False
    assert slow_reason == "proper_motion_below_100_mas_yr"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_neowise_gator_concurrent_and_skips_catwise_when_slow(tmp_path: Path) -> None:
    """Concurrent Gator AllWISE + W4 cirrus + NEOWISE-R computes stats and skips CatWISE."""
    cand = CandidateRecord(
        candidate_id="CH24_FAINT_SLOW",
        ra_deg=181.140867,
        dec_deg=-35.063555,
        pmra_mas_yr=-2.6,
        pmdec_mas_yr=3.9,
    )
    plugin = NeowiseSurveyPlugin(maxrec=50, use_gator=True)

    allwise_xml = _votable_xml(
        [
            "designation",
            "ra",
            "dec",
            "w1mpro",
            "w1sigmpro",
            "w2mpro",
            "w2sigmpro",
            "w3mpro",
            "w3sigmpro",
            "w4mpro",
            "w4sigmpro",
            "w4sky",
            "cc_flags",
            "ext_flg",
            "var_flg",
            "ph_qual",
            "moon_lev",
            "j_m_2mass",
            "j_msig_2mass",
            "h_m_2mass",
            "h_msig_2mass",
            "k_m_2mass",
            "k_msig_2mass",
        ],
        [
            [
                "J120433.80-350348.8",
                181.1408,
                -35.0635,
                13.74,
                0.026,
                13.73,
                0.033,
                12.16,
                0.25,
                8.58,
                0.35,
                12.5,
                "0000",
                0,
                "11nn",
                "AAUU",
                "0000",
                14.50,
                0.03,
                14.15,
                0.04,
                14.10,
                0.06,
            ]
        ],
    )
    cirrus_xml = _votable_xml(["w4sky"], [[10.0], [14.0], [18.0]])
    neo_xml = _votable_xml(
        ["mjd", "ra", "dec", "w1mpro", "w1sigmpro", "w2mpro", "w2sigmpro", "qual_frame"],
        [
            [
                56700.0 + yr * 365.25,
                181.140867,
                -35.063555,
                13.70 + 0.05 * yr,
                0.02,
                13.65 + 0.05 * yr,
                0.03,
                10,
            ]
            for yr in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
        ],
    )

    def _gator_dispatch(request: httpx.Request) -> httpx.Response:
        cat = request.url.params.get("catalog", "")
        rad = float(request.url.params.get("radius", "3"))
        if cat == "allwise_p3as_psd" and rad > 30.0:
            return httpx.Response(200, text=cirrus_xml, headers={"content-type": "text/xml"})
        if cat == "allwise_p3as_psd":
            return httpx.Response(200, text=allwise_xml, headers={"content-type": "text/xml"})
        return httpx.Response(200, text=neo_xml, headers={"content-type": "text/xml"})

    with respx.mock(assert_all_called=True) as router:
        route = router.get(IRSA_GATOR_ENDPOINT).mock(side_effect=_gator_dispatch)
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
            )
            payload = await plugin.fetch(cand, client)

    assert route.call_count == 3
    assert payload.status == FetchStatus.OK
    rec = payload.records[0]
    assert rec["cc_flags"] == "0000"
    assert rec["moon_lev"] == "0000"
    assert rec["j_m_2mass"] == pytest.approx(14.50)
    assert rec["h_m_2mass"] == pytest.approx(14.15)
    assert rec["k_m_2mass"] == pytest.approx(14.10)
    for col in (
        "j_m_2mass",
        "j_msig_2mass",
        "h_m_2mass",
        "h_msig_2mass",
        "k_m_2mass",
        "k_msig_2mass",
    ):
        assert col in ALLWISE_SELCOLS
        assert col in plugin.build_allwise_adql(cand)
    assert rec["w4_cirrus_2arcmin_variance"] == pytest.approx(16.0)
    assert rec["w1_slope_mag_yr"] == pytest.approx(0.05, abs=1e-4)
    assert rec["w2_slope_mag_yr"] == pytest.approx(0.05, abs=1e-4)
    assert rec["w1_reduced_chi2"] > 10.0
    assert rec["stetson_j_w1_w2"] > 2.0
    assert rec["comotion_gate_passed"] is False
    assert rec["comotion"]["catwise_status"] == "SKIPPED_GATE"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_neowise_tap_mode_and_bright_high_pm_catwise_comotion(tmp_path: Path) -> None:
    """Bright (W1, W2 <= 13.5) and high-PM (>= 100 mas/yr) star runs CatWISE2020 co-motion."""
    cand = CandidateRecord(
        candidate_id="BRIGHT_HIGH_PM",
        ra_deg=120.0,
        dec_deg=0.0,
        pmra_mas_yr=120.0,
        pmdec_mas_yr=-50.0,
    )
    plugin = NeowiseSurveyPlugin(maxrec=50, use_gator=False)

    allwise_json = _irsa_votable_json(
        ["w1mpro", "w2mpro", "w3mpro", "w4mpro", "cc_flags"],
        [[11.5, 11.2, 9.8, 7.5, "0000"]],
    )
    cirrus_rows = [{"w4sky": 5.0}, {"w4sky": 5.5}]
    neo_rows = [
        {
            "mjd": 56700.0 + yr * 365.25,
            "ra": 120.0 + (120.0 * yr) / 3.6e6,
            "dec": 0.0 + (-50.0 * yr) / 3.6e6,
            "w1mpro": 11.5,
            "w1sigmpro": 0.02,
            "w2mpro": 11.2,
            "w2sigmpro": 0.02,
            "qual_frame": 10,
        }
        for yr in (0.0, 2.5, 5.0, 7.5, 10.0)
    ]
    catwise_rows = [
        {
            "source_name": "J080000.00+000000.0",
            "pmra": 0.118,
            "pmdec": -0.049,
            "sigpmra": 0.010,
            "sigpmdec": 0.010,
        }
    ]

    def _tap_dispatch(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", errors="replace")
        if "catwise_2020" in body:
            return httpx.Response(200, json={"rows": catwise_rows})
        if "neowiser_p1bs_psd" in body:
            return httpx.Response(200, json={"rows": neo_rows})
        if "w4rchi2" in body:
            return httpx.Response(200, json=allwise_json)
        return httpx.Response(200, json={"rows": cirrus_rows})

    with respx.mock(assert_all_called=True) as router:
        route = router.post(NEOWISE_TAP_ENDPOINT).mock(side_effect=_tap_dispatch)
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
            )
            payload = await plugin.fetch(cand, client)

    assert route.call_count == 4
    assert payload.status == FetchStatus.OK
    cm = payload.records[0]["comotion"]
    assert cm["gate_passed"] is True
    assert cm["catwise_pmra_mas_yr"] == pytest.approx(118.0)
    assert cm["catwise_pmdec_mas_yr"] == pytest.approx(-49.0)
    assert cm["neowise_pmra_mas_yr"] == pytest.approx(120.0, abs=1e-2)
    assert cm["neowise_pmdec_mas_yr"] == pytest.approx(-50.0, abs=1e-2)
    assert cm["comotion_consistent"] is True

    lc = compute_neowise_lightcurve_stats(neo_rows)
    assert lc["baseline_years"] == pytest.approx(10.0)
    assert lc["w1_reduced_chi2"] == pytest.approx(0.0)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_neowise_default_maxrec_10000_and_truncated_stats_suppressed(tmp_path: Path) -> None:
    """Default maxrec is 10000 and TRUNCATED_ABORT suppresses light-curve variability stats."""
    assert NeowiseSurveyPlugin().maxrec == 10000

    cand = CandidateRecord(candidate_id="NEP_STAR", ra_deg=270.0, dec_deg=66.5)
    plugin = NeowiseSurveyPlugin(maxrec=3, use_gator=True)

    allwise_xml = _votable_xml(["w1mpro", "w2mpro"], [[13.8, 13.8]])
    cirrus_xml = _votable_xml(["w4sky"], [[10.0], [11.0]])
    trunc_neo_xml = _votable_xml(
        ["mjd", "w1mpro", "w1sigmpro", "w2mpro", "w2sigmpro", "qual_frame"],
        [
            [56700.0, 13.8, 0.02, 13.8, 0.02, 10],
            [57700.0, 13.9, 0.02, 13.9, 0.02, 10],
            [58700.0, 14.0, 0.02, 14.0, 0.02, 10],
        ],
    )

    def _dispatch(request: httpx.Request) -> httpx.Response:
        cat = request.url.params.get("catalog", "")
        rad = float(request.url.params.get("radius", "3"))
        if cat == "allwise_p3as_psd" and rad > 30.0:
            return httpx.Response(200, text=cirrus_xml, headers={"content-type": "text/xml"})
        if cat == "allwise_p3as_psd":
            return httpx.Response(200, text=allwise_xml, headers={"content-type": "text/xml"})
        return httpx.Response(200, text=trunc_neo_xml, headers={"content-type": "text/xml"})

    with respx.mock(assert_all_called=True) as router:
        router.get(IRSA_GATOR_ENDPOINT).mock(side_effect=_dispatch)
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
            )
            payload = await plugin.fetch(cand, client)

    assert payload.status == FetchStatus.TRUNCATED_ABORT
    rec = payload.records[0]
    assert rec["lightcurve_stats"]["status"] == "TRUNCATED_ABORT"
    assert rec["w1_reduced_chi2"] is None
    assert rec["w2_reduced_chi2"] is None
    assert rec["w1_slope_mag_yr"] is None
    assert rec["w2_slope_mag_yr"] is None
    assert rec["stetson_j_w1_w2"] is None
