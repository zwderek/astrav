"""Unit tests for ArchiveClient/respx MAXREC abort, Gaia DR4 OBMT guard, MOC, and bounds."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx
from pydantic import ValidationError

from astrav.core.schemas import CandidateRecord, FetchStatus
from astrav.surveys.builtin.gaia_dr4 import (
    DATAMODEL_GAIA,
    DATAMODEL_STANDARD,
    DR3_NEIGHBOURHOOD_TABLE,
    GaiaDr4SurveyPlugin,
    normalize_gaia_dr4_obmt,
)
from astrav.surveys.client import SurveyClient
from astrav.surveys.http_archive import HttpxArchiveClient
from astrav.surveys.moc_router import MocSurveyRouter, healpix_nested_index
from astrav.surveys.tools import (
    BoundedCutoutInput,
    LiteratureAliasInput,
    build_network_survey_tools,
)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_archive_client_respx_maxrec_truncation_abort(tmp_path: Path) -> None:
    """TAP query returning ``row_count == maxrec`` must return ``FetchStatus.TRUNCATED_ABORT``."""
    endpoint = "https://gea.esac.esa.int/tap-server/tap/sync"
    with respx.mock(assert_all_called=True) as router:
        router.post(endpoint).mock(
            return_value=httpx.Response(
                200,
                json={"rows": [{"source_id": 1}, {"source_id": 2}, {"source_id": 3}]},
            )
        )
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
            )
            payload = await client.query_tap(
                "gaia_dr4",
                "gea.esac.esa.int",
                endpoint,
                "SELECT TOP 3 source_id FROM gaiadr4.gaia_source",
                candidate_id="star_trunc",
                maxrec=3,
            )
    assert payload.status == FetchStatus.TRUNCATED_ABORT
    assert payload.row_count == 3
    assert any("tap_truncated_abort" in w for w in payload.warnings)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_archive_client_respx_empty_timeout_and_cache(tmp_path: Path) -> None:
    """Verify EMPTY_VERIFIED, TIMEOUT_UNVERIFIED, and OK LRU disk caching."""
    endpoint = "https://irsa.ipac.caltech.edu/TAP/sync"
    with respx.mock(assert_all_called=True) as router:
        route = router.post(endpoint).mock(
            side_effect=[
                httpx.Response(200, json={"rows": []}),
                httpx.ReadTimeout("timeout"),
                httpx.Response(200, json={"rows": [{"mjd": 59000.0}]}),
            ]
        )
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
                max_retries=0,
            )
            empty = await client.query_tap(
                "neowise",
                "irsa.ipac.caltech.edu",
                endpoint,
                "SELECT 1",
                candidate_id="c1",
                maxrec=5,
            )
            timed = await client.query_tap(
                "neowise",
                "irsa.ipac.caltech.edu",
                endpoint,
                "SELECT 2",
                candidate_id="c2",
                maxrec=5,
            )
            ok1 = await client.query_tap(
                "neowise",
                "irsa.ipac.caltech.edu",
                endpoint,
                "SELECT 3",
                candidate_id="c3",
                maxrec=5,
            )
            # Second identical query must serve from LRU disk cache without hitting HTTP again.
            ok2 = await client.query_tap(
                "neowise",
                "irsa.ipac.caltech.edu",
                endpoint,
                "SELECT 3",
                candidate_id="c3",
                maxrec=5,
            )
            assert route.call_count == 3

    assert empty.status == FetchStatus.EMPTY_VERIFIED
    assert timed.status == FetchStatus.TIMEOUT_UNVERIFIED
    assert ok1.status == FetchStatus.OK
    assert ok2.status == FetchStatus.OK
    assert ok2.records == [{"mjd": 59000.0}]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gaia_dr4_obmt_nanosecond_guard_and_dr3_neighbourhood(tmp_path: Path) -> None:
    """Gaia DR4 plugin uses ``dr3_neighbourhood`` and auto-corrects OBMT nanosecond bug."""
    cand = CandidateRecord(
        candidate_id="gaia_star",
        ra_deg=210.5,
        dec_deg=54.3,
        gaia_source_id=123456789012345678,
    )
    plugin = GaiaDr4SurveyPlugin(
        datamodel=DATAMODEL_GAIA,
        maxrec=100,
        auto_authenticate=False,
        fetch_neighbors=False,
        fetch_nss=False,
    )
    adql = plugin.build_adql(cand)
    assert DR3_NEIGHBOURHOOD_TABLE in adql
    assert "123456789012345678" in adql

    # Verify DATAMODEL_STANDARD is accepted and unknown models fail.
    assert GaiaDr4SurveyPlugin(datamodel=DATAMODEL_STANDARD).datamodel == DATAMODEL_STANDARD
    with pytest.raises(ValueError, match="Invalid Gaia datamodel"):
        GaiaDr4SurveyPlugin(datamodel="BROKEN")

    endpoint = "https://gea.esac.esa.int/tap-server/tap/sync"
    ns_records = [
        {"dr4_source_id": 1, "observation_time": 1.85e15},
        {"dr4_source_id": 2, "observation_time": 1.90e15},
    ]
    with respx.mock(assert_all_called=True) as router:
        router.post(endpoint).mock(return_value=httpx.Response(200, json={"rows": ns_records}))
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
            )
            payload = await plugin.fetch(cand, client)

    assert payload.status == FetchStatus.OK
    assert "gaia_dr4_obmt_ns_bug_corrected" in payload.warnings
    assert payload.records[0]["observation_time"] == pytest.approx(1.85e6)
    assert payload.records[0]["obmt_unit"] == "s_corrected_from_ns"

    # Normal second-scale OBMT timestamps must NOT be rescaled.
    clean, fixed = normalize_gaia_dr4_obmt([{"observation_time": 1.85e6}])
    assert fixed is False
    assert clean[0]["observation_time"] == pytest.approx(1.85e6)

    # Non-finite NaN alongside valid seconds must NOT trigger ns conversion.
    nan_mix, nan_fixed = normalize_gaia_dr4_obmt(
        [{"observation_time": 100.0}, {"observation_time": float("nan")}]
    )
    assert nan_fixed is False
    assert nan_mix[0]["observation_time"] == pytest.approx(100.0)

    # VOTable XML <TD> string values in nanoseconds MUST be parsed and converted.
    str_recs, str_fixed = normalize_gaia_dr4_obmt([{"observation_time": "2.5e15"}])
    assert str_fixed is True
    assert str_recs[0]["observation_time"] == pytest.approx(2.5e6)
    assert str_recs[0]["obmt_unit"] == "s_corrected_from_ns"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tap_error_and_unknown_format_never_empty_verified(tmp_path: Path) -> None:
    """VOTable QUERY_STATUS=ERROR, corrupt XML, and unknown text must NOT be EMPTY_VERIFIED."""
    endpoint = "https://gea.esac.esa.int/tap-server/tap/sync"
    votable_error = (
        '<VOTABLE><RESOURCE type="results">'
        '<INFO name="QUERY_STATUS" value="ERROR">ADQL syntax error</INFO>'
        "</RESOURCE></VOTABLE>"
    )
    with respx.mock(assert_all_called=True) as router:
        router.post(endpoint).mock(
            side_effect=[
                httpx.Response(200, text=votable_error, headers={"content-type": "text/xml"}),
                httpx.Response(200, text="<VOTABLE><broken", headers={"content-type": "text/xml"}),
                httpx.Response(
                    200, text="Gateway error page", headers={"content-type": "text/plain"}
                ),
            ]
        )
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
                max_retries=0,
            )
            r_err = await client.query_tap(
                "gaia_dr4", "gea.esac.esa.int", endpoint, "SELECT BAD1", candidate_id="e1", maxrec=5
            )
            r_xml = await client.query_tap(
                "gaia_dr4", "gea.esac.esa.int", endpoint, "SELECT BAD2", candidate_id="e2", maxrec=5
            )
            r_txt = await client.query_tap(
                "gaia_dr4", "gea.esac.esa.int", endpoint, "SELECT BAD3", candidate_id="e3", maxrec=5
            )

    assert r_err.status == FetchStatus.TIMEOUT_UNVERIFIED
    assert r_xml.status == FetchStatus.TIMEOUT_UNVERIFIED
    assert r_txt.status == FetchStatus.TIMEOUT_UNVERIFIED


@pytest.mark.unit
@pytest.mark.asyncio
async def test_http_400_tap_votable_fallback_and_non_retryable_status_no_crash(
    tmp_path: Path,
) -> None:
    """HTTP 400 on JSON TAP falls back to VOTable; HTTP 500/404 never raises uncaught."""
    endpoint = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync"
    votable_ok = (
        '<VOTABLE><RESOURCE type="results">'
        '<INFO name="QUERY_STATUS" value="OK"/>'
        '<TABLE><FIELD name="obs_publisher_did"/>'
        "<DATA><TABLEDATA><TR><TD>ivo://cadc/vlass1</TD></TR></TABLEDATA></DATA>"
        "</TABLE></RESOURCE></VOTABLE>"
    )
    with respx.mock(assert_all_called=True) as router:
        router.post(endpoint).mock(
            side_effect=[
                httpx.Response(400, text="Unsupported FORMAT=json"),
                httpx.Response(200, text=votable_ok, headers={"content-type": "text/xml"}),
                httpx.Response(500, text="Internal Server Error"),
            ]
        )
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
                max_retries=0,
            )
            ok = await client.query_tap(
                "vlass",
                "ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca",
                endpoint,
                "SELECT 1",
                candidate_id="c1",
                maxrec=5,
            )
            err500 = await client.query_tap(
                "vlass",
                "ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca",
                endpoint,
                "SELECT 2",
                candidate_id="c2",
                maxrec=5,
            )

    assert ok.status == FetchStatus.OK
    assert ok.records == [{"obs_publisher_did": "ivo://cadc/vlass1"}]
    assert err500.status == FetchStatus.TIMEOUT_UNVERIFIED


@pytest.mark.unit
@pytest.mark.asyncio
async def test_http_4xx_maps_to_client_error_across_transports_and_fits_helpers(
    tmp_path: Path,
) -> None:
    """Non-retryable HTTP 4xx maps to CLIENT_ERROR across TAP/Gator/SCS/JSON/bytes."""
    import gzip
    from io import BytesIO

    import numpy as np
    from astropy.io import fits

    from astrav.surveys.http_archive import fits_has_finite_pixels, has_fits_magic

    buf_ok = BytesIO()
    fits.PrimaryHDU(data=np.ones((4, 4), dtype=np.float32)).writeto(buf_ok)
    fits_ok_bytes = buf_ok.getvalue()
    fits_gz_bytes = gzip.compress(fits_ok_bytes)

    buf_nan = BytesIO()
    fits.PrimaryHDU(data=np.full((4, 4), np.nan, dtype=np.float32)).writeto(buf_nan)
    fits_nan_bytes = buf_nan.getvalue()

    assert has_fits_magic(fits_ok_bytes) is True
    assert has_fits_magic(fits_gz_bytes) is True
    assert has_fits_magic(b"<!doctype html><html>error</html>") is False
    assert has_fits_magic(b"\x1f\x8bcorrupt") is False
    assert fits_has_finite_pixels(fits_ok_bytes) is True
    assert fits_has_finite_pixels(fits_gz_bytes) is True
    assert fits_has_finite_pixels(fits_nan_bytes) is False
    assert fits_has_finite_pixels(b"<html>not fits</html>") is False

    # Scaled uint16 (BZERO/BSCALE) FITS on disk must pass memmap fallback cleanly.
    uint16_path = tmp_path / "scaled_uint16.fits"
    fits.PrimaryHDU(data=np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)).writeto(uint16_path)
    assert has_fits_magic(uint16_path) is True
    assert fits_has_finite_pixels(uint16_path) is True

    # Gzipped FITS with a long filename header (> 64 bytes before deflate stream) cached as .bin.
    long_gz_path = tmp_path / "cached_long_header.bin"
    long_name = "euclid_dr1_vis_cutout_" + ("x" * 80) + ".fits"
    with (
        long_gz_path.open("wb") as raw_out,
        gzip.GzipFile(filename=long_name, mode="wb", fileobj=raw_out) as gz_out,
    ):
        gz_out.write(fits_ok_bytes)
    assert has_fits_magic(long_gz_path) is True
    assert fits_has_finite_pixels(long_gz_path) is True

    tap_url = "https://example.org/tap/sync"
    gator_url = "https://example.org/gator"
    scs_url = "https://example.org/scs"
    json_url = "https://example.org/api/query"
    cut_url = "https://example.org/cutout.fits"

    with respx.mock(assert_all_called=True) as router:
        router.post(tap_url).mock(return_value=httpx.Response(403, text="Forbidden"))
        router.get(gator_url).mock(return_value=httpx.Response(400, text="Bad catalog"))
        router.get(scs_url).mock(return_value=httpx.Response(404, text="Not found"))
        router.get(json_url).mock(return_value=httpx.Response(422, text="Bad param"))
        router.get(cut_url).mock(return_value=httpx.Response(404, text="Missing cutout"))
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
                max_retries=0,
            )
            r_tap = await client.query_tap(
                "t", "example.org", tap_url, "SELECT 1", candidate_id="c1", maxrec=5
            )
            r_gator = await client.query_gator(
                "g", "example.org", gator_url, {"catalog": "bad"}, candidate_id="c1", maxrec=5
            )
            r_scs = await client.query_scs(
                "s", "example.org", scs_url, {"RA": "1"}, candidate_id="c1", maxrec=5
            )
            r_json = await client.fetch_json(
                "j", "example.org", json_url, candidate_id="c1", params={"q": "x"}
            )
            r_cut = await client.fetch_cutout(
                "c",
                "example.org",
                cut_url,
                candidate_id="c1",
                artifact_name="c1.fits",
                require_fits=True,
            )

    assert r_tap.status == FetchStatus.CLIENT_ERROR
    assert r_gator.status == FetchStatus.CLIENT_ERROR
    assert r_scs.status == FetchStatus.CLIENT_ERROR
    assert r_json.status == FetchStatus.CLIENT_ERROR
    assert r_cut.status == FetchStatus.CLIENT_ERROR
    assert r_cut.artifacts == {}


@pytest.mark.unit
def test_moc_survey_router_and_network_tool_bounds(tmp_path: Path) -> None:
    """Verify ``MocSurveyRouter`` (with astropy Longitude/Latitude) and ``radius_arcsec <= 120``."""
    router = MocSurveyRouter()
    router.register_cone("legacy_dr10", ra_deg=150.0, dec_deg=2.0, radius_deg=1.0, max_depth=8)
    assert router.surveys_covering(150.0, 2.0) == ["legacy_dr10"]
    assert router.surveys_covering(10.0, -45.0) == []
    assert isinstance(healpix_nested_index(150.0, 2.0, depth=8), int)

    tools = build_network_survey_tools(SurveyClient(cache_dir=tmp_path / "cache"))
    assert set(tools) == {"literature_alias_clearance", "bounded_cutout_fetch"}
    assert all(spec.network_required and spec.read_only for spec in tools.values())

    with pytest.raises(ValidationError):
        LiteratureAliasInput(candidate_id="c1", ra_deg=10.0, dec_deg=0.0, radius_arcsec=120.1)
    with pytest.raises(ValidationError):
        BoundedCutoutInput(candidate_id="c1", ra_deg=360.0, dec_deg=0.0, radius_arcsec=30.0)
