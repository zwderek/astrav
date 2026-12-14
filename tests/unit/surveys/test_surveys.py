"""Unit tests for ArchiveClient/respx MAXREC abort, Gaia DR4 OBMT guard, MOC, and bounds."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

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
from astrav.surveys.http_archive import HttpxArchiveClient, _parse_retry_after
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
        fetch_variability=False,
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

    buf_zero = BytesIO()
    fits.PrimaryHDU(data=np.zeros((16, 16), dtype=np.float32)).writeto(buf_zero)
    fits_zero_bytes = buf_zero.getvalue()

    zero_core_arr = np.ones((32, 32), dtype=np.float32) * 5.0
    zero_core_arr[13:20, 13:20] = 0.0
    buf_zero_core = BytesIO()
    fits.PrimaryHDU(data=zero_core_arr).writeto(buf_zero_core)
    fits_zero_core_bytes = buf_zero_core.getvalue()

    # 3D Legacy cube with one empty zero channel and two valid channels must still pass.
    cube_arr = np.ones((3, 16, 16), dtype=np.float32) * 2.0
    cube_arr[0] = 0.0
    buf_cube = BytesIO()
    fits.PrimaryHDU(data=cube_arr).writeto(buf_cube)
    fits_cube_bytes = buf_cube.getvalue()

    assert has_fits_magic(fits_ok_bytes) is True
    assert has_fits_magic(fits_gz_bytes) is True
    assert has_fits_magic(b"<!doctype html><html>error</html>") is False
    assert has_fits_magic(b"\x1f\x8bcorrupt") is False
    assert fits_has_finite_pixels(fits_ok_bytes) is True
    assert fits_has_finite_pixels(fits_gz_bytes) is True
    assert fits_has_finite_pixels(fits_nan_bytes) is False
    assert fits_has_finite_pixels(fits_zero_bytes) is False
    assert fits_has_finite_pixels(fits_zero_core_bytes) is False
    assert fits_has_finite_pixels(fits_cube_bytes) is True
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


@pytest.mark.unit
@pytest.mark.asyncio
async def test_pooled_http_client_reuse_and_aclose_lifecycle(tmp_path: Path) -> None:
    """Internal HttpxArchiveClient shares one pooled AsyncClient and closes it cleanly."""
    endpoint = "https://example.org/tap/sync"
    archive = HttpxArchiveClient()
    assert archive._client is None

    with respx.mock(assert_all_called=True) as router:
        router.post(endpoint).mock(return_value=httpx.Response(200, json={"rows": [{"a": 1}]}))
        async with SurveyClient(archive_client=archive, cache_dir=tmp_path / "cache") as client:
            p1 = await client.query_tap(
                "s", "example.org", endpoint, "SELECT 1", candidate_id="c1", maxrec=5
            )
            first_http = archive._client
            assert first_http is not None
            assert not first_http.is_closed

            p2 = await client.query_tap(
                "s", "example.org", endpoint, "SELECT 2", candidate_id="c2", maxrec=5
            )
            assert archive._client is first_http

    assert p1.status == FetchStatus.OK
    assert p2.status == FetchStatus.OK
    assert first_http.is_closed
    assert archive._client is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_transient_retries_backoff_retry_after_and_4xx_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Transient transport/408/429/5xx errors retry with backoff + Retry-After up to 60s."""
    assert _parse_retry_after("120") == pytest.approx(60.0)
    assert _parse_retry_after("7.5") == pytest.approx(7.5)
    assert _parse_retry_after("invalid") is None

    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(float(delay))

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

    endpoint = "https://example.org/tap/sync"
    with respx.mock(assert_all_called=True) as router:
        route = router.post(endpoint).mock(
            side_effect=[
                httpx.ReadTimeout("timeout"),
                httpx.ConnectError("reset"),
                httpx.Response(408, text="Request Timeout"),
                httpx.Response(429, headers={"Retry-After": "95"}, text="Too Many Requests"),
                httpx.Response(500, text="Internal Server Error"),
                httpx.Response(503, headers={"Retry-After": "4.5"}, text="Service Unavailable"),
                httpx.Response(200, json={"rows": [{"ok": 1}]}),
            ]
        )
        async with (
            httpx.AsyncClient() as http,
            SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
                max_retries=6,
                retry_base_delay_s=0.5,
                retry_max_delay_s=60.0,
            ) as client,
        ):
            payload = await client.query_tap(
                "s", "example.org", endpoint, "SELECT 1", candidate_id="c1", maxrec=5
            )

    assert payload.status == FetchStatus.OK
    assert route.call_count == 7
    # Delays: attempt 1 -> 0.5, attempt 2 -> 1.0, attempt 3 -> 2.0,
    # attempt 4 (Retry-After: 95 capped at 60.0) -> 60.0,
    # attempt 5 (500) -> 8.0, attempt 6 (Retry-After: 4.5) -> 4.5.
    assert sleeps == pytest.approx([0.5, 1.0, 2.0, 60.0, 8.0, 4.5])

    # Non-retryable 404 logs HTTP status and maps to CLIENT_ERROR without retry.
    err_url = "https://example.org/missing.fits"
    caplog.set_level(logging.WARNING, logger="astrav.surveys.http_archive")
    with respx.mock(assert_all_called=True) as router:
        err_route = router.get(err_url).mock(return_value=httpx.Response(404, text="Not Found"))
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache2",
                max_retries=3,
            )
            res = await client.fetch_cutout(
                "cut", "example.org", err_url, candidate_id="c1", artifact_name="x.fits"
            )
    assert res.status == FetchStatus.CLIENT_ERROR
    assert err_route.call_count == 1
    assert any("404" in rec.message for rec in caplog.records)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_o1_cache_byte_counter_avoids_rglob_until_exceeding_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cache byte counter seeds once per directory and only runs rglob prune above max bytes."""
    cache_dir = tmp_path / "o1_cache"
    cache_dir.mkdir()
    seed_file = cache_dir / "seed.bin"
    seed_file.write_bytes(b"a" * 50)

    rglob_calls = 0
    real_rglob = Path.rglob

    def _counting_rglob(self: Path, pattern: str, **kwargs: Any) -> Any:
        nonlocal rglob_calls
        if self.resolve() == cache_dir.resolve():
            rglob_calls += 1
        return real_rglob(self, pattern, **kwargs)

    monkeypatch.setattr(Path, "rglob", _counting_rglob)

    url = "https://example.org/blob"
    with respx.mock(assert_all_called=True) as router:
        router.get(url).mock(
            side_effect=[
                httpx.Response(200, content=b"b" * 30),
                httpx.Response(200, content=b"c" * 30),
                httpx.Response(200, content=b"d" * 60),
            ]
        )
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=cache_dir,
                cache_max_bytes=120,
            )
            # First write seeds once (rglob_calls == 1): 50 + 30 = 80 <= 120 (no prune).
            await client.fetch_cutout(
                "s", "example.org", url, candidate_id="c1", artifact_name="a1", params={"i": 1}
            )
            assert rglob_calls == 1
            assert client.cache_total_bytes == 80

            # Second write stays under limit: 80 + 30 = 110 <= 120 (ZERO extra rglob!).
            await client.fetch_cutout(
                "s", "example.org", url, candidate_id="c2", artifact_name="a2", params={"i": 2}
            )
            assert rglob_calls == 1
            assert client.cache_total_bytes == 110

            # Third write pushes total to 170 > 120 -> triggers single prune_cache() rglob.
            await client.fetch_cutout(
                "s", "example.org", url, candidate_id="c3", artifact_name="a3", params={"i": 3}
            )
            assert rglob_calls == 2
            assert client.cache_total_bytes <= 120


@pytest.mark.unit
@pytest.mark.asyncio
async def test_pooled_http_client_does_not_leak_session_cookies_across_hosts(
    tmp_path: Path,
) -> None:
    """Host-scoped session cookies are sent only to their owning host on the pooled client."""
    gaia_login = "https://gea.esac.esa.int/tap-server/login"
    gaia_tap = "https://gea.esac.esa.int/tap-server/tap/sync"
    irsa_tap = "https://irsa.ipac.caltech.edu/TAP/sync"

    with respx.mock(assert_all_called=True) as router:
        router.post(gaia_login).mock(
            return_value=httpx.Response(
                200, headers={"Set-Cookie": "JSESSIONID=gaia_secret_cookie; Path=/"}
            )
        )
        gaia_route = router.post(gaia_tap).mock(
            return_value=httpx.Response(200, json={"rows": [{"source_id": 1}]})
        )
        irsa_route = router.post(irsa_tap).mock(
            return_value=httpx.Response(200, json={"rows": [{"mjd": 60000.0}]})
        )
        async with SurveyClient(cache_dir=tmp_path / "cache") as client:
            st = await client.authenticate_form(
                "gea.esac.esa.int",
                gaia_login,
                username="u",
                password="p",
            )
            assert st == FetchStatus.OK
            p_gaia = await client.query_tap(
                "gaia_dr4", "gea.esac.esa.int", gaia_tap, "SELECT 1", candidate_id="c1", maxrec=5
            )
            p_irsa = await client.query_tap(
                "neowise",
                "irsa.ipac.caltech.edu",
                irsa_tap,
                "SELECT 1",
                candidate_id="c1",
                maxrec=5,
            )

    assert p_gaia.status == FetchStatus.OK
    assert p_irsa.status == FetchStatus.OK
    gaia_cookie_hdr = gaia_route.calls[0].request.headers.get("cookie", "")
    irsa_cookie_hdr = irsa_route.calls[0].request.headers.get("cookie", "")
    assert "JSESSIONID=gaia_secret_cookie" in gaia_cookie_hdr
    assert "gaia_secret_cookie" not in irsa_cookie_hdr
    assert irsa_cookie_hdr == ""


@pytest.mark.unit
@pytest.mark.asyncio
async def test_redirect_cookie_cleared_unconditionally_and_votable_td_binary_rejected(
    tmp_path: Path,
) -> None:
    """Redirect-hop cookies are cleared; unparsed BINARY VOTables return CLIENT_ERROR."""
    start_url = "https://archive-a.example.org/start"
    final_url = "https://archive-a.example.org/final"
    other_url = "https://archive-b.example.org/data"
    tap_url = "https://simbad.example.org/tap/sync"

    binary_votable = (
        '<VOTABLE version="1.3"><RESOURCE type="results">'
        '<INFO name="QUERY_STATUS" value="OK"/>'
        '<TABLE><FIELD name="main_id"/><DATA><BINARY2><STREAM>AAAA</STREAM></BINARY2></DATA>'
        "</TABLE></RESOURCE></VOTABLE>"
    )
    td_votable = (
        '<VOTABLE version="1.3"><RESOURCE type="results">'
        '<INFO name="QUERY_STATUS" value="OK"/>'
        '<TABLE><FIELD name="main_id"/><DATA><TABLEDATA><TR><TD>HD 1</TD></TR></TABLEDATA></DATA>'
        "</TABLE></RESOURCE></VOTABLE>"
    )

    with respx.mock(assert_all_called=True) as router:
        router.get(start_url).mock(
            return_value=httpx.Response(
                302,
                headers={
                    "Location": final_url,
                    "Set-Cookie": "REDIR_TOK=leak_me_not; Path=/",
                },
            )
        )
        router.get(final_url).mock(return_value=httpx.Response(200, json={"ok": True}))
        other_route = router.get(other_url).mock(return_value=httpx.Response(200, json={"ok": 2}))
        tap_route = router.post(tap_url).mock(
            side_effect=[
                httpx.Response(400, text="json unsupported"),
                httpx.Response(200, text=td_votable, headers={"content-type": "text/xml"}),
                httpx.Response(200, text=binary_votable, headers={"content-type": "text/xml"}),
            ]
        )

        async with SurveyClient(cache_dir=tmp_path / "cache", max_retries=0) as client:
            p1 = await client.fetch_json("a", "archive-a.example.org", start_url, candidate_id="c1")
            p2 = await client.fetch_json("b", "archive-b.example.org", other_url, candidate_id="c2")
            p_td = await client.query_tap(
                "simbad", "simbad.example.org", tap_url, "SELECT 1", candidate_id="c3", maxrec=5
            )
            p_bin = await client.query_tap(
                "simbad",
                "simbad.example.org",
                tap_url,
                "SELECT 2",
                candidate_id="c4",
                maxrec=5,
                tap_format="votable",
            )

    assert p1.status == FetchStatus.OK
    assert p2.status == FetchStatus.OK
    assert other_route.calls[0].request.headers.get("cookie", "") == ""
    # HTTP 400 JSON fallback must request FORMAT=votable/td.
    fallback_body = tap_route.calls[1].request.content.decode("utf-8", errors="replace")
    assert "FORMAT=votable%2Ftd" in fallback_body or "FORMAT=votable/td" in fallback_body
    assert p_td.status == FetchStatus.OK
    assert p_td.records == [{"main_id": "HD 1"}]
    # Unparsed BINARY2 VOTable must return CLIENT_ERROR, never silent EMPTY_VERIFIED.
    assert p_bin.status == FetchStatus.CLIENT_ERROR
    assert p_bin.records == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_retry_releases_semaphore_and_lease_during_sleep_and_atomic_cache_prune(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host semaphore and lease are released across retry sleeps; prune handles vanished files."""
    active_leases = 0
    max_leases_during_sleep = 0
    sem_locked_during_sleep: list[bool] = []

    class _TrackingLease:
        def acquire(self, host: str, ttl_s: float = 30.0) -> Any:
            from contextlib import asynccontextmanager

            @asynccontextmanager
            async def _ctx() -> Any:
                nonlocal active_leases
                active_leases += 1
                try:
                    yield f"lease:{host}:{ttl_s}"
                finally:
                    active_leases -= 1

            return _ctx()

    endpoint = "https://retry-host.example.org/tap/sync"
    client: SurveyClient | None = None

    async def _checking_sleep(_delay: float) -> None:
        nonlocal max_leases_during_sleep
        max_leases_during_sleep = max(max_leases_during_sleep, active_leases)
        assert client is not None
        sem_locked_during_sleep.append(client._host_semaphore("retry-host.example.org").locked())

    monkeypatch.setattr(asyncio, "sleep", _checking_sleep)

    with respx.mock(assert_all_called=True) as router:
        router.post(endpoint).mock(
            side_effect=[
                httpx.Response(503, headers={"Retry-After": "1.0"}, text="busy"),
                httpx.Response(200, json={"rows": [{"ok": 1}]}),
            ]
        )
        async with (
            httpx.AsyncClient() as http,
            SurveyClient(
                archive_client=HttpxArchiveClient(http),
                rate_limit_lease=_TrackingLease(),
                cache_dir=tmp_path / "atomic_cache",
                max_concurrent_jobs_per_host=1,
                max_retries=2,
            ) as sc,
        ):
            client = sc
            payload = await sc.query_tap(
                "s",
                "retry-host.example.org",
                endpoint,
                "SELECT 1",
                candidate_id="c1",
                maxrec=5,
            )
            # No leftover .tmp files after atomic os.replace cache write.
            assert not list((tmp_path / "atomic_cache").glob("*.tmp"))

            # Simulate concurrent deletion during prune_cache -> no FileNotFoundError.
            vanished = tmp_path / "atomic_cache" / "vanished.bin"
            vanished.write_bytes(b"x" * 200)
            real_stat = Path.stat

            def _flaky_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
                if self.name == "vanished.bin":
                    raise FileNotFoundError(self)
                return real_stat(self, *args, **kwargs)

            monkeypatch.setattr(Path, "stat", _flaky_stat)
            sc.prune_cache(max_bytes=10)

    assert payload.status == FetchStatus.OK
    assert max_leases_during_sleep == 0
    assert sem_locked_during_sleep == [False]
