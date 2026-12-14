"""Offline respx unit tests for Legacy waterfall, Radio SNR, and VettingSurveyPlugin."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import astropy.units as u
import httpx
import numpy as np
import pytest
import respx
from astropy.coordinates import SkyCoord
from astropy.io import fits

from astrav.core.schemas import CandidateRecord, FetchStatus
from astrav.surveys.builtin import VettingSurveyPlugin as ExportedVettingPlugin
from astrav.surveys.builtin.legacy import (
    CDS_HIPS2FITS_URL,
    IRSA_SIA_ENDPOINT,
    IRSA_TAP_ENDPOINT,
    LEGACY_CUTOUT_URL,
    MAST_CAOM_TAP_URL,
    TIER_RESOLUTION_ARCSEC,
    LegacyDr10SurveyPlugin,
)
from astrav.surveys.builtin.radio import (
    CADC_DATALINK_ENDPOINT,
    CADC_SODA_ENDPOINT,
    CADC_TAP_ENDPOINT,
    CASDA_SODA_ENDPOINT,
    CASDA_TAP_ENDPOINT,
    LOTSS_CUTOUT_ENDPOINT,
    RadioCutoutSurveyPlugin,
    measure_radio_cutout_snr,
)
from astrav.surveys.builtin.vetting import (
    EROSITA_DR2_SCS_ENDPOINT,
    NASA_ADS_SEARCH_ENDPOINT,
    SDSS5_VALIS_CONE_ENDPOINT,
    SIMBAD_TAP_ENDPOINT,
    SKYBOT_CONE_ENDPOINT,
    VSX_VIZIER_TAP_ENDPOINT,
    XMM_5DR15_TAP_ENDPOINT,
    VettingSurveyPlugin,
    build_vsx_adql,
)
from astrav.surveys.client import SurveyClient
from astrav.surveys.http_archive import HttpxArchiveClient
from astrav.surveys.moc_router import EUCLID_DR1_MOC_FILENAME, MocSurveyRouter


def _make_radio_fits_bytes(
    ra_deg: float,
    dec_deg: float,
    *,
    peak_jy: float = 0.01,
    noise_sigma: float = 0.0005,
    size: int = 64,
    pixscale_arcsec: float = 1.0,
) -> bytes:
    rng = np.random.default_rng(7)
    data = rng.normal(0.0, noise_sigma, size=(size, size)).astype(np.float32)
    if peak_jy > 0.0:
        data[size // 2, size // 2] = peak_jy
    hdr = fits.Header()
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRPIX1"] = size / 2.0 + 1.0
    hdr["CRPIX2"] = size / 2.0 + 1.0
    hdr["CRVAL1"] = ra_deg
    hdr["CRVAL2"] = dec_deg
    hdr["CDELT1"] = -pixscale_arcsec / 3600.0
    hdr["CDELT2"] = pixscale_arcsec / 3600.0
    buf = BytesIO()
    fits.PrimaryHDU(data=data, header=hdr).writeto(buf)
    return buf.getvalue()


def _make_simple_fits_bytes(*, fill_nan: bool = False, size: int = 8) -> bytes:
    data = (
        np.full((size, size), np.nan, dtype=np.float32)
        if fill_nan
        else np.ones((size, size), dtype=np.float32)
    )
    buf = BytesIO()
    fits.PrimaryHDU(data=data).writeto(buf)
    return buf.getvalue()


def _make_wcs_fits_bytes(
    ra_deg: float,
    dec_deg: float,
    *,
    fill_nan: bool = False,
    size: int = 64,
    pixscale_arcsec: float = 0.1,
) -> bytes:
    data = (
        np.full((size, size), np.nan, dtype=np.float32)
        if fill_nan
        else np.ones((size, size), dtype=np.float32) * 5.0
    )
    hdr = fits.Header()
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRPIX1"] = size / 2.0 + 1.0
    hdr["CRPIX2"] = size / 2.0 + 1.0
    hdr["CRVAL1"] = ra_deg
    hdr["CRVAL2"] = dec_deg
    hdr["CDELT1"] = -pixscale_arcsec / 3600.0
    hdr["CDELT2"] = pixscale_arcsec / 3600.0
    buf = BytesIO()
    fits.PrimaryHDU(data=data, header=hdr).writeto(buf)
    return buf.getvalue()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_legacy_waterfall_euclid_dr10_resid_and_deblending_resolution(tmp_path: Path) -> None:
    """Waterfall records exact deblending_resolution_arcsec across HST/Euclid DR1/DR10/NIR tiers."""
    ra, dec = 53.709826, -24.526501
    euclid_cone = MocSurveyRouter.cone_moc(ra, dec, 1.0, max_depth=8)
    euclid_cone.save(str(tmp_path / EUCLID_DR1_MOC_FILENAME), format="fits", overwrite=True)

    cand = CandidateRecord(candidate_id="CH24_01", ra_deg=ra, dec_deg=dec)
    # Default check_hst_jwst must be False.
    assert LegacyDr10SurveyPlugin(moc_dir=tmp_path).check_hst_jwst is False

    plugin = LegacyDr10SurveyPlugin(moc_dir=tmp_path, maxrec=50, check_hst_jwst=True, size_px=16)
    valid_fits = _make_simple_fits_bytes()
    euclid_mosaic_url = "https://irsacloud.ipac.caltech.edu/ibe/data/euclid/dr1/MER/102021943/VIS/EUC_MER_BGSUB-MOSAIC-VIS_TILE102021943.fits"
    euclid_mosaic = _make_wcs_fits_bytes(ra, dec, size=64, pixscale_arcsec=0.1)

    def _range_mosaic(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("Range", "")
        if rng.startswith("bytes="):
            start_s, end_s = rng.removeprefix("bytes=").split("-", 1)
            start_i, end_i = int(start_s), int(end_s)
            return httpx.Response(206, content=euclid_mosaic[start_i : end_i + 1])
        return httpx.Response(200, content=euclid_mosaic)

    with respx.mock(assert_all_called=True) as router:
        router.post(MAST_CAOM_TAP_URL).mock(
            return_value=httpx.Response(
                200,
                json={"rows": [{"obs_collection": "HST", "obs_id": "hst_123"}]},
            )
        )
        router.post(IRSA_TAP_ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                json={
                    "rows": [
                        {
                            "object_id": "12345",
                            "ra": ra,
                            "dec": dec,
                            "vis_det": 1,
                            "flux_vis_psf": 120.0,
                        }
                    ]
                },
            )
        )
        router.get(IRSA_SIA_ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                json={
                    "rows": [
                        {
                            "obs_id": "102021943_VIS",
                            "energy_bandpassname": "VIS",
                            "dataproduct_subtype": "science",
                            "access_url": euclid_mosaic_url,
                        }
                    ]
                },
            )
        )
        router.get(euclid_mosaic_url).mock(side_effect=_range_mosaic)
        router.get(CDS_HIPS2FITS_URL).mock(return_value=httpx.Response(200, content=valid_fits))
        router.get(LEGACY_CUTOUT_URL).mock(return_value=httpx.Response(200, content=valid_fits))
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
            )
            payload = await plugin.fetch(cand, client)

    assert payload.status == FetchStatus.OK
    rec = payload.records[0]
    assert rec["hst_obs_count"] == 1
    assert rec["euclid_covered"] is True
    assert rec["euclid_vis_det"] is True
    assert rec["euclid_mer_count"] == 1
    assert rec["euclid_mosaic_obs_id"] == "102021943_VIS"
    assert rec["optical_tier"] == "legacy_dr10"
    assert rec["has_residual"] is True
    assert rec["nir_tier"] == "vhs"
    # Best resolution is HST (0.10 arcsec) over Euclid (0.16), VHS (0.90), DR10 (1.10).
    assert rec["best_tier"] == "hst"
    assert rec["deblending_resolution_arcsec"] == pytest.approx(TIER_RESOLUTION_ARCSEC["hst"])
    assert "optical_fits" in payload.artifacts
    assert "residual_fits" in payload.artifacts
    assert "euclid_fits" in payload.artifacts
    assert "nir_fits" in payload.artifacts


@pytest.mark.unit
@pytest.mark.asyncio
async def test_legacy_default_disables_hst_jwst_with_not_run(tmp_path: Path) -> None:
    """Default LegacyDr10SurveyPlugin skips MAST and records tier_statuses['hst_jwst']=NOT_RUN."""
    custom_router = MocSurveyRouter()
    custom_router.register_mask("legacy_dr10", lambda *_a: True)
    custom_router.register_mask("euclid_dr1_foundation", lambda *_a: False)
    custom_router.register_mask("vhs_ukidss", lambda *_a: False)

    cand = CandidateRecord(candidate_id="NO_MAST", ra_deg=150.0, dec_deg=15.0)
    plugin = LegacyDr10SurveyPlugin(router=custom_router)
    valid_fits = _make_simple_fits_bytes()

    with respx.mock(assert_all_called=True) as router:
        router.get(LEGACY_CUTOUT_URL).mock(return_value=httpx.Response(200, content=valid_fits))
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
            )
            payload = await plugin.fetch(cand, client)

    assert payload.status == FetchStatus.OK
    rec = payload.records[0]
    assert rec["tier_statuses"]["hst_jwst"] == "NOT_RUN"
    assert "hst_jwst" not in rec["tiers_attempted"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_legacy_waterfall_decaps2_and_panstarrs1_fallback(tmp_path: Path) -> None:
    """Galactic plane target routes to DECaPS2; failed DECaPS2 falls back to Pan-STARRS1."""
    pt = SkyCoord(l=290.0 * u.deg, b=1.0 * u.deg, frame="galactic").icrs
    ra, dec = float(pt.ra.deg), float(pt.dec.deg)
    # Force dec > -30 via a custom router with decaps2 + panstarrs1 + no vhs_ukidss.
    custom_router = MocSurveyRouter()
    custom_router.register_mask("decaps2", lambda *_a: True)
    custom_router.register_mask("panstarrs1", lambda *_a: True)
    custom_router.register_mask("legacy_dr10", lambda *_a: False)
    custom_router.register_mask("euclid_dr1_foundation", lambda *_a: False)
    custom_router.register_mask("vhs_ukidss", lambda *_a: False)

    cand = CandidateRecord(candidate_id="PLANE_STAR", ra_deg=ra, dec_deg=dec)
    plugin = LegacyDr10SurveyPlugin(router=custom_router, check_hst_jwst=False)

    with respx.mock(assert_all_called=True) as router:
        router.get(LEGACY_CUTOUT_URL).mock(return_value=httpx.Response(404))
        router.get(CDS_HIPS2FITS_URL).mock(
            return_value=httpx.Response(200, content=_make_simple_fits_bytes())
        )
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
            )
            payload = await plugin.fetch(cand, client)

    assert payload.status == FetchStatus.OK
    rec = payload.records[0]
    assert rec["optical_tier"] == "panstarrs1"
    assert rec["deblending_resolution_arcsec"] == pytest.approx(
        TIER_RESOLUTION_ARCSEC["panstarrs1"]
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_radio_vlass_lotss_and_racs_cutouts_with_12arcsec_snr(tmp_path: Path) -> None:
    """Northern star fetches VLASS + LoTSS; southern (dec <= -40) fetches RACS and computes SNR."""
    north = CandidateRecord(candidate_id="RADIO_N", ra_deg=150.0, dec_deg=25.0)
    south = CandidateRecord(candidate_id="RADIO_S", ra_deg=150.0, dec_deg=-55.0)
    plugin = RadioCutoutSurveyPlugin(moc_dir=tmp_path, maxrec=20)

    vlass_fits = _make_radio_fits_bytes(150.0, 25.0, peak_jy=0.012, noise_sigma=0.0005)
    lotss_fits = _make_radio_fits_bytes(150.0, 25.0, peak_jy=0.0, noise_sigma=0.0005)
    racs_fits = _make_radio_fits_bytes(150.0, -55.0, peak_jy=0.008, noise_sigma=0.0004)

    datalink_xml = (
        '<VOTABLE><RESOURCE type="meta" utype="adhoc:service">'
        '<PARAM name="standardID" value="ivo://ivoa.net/std/SODA#sync-1.0"/>'
        '<GROUP name="inputParams">'
        '<PARAM name="ID" value="nrao:VLASS/VLASS4.1.subim.fits"/>'
        "</GROUP></RESOURCE></VOTABLE>"
    )
    with respx.mock(assert_all_called=True) as router:
        router.post(CADC_TAP_ENDPOINT).mock(
            return_value=httpx.Response(
                200, json={"rows": [{"obs_publisher_did": "ivo://cadc/vlass1"}]}
            )
        )
        router.get(CADC_DATALINK_ENDPOINT).mock(return_value=httpx.Response(200, text=datalink_xml))
        soda_route = router.get(CADC_SODA_ENDPOINT).mock(
            return_value=httpx.Response(200, content=vlass_fits)
        )
        router.get(LOTSS_CUTOUT_ENDPOINT).mock(return_value=httpx.Response(200, content=lotss_fits))

        router.post(CASDA_TAP_ENDPOINT).mock(
            return_value=httpx.Response(
                200, json={"rows": [{"obs_publisher_did": "ivo://casda/racs1"}]}
            )
        )
        router.get(CASDA_SODA_ENDPOINT).mock(return_value=httpx.Response(200, content=racs_fits))

        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
            )
            p_north = await plugin.fetch(north, client)
            p_south = await plugin.fetch(south, client)

    assert soda_route.calls[0].request.url.params["ID"] == "nrao:VLASS/VLASS4.1.subim.fits"
    assert p_north.status == FetchStatus.OK
    n_rec = p_north.records[0]
    assert n_rec["surveys_attempted"] == ["vlass", "lotss"]
    assert n_rec["primary_survey"] == "vlass"
    assert n_rec["aperture_radius_arcsec"] == pytest.approx(12.0)
    assert n_rec["peak_snr"] > 15.0
    assert n_rec["radio_detected_5sigma"] is True

    assert p_south.status == FetchStatus.OK
    s_rec = p_south.records[0]
    assert s_rec["surveys_attempted"] == ["racs"]
    assert s_rec["primary_survey"] == "racs"
    assert s_rec["peak_snr"] > 15.0
    assert s_rec["radio_detected_5sigma"] is True

    # Noise-only cutout directly measured has radio_detected_5sigma == False.
    noise_file = tmp_path / "noise.fits"
    noise_file.write_bytes(lotss_fits)
    noise_metrics = measure_radio_cutout_snr(noise_file, ra_deg=150.0, dec_deg=25.0)
    assert noise_metrics["snr_computed"] is True
    assert noise_metrics["radio_detected_5sigma"] is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_vetting_plugin_all_archives_and_timeout_preservation(tmp_path: Path) -> None:
    """VettingSurveyPlugin queries all 7 archives, sends ADS bearer token, and keeps timeouts."""
    assert ExportedVettingPlugin is VettingSurveyPlugin

    env_file = tmp_path / ".env"
    env_file.write_text("ADS_API_KEY=secret_ads_token_for_test\n")

    west_pt = SkyCoord(l=270.0 * u.deg, b=30.0 * u.deg, frame="galactic").icrs
    cand = CandidateRecord(
        candidate_id="VET_STAR",
        ra_deg=float(west_pt.ra.deg),
        dec_deg=float(west_pt.dec.deg),
        gaia_source_id=5085509597958589184,
        metadata={"tmass_id": "03345037-2431354"},
    )
    plugin = VettingSurveyPlugin(
        moc_dir=tmp_path, env_path=env_file, maxrec=50, check_xmm=True, check_vsx=True
    )
    assert plugin.name == "vetting"
    assert VettingSurveyPlugin(moc_dir=tmp_path).check_xmm is False
    assert VettingSurveyPlugin(moc_dir=tmp_path).check_vsx is False

    assert '"max"' in build_vsx_adql(10.0, 20.0)
    assert '"min"' in build_vsx_adql(10.0, 20.0)

    ero_xml = (
        '<VOTABLE><RESOURCE type="results"><INFO name="QUERY_STATUS" value="OK"/>'
        '<TABLE><FIELD name="iauname"/><DATA><TABLEDATA>'
        "<TR><TD>1eRASS J123</TD></TR></TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>"
    )
    with respx.mock(assert_all_called=True) as router:
        ero_route = router.get(EROSITA_DR2_SCS_ENDPOINT).mock(
            return_value=httpx.Response(200, text=ero_xml, headers={"content-type": "text/xml"})
        )
        router.post(XMM_5DR15_TAP_ENDPOINT).mock(side_effect=httpx.ReadTimeout("xsa downtime"))
        valis_route = router.get(SDSS5_VALIS_CONE_ENDPOINT).mock(
            return_value=httpx.Response(200, json={"results": [{"sdss_id": 999}]})
        )
        router.post(SIMBAD_TAP_ENDPOINT).mock(
            return_value=httpx.Response(
                200, json={"rows": [{"main_id": "HD 12345", "otype": "Star"}]}
            )
        )
        router.post(VSX_VIZIER_TAP_ENDPOINT).mock(
            return_value=httpx.Response(200, json={"rows": [{"Name": "V* ABC", "Type": "EA"}]})
        )
        # Return one far asteroid (442 arcsec > 30 arcsec) that must be filtered out.
        skybot_route = router.get(SKYBOT_CONE_ENDPOINT).mock(
            return_value=httpx.Response(
                200, json=[{"Num": 879639, "Name": "2014 ER24", "d (arcsec)": 442.314}]
            )
        )
        ads_route = router.get(NASA_ADS_SEARCH_ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                json={
                    "response": {
                        "docs": [
                            {
                                "bibcode": "2024AJ....168..109C",
                                "year": "2024",
                                "title": ["Mid-IR Excesses"],
                                "abstract": "Test abstract.",
                                "first_author": "Contardo, G.",
                            }
                        ]
                    }
                },
            )
        )

        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
                max_retries=0,
            )
            payload = await plugin.fetch(cand, client)

    # Optional 5XMM outage keeps healthy top-level OK with explicit per-archive warning.
    assert payload.status == FetchStatus.OK
    assert "vetting_sub_archive_unverified:5xmm_dr15" in payload.warnings
    assert ero_route.calls[0].request.url.params["CAT"] == "DR2_Main"
    assert valis_route.calls[0].request.url.params["release"] == "DR20"
    assert skybot_route.calls[0].request.url.params["-rs"] == "30.00"
    assert skybot_route.calls[0].request.url.params["-ep"] == "2016-01-01T12:00:00"
    rec = payload.records[0]
    assert rec["xray_detected"] is True
    assert rec["sub_statuses"]["5xmm_dr15"] == "TIMEOUT_UNVERIFIED"
    assert rec["simbad_main_id"] == "HD 12345"
    assert rec["is_vsx_variable"] is True
    assert rec["skybot_solar_system_hit"] is False
    assert rec["sub_statuses"]["skybot"] == "EMPTY_VERIFIED"
    assert rec["ads_bibcodes"] == ["2024AJ....168..109C"]
    assert ads_route.calls[0].request.headers["Authorization"] == "Bearer secret_ads_token_for_test"
    assert "secret_ads_token_for_test" not in payload.to_strict_json()

    # Core archive (SkyBoT) timeout keeps top-level and sub-status TIMEOUT_UNVERIFIED.
    cand_timeout = CandidateRecord(
        candidate_id="VET_TIMEOUT",
        ra_deg=float(west_pt.ra.deg) + 1.0,
        dec_deg=float(west_pt.dec.deg),
        gaia_source_id=12345,
    )
    with respx.mock(assert_all_called=True) as router:
        router.get(EROSITA_DR2_SCS_ENDPOINT).mock(
            return_value=httpx.Response(200, text="<VOTABLE><RESOURCE/></VOTABLE>")
        )
        router.post(XMM_5DR15_TAP_ENDPOINT).mock(
            return_value=httpx.Response(200, json={"rows": []})
        )
        router.get(SDSS5_VALIS_CONE_ENDPOINT).mock(
            return_value=httpx.Response(200, json={"results": []})
        )
        router.post(SIMBAD_TAP_ENDPOINT).mock(return_value=httpx.Response(200, json={"rows": []}))
        router.post(VSX_VIZIER_TAP_ENDPOINT).mock(
            return_value=httpx.Response(200, json={"rows": []})
        )
        router.get(SKYBOT_CONE_ENDPOINT).mock(side_effect=httpx.ReadTimeout("45s timeout"))
        router.get(NASA_ADS_SEARCH_ENDPOINT).mock(
            return_value=httpx.Response(200, json={"response": {"docs": []}})
        )
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache2",
                max_retries=0,
            )
            p_to = await plugin.fetch(cand_timeout, client)

    assert p_to.status == FetchStatus.TIMEOUT_UNVERIFIED
    assert p_to.records[0]["sub_statuses"]["skybot"] == "TIMEOUT_UNVERIFIED"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_vetting_default_disables_broken_xmm_and_vsx_with_not_run(tmp_path: Path) -> None:
    """Default VettingSurveyPlugin marks 5xmm_dr15 and vsx as NOT_RUN without hitting endpoints."""
    env_file = tmp_path / ".env"
    env_file.write_text("ADS_API_KEY=secret_ads_token\n")
    west_pt = SkyCoord(l=270.0 * u.deg, b=30.0 * u.deg, frame="galactic").icrs
    cand = CandidateRecord(
        candidate_id="VET_DEFAULT",
        ra_deg=float(west_pt.ra.deg),
        dec_deg=float(west_pt.dec.deg),
        gaia_source_id=5085509597958589184,
    )
    plugin = VettingSurveyPlugin(moc_dir=tmp_path, env_path=env_file, maxrec=50)

    with respx.mock(assert_all_called=True) as router:
        router.get(EROSITA_DR2_SCS_ENDPOINT).mock(
            return_value=httpx.Response(200, text="<VOTABLE><RESOURCE/></VOTABLE>")
        )
        router.get(SDSS5_VALIS_CONE_ENDPOINT).mock(
            return_value=httpx.Response(200, json={"results": []})
        )
        router.post(SIMBAD_TAP_ENDPOINT).mock(
            return_value=httpx.Response(
                200, json={"rows": [{"main_id": "HD 99999", "otype": "Star"}]}
            )
        )
        router.get(SKYBOT_CONE_ENDPOINT).mock(return_value=httpx.Response(200, json=[]))
        router.get(NASA_ADS_SEARCH_ENDPOINT).mock(
            return_value=httpx.Response(200, json={"response": {"docs": []}})
        )
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
                max_retries=0,
            )
            payload = await plugin.fetch(cand, client)

    assert payload.status == FetchStatus.OK
    sub = payload.records[0]["sub_statuses"]
    assert sub["5xmm_dr15"] == "NOT_RUN"
    assert sub["vsx"] == "NOT_RUN"
    assert not any("5xmm_dr15" in w or "vsx" in w for w in payload.warnings)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_truncation_abort_enforced_across_harvesters(tmp_path: Path) -> None:
    """Every TAP-backed harvester returns FetchStatus.TRUNCATED_ABORT when row_count >= maxrec."""

    class _TruncatingArchiveClient:
        async def query_tap(
            self,
            endpoint: str,
            adql: str,
            *,
            maxrec: int,
            timeout_s: float = 30.0,
        ) -> tuple[FetchStatus, list[dict[str, object]]]:
            return FetchStatus.OK, [{"id": i} for i in range(maxrec)]

        async def fetch_bytes(
            self,
            url: str,
            *,
            params: dict[str, object] | None = None,
            timeout_s: float = 30.0,
        ) -> tuple[FetchStatus, bytes]:
            return FetchStatus.EMPTY_VERIFIED, b""

    cand = CandidateRecord(candidate_id="TRUNC_STAR", ra_deg=150.0, dec_deg=25.0)
    client = SurveyClient(
        archive_client=_TruncatingArchiveClient(),
        cache_dir=tmp_path / "cache_trunc",
    )

    leg_payload = await LegacyDr10SurveyPlugin(
        moc_dir=tmp_path, maxrec=3, check_hst_jwst=True
    ).fetch(cand, client)
    rad_payload = await RadioCutoutSurveyPlugin(moc_dir=tmp_path, maxrec=3).fetch(cand, client)
    vet_payload = await VettingSurveyPlugin(moc_dir=tmp_path, env_path=None, maxrec=3).fetch(
        cand, client
    )

    assert leg_payload.status == FetchStatus.TRUNCATED_ABORT
    assert rad_payload.status == FetchStatus.TRUNCATED_ABORT
    assert vet_payload.status == FetchStatus.TRUNCATED_ABORT


@pytest.mark.unit
@pytest.mark.asyncio
async def test_legacy_rejects_all_nan_euclid_and_falls_back_to_optical(tmp_path: Path) -> None:
    """All-NaN Euclid DR1 cutout is rejected and Legacy DR10 sets deblending resolution."""
    ra, dec = 53.709826, -24.526501
    euclid_cone = MocSurveyRouter.cone_moc(ra, dec, 1.0, max_depth=8)
    euclid_cone.save(str(tmp_path / EUCLID_DR1_MOC_FILENAME), format="fits", overwrite=True)

    cand = CandidateRecord(candidate_id="CH24_44", ra_deg=ra, dec_deg=dec)
    plugin = LegacyDr10SurveyPlugin(moc_dir=tmp_path, check_hst_jwst=False, size_px=16)
    nan_fits = _make_simple_fits_bytes(fill_nan=True)
    nan_euclid = _make_wcs_fits_bytes(ra, dec, fill_nan=True, size=64, pixscale_arcsec=0.1)
    valid_fits = _make_simple_fits_bytes(fill_nan=False)
    mosaic_url = "https://irsacloud.ipac.caltech.edu/ibe/data/euclid/dr1/MER/102021943/VIS/EUC_MER_BGSUB-MOSAIC-VIS_NAN.fits"

    def _range_nan(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("Range", "")
        if rng.startswith("bytes="):
            start_s, end_s = rng.removeprefix("bytes=").split("-", 1)
            return httpx.Response(206, content=nan_euclid[int(start_s) : int(end_s) + 1])
        return httpx.Response(200, content=nan_euclid)

    with respx.mock(assert_all_called=True) as router:
        router.post(IRSA_TAP_ENDPOINT).mock(return_value=httpx.Response(200, json={"rows": []}))
        router.get(IRSA_SIA_ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                json={
                    "rows": [
                        {
                            "obs_id": "NAN_VIS",
                            "energy_bandpassname": "VIS",
                            "dataproduct_subtype": "science",
                            "access_url": mosaic_url,
                        }
                    ]
                },
            )
        )
        router.get(mosaic_url).mock(side_effect=_range_nan)
        router.get(CDS_HIPS2FITS_URL).mock(return_value=httpx.Response(200, content=nan_fits))
        router.get(LEGACY_CUTOUT_URL).mock(return_value=httpx.Response(200, content=valid_fits))
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache",
            )
            payload = await plugin.fetch(cand, client)

    assert payload.status == FetchStatus.OK
    rec = payload.records[0]
    assert "euclid_dr1" not in rec["tiers_succeeded"]
    assert "euclid_fits" not in payload.artifacts
    assert rec["tier_statuses"]["euclid_dr1"] == "EMPTY_VERIFIED"
    assert rec["best_tier"] == "legacy_dr10"
    assert rec["deblending_resolution_arcsec"] == pytest.approx(
        TIER_RESOLUTION_ARCSEC["legacy_dr10"]
    )
    assert any("euclid_dr1:zero_finite_pixels" in w for w in payload.warnings)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_radio_rejects_html_as_fits_and_fits_read_error_never_ok(tmp_path: Path) -> None:
    """LoTSS HTML pages and unreadable/all-NaN FITS cutouts are never saved or marked OK."""
    # Case 1: LoTSS returns generic HTML error page -> CLIENT_ERROR, no .bin cached, no OK.
    custom_router = MocSurveyRouter()
    custom_router.register_mask("vlass", lambda *_a: False)
    custom_router.register_mask("racs", lambda *_a: False)
    custom_router.register_mask("lotss", lambda *_a: True)

    cand = CandidateRecord(candidate_id="LOTSS_HTML", ra_deg=150.0, dec_deg=25.0)
    plugin = RadioCutoutSurveyPlugin(router=custom_router)
    cache_dir = tmp_path / "cache_html"

    with respx.mock(assert_all_called=True) as router:
        router.get(LOTSS_CUTOUT_ENDPOINT).mock(
            return_value=httpx.Response(200, text="<html><body>500 error page</body></html>")
        )
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=cache_dir,
            )
            p_html = await plugin.fetch(cand, client)

    assert p_html.status == FetchStatus.CLIENT_ERROR
    assert p_html.artifacts == {}
    assert p_html.records[0]["surveys_succeeded"] == []
    assert p_html.records[0]["per_survey"]["lotss"]["status"] == "CLIENT_ERROR"
    assert not list(cache_dir.rglob("*.bin"))

    # Case 2: LoTSS returns explicit out-of-footprint HTML -> EMPTY_VERIFIED, never saved.
    cand_oof = CandidateRecord(candidate_id="LOTSS_OOF", ra_deg=151.0, dec_deg=25.0)
    with respx.mock(assert_all_called=True) as router:
        router.get(LOTSS_CUTOUT_ENDPOINT).mock(
            return_value=httpx.Response(
                200, text="<html><body>Position is not covered by LoTSS DR2</body></html>"
            )
        )
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache_oof",
            )
            p_oof = await plugin.fetch(cand_oof, client)

    assert p_oof.status == FetchStatus.EMPTY_VERIFIED
    assert p_oof.artifacts == {}
    assert p_oof.records[0]["surveys_succeeded"] == []

    # Case 3: Truncated FITS header with SIMPLE  = magic but corrupt body -> fits_read_error, != OK.
    cand_bad = CandidateRecord(candidate_id="LOTSS_CORRUPT", ra_deg=152.0, dec_deg=25.0)
    corrupt_fits = b"SIMPLE  =                    T / truncated corrupt fits"
    with respx.mock(assert_all_called=True) as router:
        router.get(LOTSS_CUTOUT_ENDPOINT).mock(
            return_value=httpx.Response(200, content=corrupt_fits)
        )
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache_corrupt",
            )
            p_corrupt = await plugin.fetch(cand_bad, client)

    assert p_corrupt.status != FetchStatus.OK
    assert p_corrupt.artifacts == {}
    assert p_corrupt.records[0]["surveys_succeeded"] == []

    # Case 4: Valid FITS with all-NaN pixels -> EMPTY_VERIFIED, never OK.
    cand_nan = CandidateRecord(candidate_id="LOTSS_NAN", ra_deg=153.0, dec_deg=25.0)
    with respx.mock(assert_all_called=True) as router:
        router.get(LOTSS_CUTOUT_ENDPOINT).mock(
            return_value=httpx.Response(200, content=_make_simple_fits_bytes(fill_nan=True))
        )
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache_nan",
            )
            p_nan = await plugin.fetch(cand_nan, client)

    assert p_nan.status == FetchStatus.EMPTY_VERIFIED
    assert p_nan.artifacts == {}
    assert p_nan.records[0]["surveys_succeeded"] == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_legacy_euclid_mer_ignores_same_star_duplicate_and_detects_real_neighbor(
    tmp_path: Path,
) -> None:
    """Same-star NIR/VIS duplicate rows (< 0.25\") do not false-trigger neighbor; 0.85\" does."""
    ra, dec = 30.557836, -47.635984
    custom_router = MocSurveyRouter()
    custom_router.register_mask("euclid_dr1_foundation", lambda *_a: True)
    custom_router.register_mask("legacy_dr10", lambda *_a: False)
    custom_router.register_mask("decaps2", lambda *_a: False)
    custom_router.register_mask("panstarrs1", lambda *_a: False)
    custom_router.register_mask("vhs_ukidss", lambda *_a: False)

    plugin = LegacyDr10SurveyPlugin(router=custom_router, check_hst_jwst=False, size_px=16)
    mosaic_url = "https://irsacloud.ipac.caltech.edu/ibe/data/euclid/dr1/MER/dup/VIS/EUC_MER_BGSUB-MOSAIC-VIS_DUP.fits"
    mosaic_bytes = _make_wcs_fits_bytes(ra, dec, size=64, pixscale_arcsec=0.1)

    # Case A: NIR-only row at 0.04" (vis_det=0) + star's VIS row at 0.32" (vis_det=1, <= 0.5")
    # + same-star VIS duplicate at 0.40" (0.08" from primary, < 0.25") -> no false neighbor.
    cand_dup = CandidateRecord(candidate_id="CTRLX_DUP", ra_deg=ra, dec_deg=dec)
    mer_dup_rows = [
        {"object_id": "nir_dup", "ra": ra, "dec": dec + 0.04 / 3600.0, "vis_det": 0},
        {"object_id": "vis_pri", "ra": ra, "dec": dec + 0.32 / 3600.0, "vis_det": 1},
        {"object_id": "vis_dup", "ra": ra, "dec": dec + 0.40 / 3600.0, "vis_det": 1},
    ]
    with respx.mock(assert_all_called=True) as router:
        router.post(IRSA_TAP_ENDPOINT).mock(
            return_value=httpx.Response(200, json={"rows": mer_dup_rows})
        )
        router.get(IRSA_SIA_ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                json={
                    "rows": [
                        {
                            "obs_id": "DUP_VIS",
                            "energy_bandpassname": "VIS",
                            "dataproduct_subtype": "science",
                            "access_url": mosaic_url,
                        }
                    ]
                },
            )
        )
        router.get(mosaic_url).mock(return_value=httpx.Response(200, content=mosaic_bytes))
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache_dup",
            )
            p_dup = await plugin.fetch(cand_dup, client)

    rec_dup = p_dup.records[0]
    assert rec_dup["euclid_vis_det"] is True
    assert rec_dup["euclid_mer_neighbor_within_1p5arcsec"] is False

    # Case B: Primary VIS star at 0.04" + genuine VIS neighbor at 0.85".
    cand_nb = CandidateRecord(candidate_id="CTRLX_NB", ra_deg=ra + 0.01, dec_deg=dec)
    mer_nb_rows = [
        {
            "object_id": "pri",
            "ra": ra + 0.01,
            "dec": dec + 0.04 / 3600.0,
            "vis_det": 1,
            "spurious_flag": 0,
        },
        {
            "object_id": "nb",
            "ra": ra + 0.01,
            "dec": dec + 0.85 / 3600.0,
            "vis_det": 1,
            "spurious_flag": 0,
        },
    ]
    with respx.mock(assert_all_called=True) as router:
        router.post(IRSA_TAP_ENDPOINT).mock(
            return_value=httpx.Response(200, json={"rows": mer_nb_rows})
        )
        router.get(IRSA_SIA_ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                json={
                    "rows": [
                        {
                            "obs_id": "NB_VIS",
                            "energy_bandpassname": "VIS",
                            "dataproduct_subtype": "science",
                            "access_url": mosaic_url,
                        }
                    ]
                },
            )
        )
        router.get(mosaic_url).mock(return_value=httpx.Response(200, content=mosaic_bytes))
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache_nb",
            )
            p_nb = await plugin.fetch(cand_nb, client)

    rec_nb = p_nb.records[0]
    assert rec_nb["euclid_vis_det"] is True
    assert rec_nb["euclid_mer_neighbor_within_1p5arcsec"] is True

    # Case C: Server honors header Range (truncated < full file) but ignores pixel Range
    # and returns full HTTP 200 FITS bytes -> must slice [byte_start:byte_end+1], never headers.
    large_mosaic = _make_wcs_fits_bytes(ra, dec, size=128, pixscale_arcsec=0.1)
    call_idx = 0

    def _range_ignored_on_second_call(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return httpx.Response(206, content=large_mosaic[:28800])
        return httpx.Response(200, content=large_mosaic)

    cand_full = CandidateRecord(candidate_id="CTRLX_FULL200", ra_deg=ra, dec_deg=dec)
    full_url = "https://irsacloud.ipac.caltech.edu/ibe/data/euclid/dr1/MER/full200/VIS/EUC_MER_BGSUB-MOSAIC-VIS_FULL.fits"
    with respx.mock(assert_all_called=True) as router:
        router.post(IRSA_TAP_ENDPOINT).mock(return_value=httpx.Response(200, json={"rows": []}))
        router.get(IRSA_SIA_ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                json={
                    "rows": [
                        {
                            "obs_id": "FULL200_VIS",
                            "energy_bandpassname": "VIS",
                            "dataproduct_subtype": "science",
                            "access_url": full_url,
                        }
                    ]
                },
            )
        )
        router.get(full_url).mock(side_effect=_range_ignored_on_second_call)
        async with httpx.AsyncClient() as http:
            client = SurveyClient(
                archive_client=HttpxArchiveClient(http),
                cache_dir=tmp_path / "cache_full200",
            )
            p_full = await plugin.fetch(cand_full, client)

    assert p_full.status == FetchStatus.OK
    assert call_idx == 2
    with fits.open(p_full.artifacts["euclid_fits"], memmap=False) as hdul:
        stamp = np.asarray(hdul[0].data, dtype=np.float32)
    assert stamp.shape == (16, 16)
    assert np.allclose(stamp, 5.0)
