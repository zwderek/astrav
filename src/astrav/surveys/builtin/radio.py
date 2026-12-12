"""Built-in VLASS (CADC ObsCore/SODA), RACS (CASDA), and LoTSS radio cutout SurveyPlugin."""

from __future__ import annotations

import asyncio
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import CandidateRecord, FetchStatus, SurveyPayload
from astrav.surveys.client import SurveyClient
from astrav.surveys.moc_router import MocSurveyRouter

CADC_TAP_ENDPOINT = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync"
CADC_DATALINK_ENDPOINT = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/datalink"
CADC_SODA_ENDPOINT = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/sync"
CASDA_TAP_ENDPOINT = "https://casda.csiro.au/casda_vo_tools/tap/sync"
CASDA_SODA_ENDPOINT = "https://casda.csiro.au/casda_data_access/soda/sync"
LOTSS_CUTOUT_ENDPOINT = "https://lofar-surveys.org/dr2-cutout.fits"
DEFAULT_RADIO_APERTURE_ARCSEC = 12.0


def build_vlass_discovery_adql(
    ra_deg: float, dec_deg: float, *, radius_arcsec: float = 30.0
) -> str:
    """Build fast CADC ``ivoa.ObsCore`` TAP query to locate VLASS quick-look FITS publisherIDs."""
    _ = radius_arcsec
    return (
        "SELECT TOP 10 obs_publisher_did, obs_id, t_min "
        "FROM ivoa.ObsCore "
        "WHERE obs_collection = 'VLASS' "
        "AND dataproduct_type = 'image' "
        f"AND 1 = CONTAINS(POINT('ICRS', {ra_deg:.6f}, {dec_deg:.6f}), s_region) "
        "ORDER BY t_min DESC"
    )


def extract_cadc_soda_id(datalink_xml: str) -> str | None:
    """Extract the SODA sync cutout dataset ``ID`` from a CADC IVOA DataLink VOTable."""
    try:
        root = ET.fromstring(datalink_xml)
    except ET.ParseError:
        return None
    fallback_id: str | None = None
    for res in root.iter():
        if res.tag.split("}")[-1] != "RESOURCE":
            continue
        if res.attrib.get("utype") != "adhoc:service":
            continue
        is_sync = False
        dataset_id: str | None = None
        for elem in res.iter():
            if elem.tag.split("}")[-1] != "PARAM":
                continue
            name = elem.attrib.get("name", "")
            val = elem.attrib.get("value", "").strip()
            if name == "standardID" and "SODA#sync" in val:
                is_sync = True
            elif name == "ID" and val:
                dataset_id = val
        if dataset_id:
            if is_sync:
                return dataset_id
            fallback_id = fallback_id or dataset_id
    return fallback_id


def build_cadc_soda_url(
    publisher_id: str,
    *,
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 60.0,
) -> str:
    """Build CADC SODA cutout URL for a VLASS ``obs_publisher_did`` / ``publisherID``."""
    radius_deg = radius_arcsec / 3600.0
    encoded_id = quote(publisher_id, safe="")
    circle = quote(f"{ra_deg:.6f} {dec_deg:.6f} {radius_deg:.6f}", safe="")
    return f"{CADC_SODA_ENDPOINT}?ID={encoded_id}&CIRCLE={circle}"


def build_racs_discovery_adql(ra_deg: float, dec_deg: float, *, radius_arcsec: float = 30.0) -> str:
    """Build CASDA ObsCore TAP query to locate RACS continuum FITS images."""
    radius_deg = radius_arcsec / 3600.0
    return (
        "SELECT TOP 10 obs_publisher_did, obs_collection, access_url, t_min "
        "FROM ivoa.obscore "
        "WHERE obs_collection LIKE 'RACS%' "
        "AND dataproduct_type = 'image' "
        f"AND INTERSECTS(CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.6f}), "
        "s_region) = 1 "
        "ORDER BY t_min DESC"
    )


def build_casda_soda_url(
    obs_publisher_did: str,
    *,
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 60.0,
) -> str:
    """Build CASDA SODA cutout URL for a RACS ``obs_publisher_did``."""
    radius_deg = radius_arcsec / 3600.0
    encoded_id = quote(obs_publisher_did, safe="")
    circle = quote(f"{ra_deg:.6f} {dec_deg:.6f} {radius_deg:.6f}", safe="")
    return f"{CASDA_SODA_ENDPOINT}?ID={encoded_id}&CIRCLE={circle}"


def build_lotss_cutout_url(
    ra_deg: float,
    dec_deg: float,
    *,
    radius_arcsec: float = 60.0,
) -> str:
    """Build LOFAR LoTSS FITS cutout URL for northern sky targets (dec > 0)."""
    size_arcmin = (2.0 * radius_arcsec) / 60.0
    return f"{LOTSS_CUTOUT_ENDPOINT}?pos={ra_deg:.6f},{dec_deg:.6f}&size={size_arcmin:.4f}"


def _extract_2d_plane(data: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(data, dtype=np.float64)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return None
    return arr


def _pixel_scale_arcsec(header: fits.Header) -> float:
    for key in ("CDELT2", "CDELT1", "CD2_2", "CD1_1"):
        val = header.get(key)
        if isinstance(val, int | float) and math.isfinite(float(val)) and abs(float(val)) > 0.0:
            return abs(float(val)) * 3600.0
    return 1.0


def measure_radio_cutout_snr(
    fits_path: str | Path,
    *,
    ra_deg: float,
    dec_deg: float,
    aperture_radius_arcsec: float = DEFAULT_RADIO_APERTURE_ARCSEC,
) -> dict[str, Any]:
    """Measure peak flux, robust off-source MAD RMS, and SNR within a 12-arcsec aperture."""
    try:
        with fits.open(fits_path, memmap=True) as hdul:
            image: np.ndarray | None = None
            header: fits.Header | None = None
            for hdu in hdul:
                if hdu.data is not None:
                    plane = _extract_2d_plane(hdu.data)
                    if plane is not None:
                        image = plane
                        header = hdu.header
                        break
    except Exception as exc:
        return {
            "snr_computed": False,
            "aperture_radius_arcsec": aperture_radius_arcsec,
            "peak_flux_jy": None,
            "rms_jy": None,
            "peak_snr": None,
            "peak_offset_arcsec": None,
            "radio_detected_5sigma": False,
            "error": f"fits_read_error:{type(exc).__name__}",
        }

    if image is None or header is None:
        return {
            "snr_computed": False,
            "aperture_radius_arcsec": aperture_radius_arcsec,
            "peak_flux_jy": None,
            "rms_jy": None,
            "peak_snr": None,
            "peak_offset_arcsec": None,
            "radio_detected_5sigma": False,
            "error": "empty_fits_image",
        }

    ny, nx = image.shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    pixscale_arcsec = _pixel_scale_arcsec(header)

    try:
        cel_wcs = WCS(header).celestial
        if cel_wcs.has_celestial:
            px, py = cel_wcs.all_world2pix(ra_deg, dec_deg, 0)
            px_f, py_f = float(px), float(py)
            if 0.0 <= px_f < nx and 0.0 <= py_f < ny:
                cx, cy = px_f, py_f
    except Exception:
        pass

    yy, xx = np.indices((ny, nx), dtype=np.float64)
    dist_arcsec = np.hypot(xx - cx, yy - cy) * pixscale_arcsec
    finite_mask = np.isfinite(image)

    ap_mask = finite_mask & (dist_arcsec <= aperture_radius_arcsec)
    bg_mask = finite_mask & (dist_arcsec > aperture_radius_arcsec)

    if not np.any(ap_mask) or not np.any(bg_mask):
        return {
            "snr_computed": False,
            "aperture_radius_arcsec": aperture_radius_arcsec,
            "peak_flux_jy": None,
            "rms_jy": None,
            "peak_snr": None,
            "peak_offset_arcsec": None,
            "radio_detected_5sigma": False,
            "error": "insufficient_finite_pixels",
        }

    ap_indices = np.flatnonzero(ap_mask)
    ap_vals = image.ravel()[ap_indices]
    best_local = int(np.argmax(ap_vals))
    peak_idx = int(ap_indices[best_local])
    peak_flux = float(ap_vals[best_local])
    peak_offset = float(dist_arcsec.ravel()[peak_idx])

    bg_vals = image[bg_mask]
    bg_med = float(np.median(bg_vals))
    mad = float(np.median(np.abs(bg_vals - bg_med)))
    rms = 1.4826 * mad
    if rms <= 0.0:
        rms = float(np.std(bg_vals))

    peak_snr = (peak_flux - bg_med) / rms if rms > 0.0 else None
    return {
        "snr_computed": peak_snr is not None and math.isfinite(peak_snr),
        "aperture_radius_arcsec": aperture_radius_arcsec,
        "peak_flux_jy": round(peak_flux, 8),
        "background_median_jy": round(bg_med, 8),
        "rms_jy": round(rms, 8),
        "peak_snr": round(float(peak_snr), 4) if peak_snr is not None else None,
        "peak_offset_arcsec": round(peak_offset, 4),
        "radio_detected_5sigma": bool(peak_snr is not None and peak_snr >= 5.0),
    }


class RadioCutoutSurveyPlugin:
    """Radio cutout plugin routing VLASS (dec > -40), RACS (dec <= -40), and LoTSS (dec > 0)."""

    name: str = "radio_cutout"
    host: str = "ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca"

    def __init__(
        self,
        *,
        radius_arcsec: float = 60.0,
        aperture_radius_arcsec: float = DEFAULT_RADIO_APERTURE_ARCSEC,
        maxrec: int = 50,
        router: MocSurveyRouter | None = None,
        moc_dir: str | Path = "./data/mocs",
    ) -> None:
        self.radius_arcsec = radius_arcsec
        self.aperture_radius_arcsec = aperture_radius_arcsec
        self.maxrec = maxrec
        self.router = router or MocSurveyRouter.with_default_surveys(moc_dir=moc_dir)

    async def _query_tap_votable(
        self,
        client: SurveyClientProtocol,
        survey_name: str,
        host: str,
        endpoint: str,
        adql: str,
        *,
        candidate_id: str,
    ) -> SurveyPayload:
        if isinstance(client, SurveyClient):
            return await client.query_tap(
                survey_name,
                host,
                endpoint,
                adql,
                candidate_id=candidate_id,
                maxrec=self.maxrec,
                tap_format="votable",
            )
        return await client.query_tap(
            survey_name,
            host,
            endpoint,
            adql,
            candidate_id=candidate_id,
            maxrec=self.maxrec,
        )

    async def fetch(
        self,
        candidate: CandidateRecord,
        client: SurveyClientProtocol,
    ) -> SurveyPayload:
        """Fetch radio cutouts concurrently per sky footprint and compute 12-arcsec peak/RMS SNR."""
        ra = candidate.ra_deg
        dec = candidate.dec_deg
        cid = candidate.candidate_id

        async def _run_vlass() -> tuple[
            str, dict[str, Any], dict[str, str], list[str], bool, bool, bool, str
        ]:
            disc = await self._query_tap_votable(
                client,
                "vlass_cadc_sia",
                "ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca",
                CADC_TAP_ENDPOINT,
                build_vlass_discovery_adql(ra, dec, radius_arcsec=self.radius_arcsec),
                candidate_id=cid,
            )
            warns = list(disc.warnings)
            if disc.status == FetchStatus.TRUNCATED_ABORT:
                return (
                    "vlass",
                    {"status": str(disc.status)},
                    {},
                    warns,
                    True,
                    False,
                    False,
                    disc.query_sha256,
                )
            if disc.status == FetchStatus.TIMEOUT_UNVERIFIED:
                return (
                    "vlass",
                    {"status": str(disc.status)},
                    {},
                    warns,
                    False,
                    True,
                    False,
                    disc.query_sha256,
                )
            if disc.status == FetchStatus.OK and disc.records:
                rec0 = disc.records[0]
                pub_id = str(
                    rec0.get("obs_publisher_did")
                    or rec0.get("publisherID")
                    or rec0.get("publisherid")
                    or ""
                ).strip()
                if pub_id:
                    soda_id = pub_id
                    if pub_id.startswith("ivo://cadc"):
                        dl_url = f"{CADC_DATALINK_ENDPOINT}?ID={quote(pub_id, safe='')}"
                        dl_art = f"{cid}_vlass_datalink.xml"
                        dl_p = await client.fetch_cutout(
                            "vlass_cadc_datalink",
                            "ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca",
                            dl_url,
                            candidate_id=cid,
                            artifact_name=dl_art,
                        )
                        if dl_p.status == FetchStatus.OK and dl_art in dl_p.artifacts:
                            dl_text = Path(dl_p.artifacts[dl_art]).read_text(
                                encoding="utf-8", errors="replace"
                            )
                            resolved_id = extract_cadc_soda_id(dl_text)
                            if resolved_id:
                                soda_id = resolved_id
                    soda_url = build_cadc_soda_url(
                        soda_id, ra_deg=ra, dec_deg=dec, radius_arcsec=self.radius_arcsec
                    )
                    art_name = f"{cid}_vlass.fits"
                    cut = await client.fetch_cutout(
                        "vlass_cutout",
                        "ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca",
                        soda_url,
                        candidate_id=cid,
                        artifact_name=art_name,
                    )
                    warns.extend(cut.warnings)
                    if cut.status == FetchStatus.TIMEOUT_UNVERIFIED:
                        return (
                            "vlass",
                            {"status": str(cut.status), "publisher_id": pub_id},
                            {},
                            warns,
                            False,
                            True,
                            False,
                            disc.query_sha256,
                        )
                    if cut.status == FetchStatus.OK and art_name in cut.artifacts:
                        path = cut.artifacts[art_name]
                        metrics = measure_radio_cutout_snr(
                            path,
                            ra_deg=ra,
                            dec_deg=dec,
                            aperture_radius_arcsec=self.aperture_radius_arcsec,
                        )
                        metrics["status"] = str(FetchStatus.OK)
                        metrics["publisher_id"] = pub_id
                        return (
                            "vlass",
                            metrics,
                            {art_name: path},
                            warns,
                            False,
                            False,
                            True,
                            disc.query_sha256,
                        )
                    return (
                        "vlass",
                        {"status": str(cut.status), "publisher_id": pub_id},
                        {},
                        warns,
                        False,
                        False,
                        False,
                        disc.query_sha256,
                    )
                return (
                    "vlass",
                    {"status": str(FetchStatus.EMPTY_VERIFIED)},
                    {},
                    warns,
                    False,
                    False,
                    False,
                    disc.query_sha256,
                )
            return (
                "vlass",
                {"status": str(disc.status)},
                {},
                warns,
                False,
                False,
                False,
                disc.query_sha256,
            )

        async def _run_racs() -> tuple[
            str, dict[str, Any], dict[str, str], list[str], bool, bool, bool, str
        ]:
            disc = await self._query_tap_votable(
                client,
                "racs_casda_sia",
                "casda.csiro.au",
                CASDA_TAP_ENDPOINT,
                build_racs_discovery_adql(ra, dec, radius_arcsec=self.radius_arcsec),
                candidate_id=cid,
            )
            warns = list(disc.warnings)
            if disc.status == FetchStatus.TRUNCATED_ABORT:
                return (
                    "racs",
                    {"status": str(disc.status)},
                    {},
                    warns,
                    True,
                    False,
                    False,
                    disc.query_sha256,
                )
            if disc.status == FetchStatus.TIMEOUT_UNVERIFIED:
                return (
                    "racs",
                    {"status": str(disc.status)},
                    {},
                    warns,
                    False,
                    True,
                    False,
                    disc.query_sha256,
                )
            if disc.status == FetchStatus.OK and disc.records:
                pub_did = str(disc.records[0].get("obs_publisher_did") or "").strip()
                access_url = str(disc.records[0].get("access_url") or "").strip()
                cutout_url = (
                    build_casda_soda_url(
                        pub_did, ra_deg=ra, dec_deg=dec, radius_arcsec=self.radius_arcsec
                    )
                    if pub_did
                    else access_url
                )
                if cutout_url:
                    art_name = f"{cid}_racs.fits"
                    cut = await client.fetch_cutout(
                        "racs_cutout",
                        "casda.csiro.au",
                        cutout_url,
                        candidate_id=cid,
                        artifact_name=art_name,
                    )
                    warns.extend(cut.warnings)
                    if cut.status == FetchStatus.TIMEOUT_UNVERIFIED:
                        return (
                            "racs",
                            {"status": str(cut.status)},
                            {},
                            warns,
                            False,
                            True,
                            False,
                            disc.query_sha256,
                        )
                    if cut.status == FetchStatus.OK and art_name in cut.artifacts:
                        path = cut.artifacts[art_name]
                        metrics = measure_radio_cutout_snr(
                            path,
                            ra_deg=ra,
                            dec_deg=dec,
                            aperture_radius_arcsec=self.aperture_radius_arcsec,
                        )
                        metrics["status"] = str(FetchStatus.OK)
                        metrics["obs_publisher_did"] = pub_did
                        return (
                            "racs",
                            metrics,
                            {art_name: path},
                            warns,
                            False,
                            False,
                            True,
                            disc.query_sha256,
                        )
                    return (
                        "racs",
                        {"status": str(cut.status)},
                        {},
                        warns,
                        False,
                        False,
                        False,
                        disc.query_sha256,
                    )
                return (
                    "racs",
                    {"status": str(FetchStatus.EMPTY_VERIFIED)},
                    {},
                    warns,
                    False,
                    False,
                    False,
                    disc.query_sha256,
                )
            return (
                "racs",
                {"status": str(disc.status)},
                {},
                warns,
                False,
                False,
                False,
                disc.query_sha256,
            )

        async def _run_lotss() -> tuple[
            str, dict[str, Any], dict[str, str], list[str], bool, bool, bool, str
        ]:
            lotss_url = build_lotss_cutout_url(ra, dec, radius_arcsec=self.radius_arcsec)
            art_name = f"{cid}_lotss.fits"
            cut = await client.fetch_cutout(
                "lotss_cutout",
                "lofar-surveys.org",
                lotss_url,
                candidate_id=cid,
                artifact_name=art_name,
            )
            warns = list(cut.warnings)
            if cut.status == FetchStatus.TIMEOUT_UNVERIFIED:
                return (
                    "lotss",
                    {"status": str(cut.status)},
                    {},
                    warns,
                    False,
                    True,
                    False,
                    cut.query_sha256,
                )
            if cut.status == FetchStatus.OK and art_name in cut.artifacts:
                path = cut.artifacts[art_name]
                metrics = measure_radio_cutout_snr(
                    path,
                    ra_deg=ra,
                    dec_deg=dec,
                    aperture_radius_arcsec=self.aperture_radius_arcsec,
                )
                metrics["status"] = str(FetchStatus.OK)
                return (
                    "lotss",
                    metrics,
                    {art_name: path},
                    warns,
                    False,
                    False,
                    True,
                    cut.query_sha256,
                )
            return (
                "lotss",
                {"status": str(cut.status)},
                {},
                warns,
                False,
                False,
                False,
                cut.query_sha256,
            )

        tasks: list[Any] = []
        surveys_attempted: list[str] = []
        if self.router.covers("vlass", ra, dec):
            surveys_attempted.append("vlass")
            tasks.append(_run_vlass())
        if self.router.covers("racs", ra, dec):
            surveys_attempted.append("racs")
            tasks.append(_run_racs())
        if self.router.covers("lotss", ra, dec):
            surveys_attempted.append("lotss")
            tasks.append(_run_lotss())

        artifacts: dict[str, str] = {}
        warnings: list[str] = []
        surveys_succeeded: list[str] = []
        per_survey: dict[str, dict[str, Any]] = {}
        query_sha = ""
        saw_truncated = False
        saw_timeout = False

        if tasks:
            sub_results = await asyncio.gather(*tasks)
            for name, info, arts, warns, trunc, to, ok, sha in sub_results:
                per_survey[name] = info
                warnings.extend(warns)
                query_sha = query_sha or sha
                if trunc:
                    saw_truncated = True
                if to:
                    saw_timeout = True
                if ok:
                    surveys_succeeded.append(name)
                    for art_k, art_v in arts.items():
                        artifacts[art_k] = art_v
                        artifacts.setdefault("radio_fits", art_v)

        primary_survey: str | None = None
        best_snr: float | None = None
        best_peak_jy: float | None = None
        best_rms_jy: float | None = None
        any_5sigma = False
        for name in surveys_succeeded:
            info = per_survey[name]
            snr_val = info.get("peak_snr")
            if info.get("radio_detected_5sigma"):
                any_5sigma = True
            if primary_survey is None or (
                isinstance(snr_val, int | float) and (best_snr is None or float(snr_val) > best_snr)
            ):
                primary_survey = name
                best_snr = float(snr_val) if isinstance(snr_val, int | float) else best_snr
                pk = info.get("peak_flux_jy")
                rm = info.get("rms_jy")
                best_peak_jy = float(pk) if isinstance(pk, int | float) else None
                best_rms_jy = float(rm) if isinstance(rm, int | float) else None

        if saw_truncated:
            status = FetchStatus.TRUNCATED_ABORT
        elif surveys_succeeded:
            status = FetchStatus.OK
        elif saw_timeout:
            status = FetchStatus.TIMEOUT_UNVERIFIED
        else:
            status = FetchStatus.EMPTY_VERIFIED

        summary_record: dict[str, Any] = {
            "primary_survey": primary_survey,
            "surveys_attempted": surveys_attempted,
            "surveys_succeeded": surveys_succeeded,
            "aperture_radius_arcsec": self.aperture_radius_arcsec,
            "peak_flux_jy": best_peak_jy,
            "rms_jy": best_rms_jy,
            "peak_snr": best_snr,
            "radio_detected_5sigma": any_5sigma,
            "per_survey": per_survey,
        }
        return SurveyPayload(
            survey_name=self.name,
            candidate_id=cid,
            status=status,
            row_count=len(surveys_succeeded),
            maxrec=self.maxrec,
            query_sha256=query_sha,
            records=[summary_record],
            artifacts=artifacts,
            warnings=warnings,
        )
