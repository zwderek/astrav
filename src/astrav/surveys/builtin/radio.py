"""Built-in VLASS (CADC ObsCore/SODA), RACS (CASDA), and LoTSS radio cutout SurveyPlugin."""

from __future__ import annotations

import asyncio
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import CandidateRecord, FetchStatus, SurveyPayload
from astrav.surveys.client import SurveyClient
from astrav.surveys.http_archive import fits_has_finite_pixels, has_fits_magic
from astrav.surveys.moc_router import MocSurveyRouter

CADC_TAP_ENDPOINT = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync"
CADC_DATALINK_ENDPOINT = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/datalink"
CADC_SODA_ENDPOINT = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/sync"
CASDA_TAP_ENDPOINT = "https://casda.csiro.au/casda_vo_tools/tap/sync"
CASDA_SODA_ENDPOINT = "https://casda.csiro.au/casda_data_access/soda/sync"
LOTSS_CUTOUT_ENDPOINT = "https://lofar-surveys.org/dr2-cutout.fits"
DEFAULT_RADIO_APERTURE_ARCSEC = 12.0


@dataclass(frozen=True, slots=True)
class _RadioSurveyOutcome:
    name: str
    info: dict[str, Any]
    artifacts: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    truncated: bool = False
    timed_out: bool = False
    client_error: bool = False
    succeeded: bool = False
    query_sha256: str = ""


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

    async def _fetch_and_measure_cutout(
        self,
        client: SurveyClientProtocol,
        *,
        survey_name: str,
        host: str,
        url: str,
        cid: str,
        ra: float,
        dec: float,
        extra_meta: dict[str, Any] | None = None,
        base_warnings: list[str] | None = None,
        query_sha: str = "",
    ) -> _RadioSurveyOutcome:
        art_name = f"{cid}_{survey_name}.fits"
        if isinstance(client, SurveyClient):
            cut = await client.fetch_cutout(
                f"{survey_name}_cutout",
                host,
                url,
                candidate_id=cid,
                artifact_name=art_name,
                require_fits=True,
            )
        else:
            cut = await client.fetch_cutout(
                f"{survey_name}_cutout",
                host,
                url,
                candidate_id=cid,
                artifact_name=art_name,
            )
        warns = [*(base_warnings or []), *cut.warnings]
        sha = query_sha or cut.query_sha256
        meta = dict(extra_meta or {})
        if cut.status == FetchStatus.TIMEOUT_UNVERIFIED:
            return _RadioSurveyOutcome(
                name=survey_name,
                info={"status": str(cut.status), **meta},
                warnings=warns,
                timed_out=True,
                query_sha256=sha,
            )
        if cut.status == FetchStatus.CLIENT_ERROR:
            return _RadioSurveyOutcome(
                name=survey_name,
                info={"status": str(cut.status), **meta},
                warnings=warns,
                client_error=True,
                query_sha256=sha,
            )
        if cut.status == FetchStatus.OK and art_name in cut.artifacts:
            path = cut.artifacts[art_name]
            raw_head = b""
            try:
                with Path(path).open("rb") as handle:
                    raw_head = handle.read(64)
            except OSError:
                raw_head = b""
            if not has_fits_magic(raw_head):
                Path(path).unlink(missing_ok=True)
                warns.append(f"{survey_name}:invalid_fits_magic")
                return _RadioSurveyOutcome(
                    name=survey_name,
                    info={
                        "status": str(FetchStatus.CLIENT_ERROR),
                        "snr_computed": False,
                        "error": "invalid_fits_magic",
                        **meta,
                    },
                    warnings=warns,
                    client_error=True,
                    query_sha256=sha,
                )
            if not fits_has_finite_pixels(path):
                warns.append(f"{survey_name}:zero_finite_pixels")
                return _RadioSurveyOutcome(
                    name=survey_name,
                    info={
                        "status": str(FetchStatus.EMPTY_VERIFIED),
                        "snr_computed": False,
                        "error": "zero_finite_pixels",
                        **meta,
                    },
                    warnings=warns,
                    query_sha256=sha,
                )
            metrics = measure_radio_cutout_snr(
                path,
                ra_deg=ra,
                dec_deg=dec,
                aperture_radius_arcsec=self.aperture_radius_arcsec,
            )
            if not metrics.get("snr_computed") or metrics.get("error"):
                err_code = str(metrics.get("error") or "snr_not_computed")
                warns.append(f"{survey_name}:{err_code}")
                metrics["status"] = str(FetchStatus.CLIENT_ERROR)
                metrics.update(meta)
                return _RadioSurveyOutcome(
                    name=survey_name,
                    info=metrics,
                    warnings=warns,
                    client_error=True,
                    query_sha256=sha,
                )
            metrics["status"] = str(FetchStatus.OK)
            metrics.update(meta)
            return _RadioSurveyOutcome(
                name=survey_name,
                info=metrics,
                artifacts={art_name: path},
                warnings=warns,
                succeeded=True,
                query_sha256=sha,
            )
        return _RadioSurveyOutcome(
            name=survey_name,
            info={"status": str(cut.status), **meta},
            warnings=warns,
            query_sha256=sha,
        )

    async def _run_vlass(
        self,
        client: SurveyClientProtocol,
        *,
        cid: str,
        ra: float,
        dec: float,
    ) -> _RadioSurveyOutcome:
        host = "ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca"
        disc = await self._query_tap_votable(
            client,
            "vlass_cadc_sia",
            host,
            CADC_TAP_ENDPOINT,
            build_vlass_discovery_adql(ra, dec, radius_arcsec=self.radius_arcsec),
            candidate_id=cid,
        )
        warns = list(disc.warnings)
        if disc.status == FetchStatus.TRUNCATED_ABORT:
            return _RadioSurveyOutcome(
                name="vlass",
                info={"status": str(disc.status)},
                warnings=warns,
                truncated=True,
                query_sha256=disc.query_sha256,
            )
        if disc.status == FetchStatus.TIMEOUT_UNVERIFIED:
            return _RadioSurveyOutcome(
                name="vlass",
                info={"status": str(disc.status)},
                warnings=warns,
                timed_out=True,
                query_sha256=disc.query_sha256,
            )
        if disc.status == FetchStatus.CLIENT_ERROR:
            return _RadioSurveyOutcome(
                name="vlass",
                info={"status": str(disc.status)},
                warnings=warns,
                client_error=True,
                query_sha256=disc.query_sha256,
            )
        if disc.status != FetchStatus.OK or not disc.records:
            return _RadioSurveyOutcome(
                name="vlass",
                info={"status": str(disc.status)},
                warnings=warns,
                query_sha256=disc.query_sha256,
            )

        rec0 = disc.records[0]
        pub_id = str(
            rec0.get("obs_publisher_did")
            or rec0.get("publisherID")
            or rec0.get("publisherid")
            or ""
        ).strip()
        if not pub_id:
            return _RadioSurveyOutcome(
                name="vlass",
                info={"status": str(FetchStatus.EMPTY_VERIFIED)},
                warnings=warns,
                query_sha256=disc.query_sha256,
            )

        soda_id = pub_id
        if pub_id.startswith("ivo://cadc"):
            dl_url = f"{CADC_DATALINK_ENDPOINT}?ID={quote(pub_id, safe='')}"
            dl_art = f"{cid}_vlass_datalink.xml"
            dl_p = await client.fetch_cutout(
                "vlass_cadc_datalink",
                host,
                dl_url,
                candidate_id=cid,
                artifact_name=dl_art,
            )
            if dl_p.status == FetchStatus.OK and dl_art in dl_p.artifacts:
                dl_text = Path(dl_p.artifacts[dl_art]).read_text(encoding="utf-8", errors="replace")
                resolved_id = extract_cadc_soda_id(dl_text)
                if resolved_id:
                    soda_id = resolved_id

        soda_url = build_cadc_soda_url(
            soda_id, ra_deg=ra, dec_deg=dec, radius_arcsec=self.radius_arcsec
        )
        return await self._fetch_and_measure_cutout(
            client,
            survey_name="vlass",
            host=host,
            url=soda_url,
            cid=cid,
            ra=ra,
            dec=dec,
            extra_meta={"publisher_id": pub_id},
            base_warnings=warns,
            query_sha=disc.query_sha256,
        )

    async def _run_racs(
        self,
        client: SurveyClientProtocol,
        *,
        cid: str,
        ra: float,
        dec: float,
    ) -> _RadioSurveyOutcome:
        host = "casda.csiro.au"
        disc = await self._query_tap_votable(
            client,
            "racs_casda_sia",
            host,
            CASDA_TAP_ENDPOINT,
            build_racs_discovery_adql(ra, dec, radius_arcsec=self.radius_arcsec),
            candidate_id=cid,
        )
        warns = list(disc.warnings)
        if disc.status == FetchStatus.TRUNCATED_ABORT:
            return _RadioSurveyOutcome(
                name="racs",
                info={"status": str(disc.status)},
                warnings=warns,
                truncated=True,
                query_sha256=disc.query_sha256,
            )
        if disc.status == FetchStatus.TIMEOUT_UNVERIFIED:
            return _RadioSurveyOutcome(
                name="racs",
                info={"status": str(disc.status)},
                warnings=warns,
                timed_out=True,
                query_sha256=disc.query_sha256,
            )
        if disc.status == FetchStatus.CLIENT_ERROR:
            return _RadioSurveyOutcome(
                name="racs",
                info={"status": str(disc.status)},
                warnings=warns,
                client_error=True,
                query_sha256=disc.query_sha256,
            )
        if disc.status != FetchStatus.OK or not disc.records:
            return _RadioSurveyOutcome(
                name="racs",
                info={"status": str(disc.status)},
                warnings=warns,
                query_sha256=disc.query_sha256,
            )

        pub_did = str(disc.records[0].get("obs_publisher_did") or "").strip()
        access_url = str(disc.records[0].get("access_url") or "").strip()
        cutout_url = (
            build_casda_soda_url(pub_did, ra_deg=ra, dec_deg=dec, radius_arcsec=self.radius_arcsec)
            if pub_did
            else access_url
        )
        if not cutout_url:
            return _RadioSurveyOutcome(
                name="racs",
                info={"status": str(FetchStatus.EMPTY_VERIFIED)},
                warnings=warns,
                query_sha256=disc.query_sha256,
            )

        return await self._fetch_and_measure_cutout(
            client,
            survey_name="racs",
            host=host,
            url=cutout_url,
            cid=cid,
            ra=ra,
            dec=dec,
            extra_meta={"obs_publisher_did": pub_did},
            base_warnings=warns,
            query_sha=disc.query_sha256,
        )

    async def _run_lotss(
        self,
        client: SurveyClientProtocol,
        *,
        cid: str,
        ra: float,
        dec: float,
    ) -> _RadioSurveyOutcome:
        return await self._fetch_and_measure_cutout(
            client,
            survey_name="lotss",
            host="lofar-surveys.org",
            url=build_lotss_cutout_url(ra, dec, radius_arcsec=self.radius_arcsec),
            cid=cid,
            ra=ra,
            dec=dec,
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

        tasks: list[Any] = []
        surveys_attempted: list[str] = []
        if self.router.covers("vlass", ra, dec):
            surveys_attempted.append("vlass")
            tasks.append(self._run_vlass(client, cid=cid, ra=ra, dec=dec))
        if self.router.covers("racs", ra, dec):
            surveys_attempted.append("racs")
            tasks.append(self._run_racs(client, cid=cid, ra=ra, dec=dec))
        if self.router.covers("lotss", ra, dec):
            surveys_attempted.append("lotss")
            tasks.append(self._run_lotss(client, cid=cid, ra=ra, dec=dec))

        artifacts: dict[str, str] = {}
        warnings: list[str] = []
        surveys_succeeded: list[str] = []
        per_survey: dict[str, dict[str, Any]] = {}
        query_sha = ""
        saw_truncated = False
        saw_timeout = False
        saw_client_error = False

        if tasks:
            outcomes: list[_RadioSurveyOutcome] = await asyncio.gather(*tasks)
            for out in outcomes:
                per_survey[out.name] = out.info
                warnings.extend(out.warnings)
                query_sha = query_sha or out.query_sha256
                if out.truncated:
                    saw_truncated = True
                if out.timed_out:
                    saw_timeout = True
                if out.client_error:
                    saw_client_error = True
                if out.succeeded:
                    surveys_succeeded.append(out.name)
                    for art_k, art_v in out.artifacts.items():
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
        elif saw_client_error:
            status = FetchStatus.CLIENT_ERROR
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
