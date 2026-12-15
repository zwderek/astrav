"""Full-sky optical/NIR imaging waterfall SurveyPlugin with exact deblending resolution."""

from __future__ import annotations

import asyncio
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

import numpy as np
from astropy.io import fits
from astropy.io.fits.verify import VerifyWarning
from astropy.wcs import WCS

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import CandidateRecord, FetchStatus, SurveyPayload
from astrav.surveys.client import SurveyClient
from astrav.surveys.http_archive import (
    fits_has_finite_pixels,
    fits_has_zero_masked_core,
    has_fits_magic,
)
from astrav.surveys.moc_router import MocSurveyRouter

LEGACY_CUTOUT_URL = "https://www.legacysurvey.org/viewer/fits-cutout"
CDS_HIPS2FITS_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
MAST_CAOM_TAP_URL = "https://mast.stsci.edu/vo-tap/api/v0.1/caom/sync"
IRSA_TAP_ENDPOINT = "https://irsa.ipac.caltech.edu/TAP/sync"
IRSA_SIA_ENDPOINT = "https://irsa.ipac.caltech.edu/SIA"
EUCLID_DR1_MER_WIDE_TABLE = "euclid_dr1_mer_catalogue_wide_survey"
EUCLID_DR1_VIS_MOSAIC_COLLECTION = "euclid_dr1_wide_DpdMerBksMosaic"
EUCLID_DR1_DEEP_MOSAIC_COLLECTION = "euclid_dr1_deep_DpdMerBksMosaic"
EUCLID_MER_PRIMARY_MAX_SEP_ARCSEC = 0.50
EUCLID_MER_SAME_STAR_MIN_SEP_ARCSEC = 0.25
EUCLID_MER_NEIGHBOR_MAX_SEP_ARCSEC = 1.5
PANSTARRS1_I_HIPS = "CDS/P/PanSTARRS/DR1/i"
VHS_KS_HIPS = "wfau.roe.ac.uk/P/VISTA/VHS/K"
UKIDSS_K_HIPS = "wfau.roe.ac.uk/P/UKIDSS/LAS/K"
TWOMASS_K_HIPS = "CDS/P/2MASS/K"
_FITS_BLOCK_BYTES = 2880
_HEADER_PREFETCH_BYTES = 28800
_FITS_DTYPE_BY_BITPIX: dict[int, str] = {
    -32: ">f4",
    -64: ">f8",
    16: ">i2",
    32: ">i4",
    8: "u1",
}

# Typical PSF FWHM deblending resolution (arcsec) per optical/NIR imaging tier.
TIER_RESOLUTION_ARCSEC: dict[str, float] = {
    "jwst": 0.07,
    "hst": 0.10,
    "euclid_dr1": 0.16,
    "vhs_ukidss": 0.90,
    "legacy_dr10": 1.10,
    "decaps2": 1.20,
    "panstarrs1": 1.25,
    "2mass": 2.50,
}


@dataclass(frozen=True, slots=True)
class _OpticalTierOutcome:
    attempted: list[str] = field(default_factory=list)
    statuses: dict[str, str] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    optical_tier: str | None = None
    has_residual: bool = False
    timed_out: bool = False
    client_error: bool = False
    query_sha256: str = ""


@dataclass(frozen=True, slots=True)
class _NirTierOutcome:
    attempted: bool = False
    nir_tier: str | None = None
    resolution_key: str | None = None
    statuses: dict[str, str] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    timed_out: bool = False
    client_error: bool = False
    query_sha256: str = ""


@dataclass(frozen=True, slots=True)
class _EuclidTierOutcome:
    attempted: bool = False
    status: FetchStatus | None = None
    mer_status: str = "NOT_RUN"
    artifacts: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    query_sha256: str = ""
    vis_det: bool | None = None
    mer_count: int = 0
    mer_nearest_arcsec: float | None = None
    mer_neighbor_within_1p5arcsec: bool = False
    mosaic_obs_id: str | None = None
    truncated: bool = False
    timed_out: bool = False
    client_error: bool = False


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _angular_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1 = math.radians(ra1), math.radians(dec1)
    r2, d2 = math.radians(ra2), math.radians(dec2)
    sin_d = math.sin((d2 - d1) / 2.0)
    sin_r = math.sin((r2 - r1) / 2.0)
    a = sin_d * sin_d + math.cos(d1) * math.cos(d2) * sin_r * sin_r
    c = 2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))
    return math.degrees(c) * 3600.0


def build_euclid_dr1_mer_adql(
    ra_deg: float,
    dec_deg: float,
    *,
    radius_arcsec: float = 5.0,
) -> str:
    """Build fast indexed IRSA Euclid DR1 Wide MER box query around ``(ra_deg, dec_deg)``."""
    d_dec = radius_arcsec / 3600.0
    cos_dec = max(0.05, math.cos(math.radians(dec_deg)))
    d_ra = min(1.0, d_dec / cos_dec)
    return (
        "SELECT TOP 20 object_id, ra, dec, vis_det, flux_vis_2fwhm_aper, "
        "flux_vis_psf, point_like_prob, extended_prob, spurious_flag "
        f"FROM {EUCLID_DR1_MER_WIDE_TABLE} "
        f"WHERE ra BETWEEN {ra_deg - d_ra:.6f} AND {ra_deg + d_ra:.6f} "
        f"AND dec BETWEEN {dec_deg - d_dec:.6f} AND {dec_deg + d_dec:.6f}"
    )


def build_euclid_dr1_sia_params(
    ra_deg: float,
    dec_deg: float,
    *,
    collection: str = EUCLID_DR1_VIS_MOSAIC_COLLECTION,
    radius_deg: float = 0.005,
) -> dict[str, str]:
    """Build IRSA SIAv2 query parameters for Euclid DR1 VIS background-subtracted mosaics."""
    return {
        "COLLECTION": collection,
        "POS": f"CIRCLE {ra_deg:.6f} {dec_deg:.6f} {radius_deg:.6f}",
        "RESPONSEFORMAT": "json",
    }


def select_euclid_vis_science_row(
    rows: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    """Select the primary Euclid DR1 VIS science mosaic FITS row from SIAv2 records."""
    fallback: Mapping[str, Any] | None = None
    for row in rows:
        band = str(row.get("energy_bandpassname") or "").upper()
        url = str(row.get("access_url") or "").strip()
        if not url.lower().endswith(".fits"):
            continue
        if band and band != "VIS":
            continue
        if not band and "VIS" not in url.upper():
            continue
        subtype = str(row.get("dataproduct_subtype") or "").lower()
        upper_url = url.upper()
        if subtype == "science":
            return row
        if (
            "BGSUB-MOSAIC-VIS" in upper_url
            and "RMS" not in upper_url
            and "FLAG" not in upper_url
            and "PSF" not in upper_url
            and "BGMOD" not in upper_url
        ):
            fallback = fallback or row
    return fallback


def _parse_fits_header_block(raw: bytes) -> tuple[fits.Header, int] | None:
    """Parse a 2880-byte-aligned FITS header block and return ``(header, byte_length)``."""
    hdr_bytes = bytearray()
    found_end = False
    for block_start in range(0, len(raw), _FITS_BLOCK_BYTES):
        block = raw[block_start : block_start + _FITS_BLOCK_BYTES]
        if len(block) < _FITS_BLOCK_BYTES:
            break
        hdr_bytes.extend(block)
        for card_start in range(0, _FITS_BLOCK_BYTES, 80):
            if block[card_start : card_start + 80].startswith(b"END     "):
                found_end = True
                break
        if found_end:
            break
    if not found_end:
        return None
    try:
        hdr = fits.Header.fromstring(hdr_bytes.decode("ascii"))
    except Exception:
        return None
    return hdr, len(hdr_bytes)


def _infer_wcs_pixscale_arcsec(wcs_slice: WCS | None, *, default_arcsec: float = 0.1) -> float:
    if wcs_slice is None:
        return default_arcsec
    try:
        from astropy.wcs.utils import proj_plane_pixel_scales

        scales = proj_plane_pixel_scales(wcs_slice.celestial)
        if len(scales) >= 2:
            mean_deg = float(np.mean(np.abs(scales[:2])))
            if math.isfinite(mean_deg) and mean_deg > 0.0:
                return mean_deg * 3600.0
    except Exception:
        pass
    return default_arcsec


def _build_cutout_fits_bytes(
    stamp: np.ndarray,
    *,
    wcs_slice: WCS | None,
) -> bytes:
    cut_hdr = wcs_slice.to_header() if wcs_slice is not None else fits.Header()
    cut_hdr["TELESCOP"] = "Euclid"
    cut_hdr["INSTRUME"] = "VIS"
    cut_hdr["PIXSCALE"] = round(_infer_wcs_pixscale_arcsec(wcs_slice, default_arcsec=0.1), 6)
    buf = BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VerifyWarning)
        fits.PrimaryHDU(data=np.asarray(stamp, dtype=np.float32), header=cut_hdr).writeto(buf)
    return buf.getvalue()


def build_hips2fits_url(
    hips_id: str,
    *,
    ra_deg: float,
    dec_deg: float,
    fov_deg: float,
    width_px: int = 128,
    height_px: int = 128,
    fmt: str = "fits",
) -> str:
    """Build a CDS ``hips2fits`` cutout URL for Pan-STARRS1, VHS/UKIDSS, or 2MASS HiPS."""
    encoded_hips = quote(hips_id, safe="")
    return (
        f"{CDS_HIPS2FITS_URL}?hips={encoded_hips}"
        f"&ra={ra_deg:.6f}&dec={dec_deg:.6f}"
        f"&fov={fov_deg:.6f}&width={width_px}&height={height_px}&format={fmt}"
    )


def build_legacy_cutout_url(
    *,
    ra_deg: float,
    dec_deg: float,
    size_px: int,
    layer: str,
    pixscale: float = 0.262,
) -> str:
    """Build a Legacy Survey / DECaPS2 FITS cutout URL."""
    return (
        f"{LEGACY_CUTOUT_URL}?ra={ra_deg:.6f}&dec={dec_deg:.6f}"
        f"&size={size_px}&layer={layer}&pixscale={pixscale:.3f}"
    )


def build_mast_hst_jwst_adql(
    ra_deg: float,
    dec_deg: float,
    *,
    radius_arcsec: float = 15.0,
) -> str:
    """Build MAST CAOM ObsCore TAP query for opportunistic HST and JWST imaging coverage."""
    radius_deg = radius_arcsec / 3600.0
    return (
        "SELECT TOP 50 obs_collection, instrument_name, filters, obs_id, "
        "s_ra, s_dec, dataproduct_type "
        "FROM ivoa.obscore "
        "WHERE dataproduct_type = 'image' "
        f"AND 1 = CONTAINS(POINT('ICRS', s_ra, s_dec), "
        f"CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.6f}))"
    )


class LegacyDr10SurveyPlugin:
    """Full-sky optical/NIR waterfall: HST/JWST + Euclid DR1 -> Legacy DR10 -> DECaPS2 -> HiPS."""

    name: str = "legacy_dr10"
    host: str = "www.legacysurvey.org"

    def __init__(
        self,
        *,
        size_px: int = 128,
        fov_arcsec: float = 33.5,
        layer: str = "ls-dr10",
        residual_layer: str = "ls-dr10-resid",
        router: MocSurveyRouter | None = None,
        moc_dir: str | Path = "./data/mocs",
        check_hst_jwst: bool = False,
        mast_timeout_s: float = 12.0,
        euclid_mer_radius_arcsec: float = 5.0,
        maxrec: int = 200,
        euclid_sia_maxrec: int = 5000,
    ) -> None:
        self.size_px = size_px
        self.fov_arcsec = fov_arcsec
        self.layer = layer
        self.residual_layer = residual_layer
        self.router = router or MocSurveyRouter.with_default_surveys(moc_dir=moc_dir)
        self.check_hst_jwst = check_hst_jwst
        self.mast_timeout_s = mast_timeout_s
        self.euclid_mer_radius_arcsec = euclid_mer_radius_arcsec
        self.maxrec = maxrec
        self.euclid_sia_maxrec = max(maxrec, euclid_sia_maxrec)

    async def _fetch_validated_fits_cutout(
        self,
        client: SurveyClientProtocol,
        *,
        survey_name: str,
        host: str,
        url: str,
        candidate_id: str,
        artifact_name: str,
    ) -> SurveyPayload:
        """Fetch a FITS cutout and require valid FITS magic and at least one finite pixel."""
        if isinstance(client, SurveyClient):
            payload = await client.fetch_cutout(
                survey_name,
                host,
                url,
                candidate_id=candidate_id,
                artifact_name=artifact_name,
                require_fits=True,
            )
        else:
            payload = await client.fetch_cutout(
                survey_name,
                host,
                url,
                candidate_id=candidate_id,
                artifact_name=artifact_name,
            )
        if payload.status != FetchStatus.OK or artifact_name not in payload.artifacts:
            return payload

        path = Path(payload.artifacts[artifact_name])
        if not has_fits_magic(path):
            path.unlink(missing_ok=True)
            return payload.model_copy(
                update={
                    "status": FetchStatus.CLIENT_ERROR,
                    "row_count": 0,
                    "artifacts": {},
                    "warnings": [*payload.warnings, f"{survey_name}:invalid_fits_magic"],
                }
            )
        if not fits_has_finite_pixels(path):
            reason = "zero_masked_core" if fits_has_zero_masked_core(path) else "zero_finite_pixels"
            return payload.model_copy(
                update={
                    "status": FetchStatus.EMPTY_VERIFIED,
                    "row_count": 0,
                    "artifacts": {},
                    "warnings": [*payload.warnings, f"{survey_name}:{reason}"],
                }
            )
        return payload

    async def _run_optical(
        self,
        client: SurveyClientProtocol,
        *,
        cid: str,
        ra: float,
        dec: float,
        fov_deg: float,
    ) -> _OpticalTierOutcome:
        attempted: list[str] = []
        statuses: dict[str, str] = {}
        arts: dict[str, str] = {}
        warns: list[str] = []
        optical_tier: str | None = None
        has_resid = False
        timed_out = False
        client_error = False
        query_sha = ""

        if self.router.covers("legacy_dr10", ra, dec):
            attempted.append("legacy_dr10")
            leg_art = f"{cid}_legacy_dr10.fits"
            resid_art = f"{cid}_legacy_dr10_resid.fits"
            leg_p, resid_p = await asyncio.gather(
                self._fetch_validated_fits_cutout(
                    client,
                    survey_name=self.name,
                    host=self.host,
                    url=build_legacy_cutout_url(
                        ra_deg=ra, dec_deg=dec, size_px=self.size_px, layer=self.layer
                    ),
                    candidate_id=cid,
                    artifact_name=leg_art,
                ),
                self._fetch_validated_fits_cutout(
                    client,
                    survey_name=f"{self.name}_resid",
                    host=self.host,
                    url=build_legacy_cutout_url(
                        ra_deg=ra, dec_deg=dec, size_px=self.size_px, layer=self.residual_layer
                    ),
                    candidate_id=cid,
                    artifact_name=resid_art,
                ),
            )
            query_sha = leg_p.query_sha256
            statuses["legacy_dr10"] = str(leg_p.status)
            statuses["legacy_dr10_resid"] = str(resid_p.status)
            warns.extend(leg_p.warnings)
            warns.extend(resid_p.warnings)
            if leg_p.status == FetchStatus.TIMEOUT_UNVERIFIED:
                timed_out = True
            elif leg_p.status == FetchStatus.CLIENT_ERROR:
                client_error = True
            elif leg_p.status == FetchStatus.OK and leg_art in leg_p.artifacts:
                arts[leg_art] = leg_p.artifacts[leg_art]
                arts["optical_fits"] = leg_p.artifacts[leg_art]
                optical_tier = "legacy_dr10"
                if resid_p.status == FetchStatus.OK and resid_art in resid_p.artifacts:
                    arts["residual_fits"] = resid_p.artifacts[resid_art]
                    has_resid = True
                elif resid_p.status == FetchStatus.TIMEOUT_UNVERIFIED:
                    timed_out = True
                elif resid_p.status == FetchStatus.CLIENT_ERROR:
                    client_error = True

        if optical_tier is None and self.router.covers("decaps2", ra, dec):
            attempted.append("decaps2")
            decaps_art = f"{cid}_decaps2.fits"
            decaps_p = await self._fetch_validated_fits_cutout(
                client,
                survey_name="decaps2",
                host=self.host,
                url=build_legacy_cutout_url(
                    ra_deg=ra, dec_deg=dec, size_px=self.size_px, layer="decaps2"
                ),
                candidate_id=cid,
                artifact_name=decaps_art,
            )
            query_sha = query_sha or decaps_p.query_sha256
            statuses["decaps2"] = str(decaps_p.status)
            warns.extend(decaps_p.warnings)
            if decaps_p.status == FetchStatus.TIMEOUT_UNVERIFIED:
                timed_out = True
            elif decaps_p.status == FetchStatus.CLIENT_ERROR:
                client_error = True
            elif decaps_p.status == FetchStatus.OK and decaps_art in decaps_p.artifacts:
                arts["optical_fits"] = decaps_p.artifacts[decaps_art]
                optical_tier = "decaps2"
                timed_out = False
                client_error = False

        if optical_tier is None and self.router.covers("panstarrs1", ra, dec):
            attempted.append("panstarrs1")
            ps1_art = f"{cid}_panstarrs1.fits"
            ps1_p = await self._fetch_validated_fits_cutout(
                client,
                survey_name="panstarrs1",
                host="alasky.cds.unistra.fr",
                url=build_hips2fits_url(
                    PANSTARRS1_I_HIPS,
                    ra_deg=ra,
                    dec_deg=dec,
                    fov_deg=fov_deg,
                    width_px=self.size_px,
                    height_px=self.size_px,
                ),
                candidate_id=cid,
                artifact_name=ps1_art,
            )
            query_sha = query_sha or ps1_p.query_sha256
            statuses["panstarrs1"] = str(ps1_p.status)
            warns.extend(ps1_p.warnings)
            if ps1_p.status == FetchStatus.TIMEOUT_UNVERIFIED:
                timed_out = True
            elif ps1_p.status == FetchStatus.CLIENT_ERROR:
                client_error = True
            elif ps1_p.status == FetchStatus.OK and ps1_art in ps1_p.artifacts:
                arts["optical_fits"] = ps1_p.artifacts[ps1_art]
                optical_tier = "panstarrs1"
                timed_out = False
                client_error = False

        return _OpticalTierOutcome(
            attempted=attempted,
            statuses=statuses,
            artifacts=arts,
            warnings=warns,
            optical_tier=optical_tier,
            has_residual=has_resid,
            timed_out=timed_out,
            client_error=client_error,
            query_sha256=query_sha,
        )

    async def _run_nir(
        self,
        client: SurveyClientProtocol,
        *,
        cid: str,
        ra: float,
        dec: float,
        fov_deg: float,
    ) -> _NirTierOutcome:
        if not self.router.covers("vhs_ukidss", ra, dec):
            return _NirTierOutcome()
        nir_hips = VHS_KS_HIPS if dec <= 0.0 else UKIDSS_K_HIPS
        nir_sub = "vhs" if dec <= 0.0 else "ukidss"
        nir_art = f"{cid}_{nir_sub}_nir.fits"
        nir_p = await self._fetch_validated_fits_cutout(
            client,
            survey_name=f"vhs_ukidss_{nir_sub}",
            host="alasky.cds.unistra.fr",
            url=build_hips2fits_url(
                nir_hips,
                ra_deg=ra,
                dec_deg=dec,
                fov_deg=fov_deg,
                width_px=self.size_px,
                height_px=self.size_px,
            ),
            candidate_id=cid,
            artifact_name=nir_art,
        )
        statuses = {"vhs_ukidss": str(nir_p.status)}
        warns = list(nir_p.warnings)
        if nir_p.status == FetchStatus.OK and nir_art in nir_p.artifacts:
            return _NirTierOutcome(
                attempted=True,
                nir_tier=nir_sub,
                resolution_key="vhs_ukidss",
                statuses=statuses,
                artifacts={"nir_fits": nir_p.artifacts[nir_art]},
                warnings=warns,
                timed_out=False,
                query_sha256=nir_p.query_sha256,
            )

        tmass_art = f"{cid}_2mass_nir.fits"
        tm_p = await self._fetch_validated_fits_cutout(
            client,
            survey_name="2mass_k",
            host="alasky.cds.unistra.fr",
            url=build_hips2fits_url(
                TWOMASS_K_HIPS,
                ra_deg=ra,
                dec_deg=dec,
                fov_deg=fov_deg,
                width_px=self.size_px,
                height_px=self.size_px,
            ),
            candidate_id=cid,
            artifact_name=tmass_art,
        )
        statuses["2mass"] = str(tm_p.status)
        warns.extend(tm_p.warnings)
        if tm_p.status == FetchStatus.OK and tmass_art in tm_p.artifacts:
            return _NirTierOutcome(
                attempted=True,
                nir_tier="2mass",
                resolution_key="2mass",
                statuses=statuses,
                artifacts={"nir_fits": tm_p.artifacts[tmass_art]},
                warnings=warns,
                timed_out=False,
                query_sha256=tm_p.query_sha256,
            )

        timed_out = (
            nir_p.status == FetchStatus.TIMEOUT_UNVERIFIED
            or tm_p.status == FetchStatus.TIMEOUT_UNVERIFIED
        )
        client_error = (
            nir_p.status == FetchStatus.CLIENT_ERROR or tm_p.status == FetchStatus.CLIENT_ERROR
        )
        return _NirTierOutcome(
            attempted=True,
            statuses=statuses,
            warnings=warns,
            timed_out=timed_out,
            client_error=client_error,
            query_sha256=nir_p.query_sha256,
        )

    async def _fetch_euclid_vis_cutout_bytes(
        self,
        client: SurveyClient,
        *,
        mosaic_url: str,
        ra_deg: float,
        dec_deg: float,
    ) -> tuple[FetchStatus, bytes, list[str]]:
        """Fetch an exact Euclid DR1 VIS stamp via HTTP 206 byte-range FITS requests."""
        host = urlparse(mosaic_url).hostname or "irsacloud.ipac.caltech.edu"
        st_hdr, raw_hdr = await client.fetch_bytes_raw(
            host,
            mosaic_url,
            headers={"Range": f"bytes=0-{_HEADER_PREFETCH_BYTES - 1}"},
        )
        if st_hdr != FetchStatus.OK or not raw_hdr:
            return st_hdr, b"", []
        if not has_fits_magic(raw_hdr):
            return FetchStatus.CLIENT_ERROR, b"", ["euclid_dr1:invalid_fits_magic"]

        parsed = _parse_fits_header_block(raw_hdr)
        if parsed is None:
            return FetchStatus.CLIENT_ERROR, b"", ["euclid_dr1:header_parse_error"]
        hdr, data_offset = parsed

        # Handle primary header with NAXIS=0 followed by an image extension.
        if int(hdr.get("NAXIS", 0)) == 0:
            st_ext, raw_ext = await client.fetch_bytes_raw(
                host,
                mosaic_url,
                headers={
                    "Range": f"bytes={data_offset}-{data_offset + _HEADER_PREFETCH_BYTES - 1}"
                },
            )
            if st_ext != FetchStatus.OK or not raw_ext:
                return st_ext, b"", []
            ext_parsed = _parse_fits_header_block(raw_ext)
            if ext_parsed is None:
                return FetchStatus.CLIENT_ERROR, b"", ["euclid_dr1:ext_header_parse_error"]
            hdr, ext_len = ext_parsed
            data_offset += ext_len

        nx = int(hdr.get("NAXIS1", 0))
        ny = int(hdr.get("NAXIS2", 0))
        bitpix = int(hdr.get("BITPIX", 0))
        dtype_str = _FITS_DTYPE_BY_BITPIX.get(bitpix)
        if nx <= 0 or ny <= 0 or dtype_str is None:
            return FetchStatus.CLIENT_ERROR, b"", ["euclid_dr1:unsupported_fits_layout"]

        bpe = abs(bitpix) // 8
        total_image_bytes = nx * ny * bpe

        # If server returned the entire compact FITS image in the first response, validate directly.
        if len(raw_hdr) >= data_offset + total_image_bytes:
            if not fits_has_finite_pixels(raw_hdr):
                reason = (
                    "zero_masked_core"
                    if fits_has_zero_masked_core(raw_hdr)
                    else "zero_finite_pixels"
                )
                return FetchStatus.EMPTY_VERIFIED, b"", [f"euclid_dr1:{reason}"]
            return FetchStatus.OK, raw_hdr, []

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cel_wcs = WCS(hdr).celestial
            if not cel_wcs.has_celestial:
                return FetchStatus.CLIENT_ERROR, b"", ["euclid_dr1:missing_celestial_wcs"]
            cx_raw, cy_raw = cel_wcs.all_world2pix(ra_deg, dec_deg, 0)
            cx, cy = float(cx_raw), float(cy_raw)
        except Exception:
            return FetchStatus.CLIENT_ERROR, b"", ["euclid_dr1:wcs_transform_error"]

        if not (0.0 <= cx < nx and 0.0 <= cy < ny):
            return FetchStatus.EMPTY_VERIFIED, b"", ["euclid_dr1:target_outside_mosaic"]

        half = max(1, self.size_px // 2)
        cx_i, cy_i = round(cx), round(cy)
        x0 = max(0, min(nx - 1, cx_i - half))
        x1 = min(nx, x0 + self.size_px)
        y0 = max(0, min(ny - 1, cy_i - half))
        y1 = min(ny, y0 + self.size_px)

        byte_start = data_offset + y0 * nx * bpe
        byte_end = data_offset + y1 * nx * bpe - 1
        st_pix, raw_pix = await client.fetch_bytes_raw(
            host,
            mosaic_url,
            headers={"Range": f"bytes={byte_start}-{byte_end}"},
        )
        if st_pix != FetchStatus.OK or not raw_pix:
            return st_pix, b"", []

        expected_bytes = (y1 - y0) * nx * bpe
        if has_fits_magic(raw_pix):
            # Server ignored HTTP Range and returned the full FITS file starting at byte 0.
            if len(raw_pix) >= byte_end + 1:
                pixel_bytes = raw_pix[byte_start : byte_end + 1]
            else:
                return FetchStatus.CLIENT_ERROR, b"", ["euclid_dr1:range_ignored_truncated_fits"]
        else:
            if len(raw_pix) < expected_bytes:
                return FetchStatus.TIMEOUT_UNVERIFIED, b"", ["euclid_dr1:short_byte_range"]
            pixel_bytes = raw_pix[:expected_bytes]

        arr = np.frombuffer(pixel_bytes, dtype=np.dtype(dtype_str)).reshape((y1 - y0, nx))
        stamp = np.array(arr[:, x0:x1], dtype=np.float32)
        wcs_slice = cel_wcs.slice((slice(y0, y1), slice(x0, x1)))
        cutout_bytes = _build_cutout_fits_bytes(stamp, wcs_slice=wcs_slice)
        if not has_fits_magic(cutout_bytes):
            return FetchStatus.CLIENT_ERROR, b"", ["euclid_dr1:invalid_fits_magic"]
        if not fits_has_finite_pixels(cutout_bytes):
            reason = (
                "zero_masked_core"
                if fits_has_zero_masked_core(cutout_bytes)
                else "zero_finite_pixels"
            )
            return FetchStatus.EMPTY_VERIFIED, b"", [f"euclid_dr1:{reason}"]
        return FetchStatus.OK, cutout_bytes, []

    async def _run_euclid(
        self,
        client: SurveyClientProtocol,
        *,
        cid: str,
        ra: float,
        dec: float,
        euclid_covered: bool,
    ) -> _EuclidTierOutcome:
        if not euclid_covered:
            return _EuclidTierOutcome()

        mer_adql = build_euclid_dr1_mer_adql(ra, dec, radius_arcsec=self.euclid_mer_radius_arcsec)

        async def _query_mer() -> SurveyPayload:
            return await client.query_tap(
                "euclid_dr1_mer",
                "irsa.ipac.caltech.edu",
                IRSA_TAP_ENDPOINT,
                mer_adql,
                candidate_id=cid,
                maxrec=self.maxrec,
            )

        async def _query_sia(collection: str) -> SurveyPayload | None:
            if not isinstance(client, SurveyClient):
                return None
            return await client.query_scs(
                "euclid_dr1_sia",
                "irsa.ipac.caltech.edu",
                IRSA_SIA_ENDPOINT,
                build_euclid_dr1_sia_params(ra, dec, collection=collection),
                candidate_id=cid,
                maxrec=max(self.maxrec, self.euclid_sia_maxrec),
                cache_kind="euclid_sia",
            )

        mer_payload, sia_payload = await asyncio.gather(
            _query_mer(),
            _query_sia(EUCLID_DR1_VIS_MOSAIC_COLLECTION),
        )

        warns: list[str] = list(mer_payload.warnings)
        query_sha = mer_payload.query_sha256
        truncated = mer_payload.status == FetchStatus.TRUNCATED_ABORT
        timed_out = mer_payload.status == FetchStatus.TIMEOUT_UNVERIFIED
        client_error = mer_payload.status == FetchStatus.CLIENT_ERROR

        # Parse MER catalog detections within euclid_mer_radius_arcsec.
        mer_matches: list[tuple[float, dict[str, Any]]] = []
        for row in mer_payload.records:
            m_ra = _finite_float(row.get("ra"))
            m_dec = _finite_float(row.get("dec"))
            if m_ra is None or m_dec is None:
                continue
            sep = _angular_sep_arcsec(ra, dec, m_ra, m_dec)
            if sep <= self.euclid_mer_radius_arcsec:
                mer_matches.append((sep, row))
        mer_matches.sort(key=lambda pair: pair[0])

        vis_det: bool | None = None
        mer_nearest: float | None = None
        mer_neighbor_1p5 = False
        if mer_matches:
            # Prefer a VIS-detected primary row within 0.5" so NIR-only duplicate rows
            # do not mask vis_det or trigger false neighbor hits.
            primary_candidates = [
                (idx, sep, row)
                for idx, (sep, row) in enumerate(mer_matches)
                if sep <= EUCLID_MER_PRIMARY_MAX_SEP_ARCSEC
            ]
            if primary_candidates:
                primary_idx, primary_sep, primary_row = min(
                    primary_candidates,
                    key=lambda item: (
                        0 if (_finite_float(item[2].get("vis_det")) or 0.0) >= 1.0 else 1,
                        item[1],
                    ),
                )
            else:
                primary_idx = 0
                primary_sep, primary_row = mer_matches[0]

            mer_nearest = round(primary_sep, 4)
            raw_vdet = _finite_float(primary_row.get("vis_det"))
            if raw_vdet is not None:
                vis_det = raw_vdet >= 1.0

            p_ra = _finite_float(primary_row.get("ra"))
            p_dec = _finite_float(primary_row.get("dec"))
            for idx, (sep, row) in enumerate(mer_matches):
                if idx == primary_idx:
                    continue
                n_ra = _finite_float(row.get("ra"))
                n_dec = _finite_float(row.get("dec"))
                if (
                    p_ra is not None
                    and p_dec is not None
                    and n_ra is not None
                    and n_dec is not None
                ):
                    sep_from_primary = _angular_sep_arcsec(p_ra, p_dec, n_ra, n_dec)
                else:
                    sep_from_primary = sep
                if (
                    sep_from_primary < EUCLID_MER_SAME_STAR_MIN_SEP_ARCSEC
                    or sep_from_primary > EUCLID_MER_NEIGHBOR_MAX_SEP_ARCSEC
                ):
                    continue
                vdet_n = _finite_float(row.get("vis_det"))
                spurious_n = _finite_float(row.get("spurious_flag"))
                if (vdet_n is None or vdet_n >= 1.0) and (spurious_n is None or spurious_n == 0.0):
                    mer_neighbor_1p5 = True
                    break

        # Resolve VIS mosaic science FITS via IRSA SIAv2 (wide -> deep fallback).
        if sia_payload is None:
            return _EuclidTierOutcome(
                attempted=True,
                status=mer_payload.status if truncated else FetchStatus.EMPTY_VERIFIED,
                mer_status=str(mer_payload.status),
                warnings=warns,
                query_sha256=query_sha,
                vis_det=vis_det,
                mer_count=len(mer_matches),
                mer_nearest_arcsec=mer_nearest,
                mer_neighbor_within_1p5arcsec=mer_neighbor_1p5,
                truncated=truncated,
                timed_out=timed_out,
                client_error=client_error,
            )

        warns.extend(sia_payload.warnings)
        query_sha = query_sha or sia_payload.query_sha256
        sci_row = (
            select_euclid_vis_science_row(sia_payload.records)
            if sia_payload.status == FetchStatus.OK
            else None
        )
        if sci_row is None and sia_payload.status == FetchStatus.EMPTY_VERIFIED:
            deep_sia = await _query_sia(EUCLID_DR1_DEEP_MOSAIC_COLLECTION)
            if deep_sia is not None:
                sia_payload = deep_sia
                warns.extend(deep_sia.warnings)
                if deep_sia.status == FetchStatus.OK:
                    sci_row = select_euclid_vis_science_row(deep_sia.records)

        if sia_payload.status == FetchStatus.TRUNCATED_ABORT:
            truncated = True
        elif sia_payload.status == FetchStatus.TIMEOUT_UNVERIFIED:
            timed_out = True
        elif sia_payload.status == FetchStatus.CLIENT_ERROR:
            client_error = True

        if sci_row is None:
            cut_status = (
                sia_payload.status
                if sia_payload.status
                in (
                    FetchStatus.TRUNCATED_ABORT,
                    FetchStatus.TIMEOUT_UNVERIFIED,
                    FetchStatus.CLIENT_ERROR,
                )
                else FetchStatus.EMPTY_VERIFIED
            )
            return _EuclidTierOutcome(
                attempted=True,
                status=cut_status,
                mer_status=str(mer_payload.status),
                warnings=warns,
                query_sha256=query_sha,
                vis_det=vis_det,
                mer_count=len(mer_matches),
                mer_nearest_arcsec=mer_nearest,
                mer_neighbor_within_1p5arcsec=mer_neighbor_1p5,
                truncated=truncated,
                timed_out=timed_out,
                client_error=client_error,
            )

        mosaic_url = str(sci_row.get("access_url") or "").strip()
        mosaic_obs_id = str(sci_row.get("obs_id") or "").strip() or None
        assert isinstance(client, SurveyClient)
        cut_key = {
            "kind": "euclid_dr1_vis_cutout",
            "url": mosaic_url,
            "ra": round(ra, 6),
            "dec": round(dec, 6),
            "size_px": self.size_px,
        }
        cut_sha, cached_path = client.lookup_cached_cutout(cut_key, require_fits=True)
        if cached_path is not None:
            if fits_has_finite_pixels(cached_path):
                return _EuclidTierOutcome(
                    attempted=True,
                    status=FetchStatus.OK,
                    mer_status=str(mer_payload.status),
                    artifacts={"euclid_fits": str(cached_path)},
                    warnings=warns,
                    query_sha256=query_sha or cut_sha,
                    vis_det=vis_det,
                    mer_count=len(mer_matches),
                    mer_nearest_arcsec=mer_nearest,
                    mer_neighbor_within_1p5arcsec=mer_neighbor_1p5,
                    mosaic_obs_id=mosaic_obs_id,
                    truncated=truncated,
                    timed_out=timed_out,
                    client_error=client_error,
                )
            cached_path.unlink(missing_ok=True)

        cut_status, cutout_bytes, cut_warns = await self._fetch_euclid_vis_cutout_bytes(
            client,
            mosaic_url=mosaic_url,
            ra_deg=ra,
            dec_deg=dec,
        )
        warns.extend(cut_warns)
        if cut_status == FetchStatus.TIMEOUT_UNVERIFIED:
            timed_out = True
        elif cut_status == FetchStatus.CLIENT_ERROR:
            client_error = True

        arts: dict[str, str] = {}
        if cut_status == FetchStatus.OK and cutout_bytes:
            saved = client.store_cached_cutout(cut_sha, cutout_bytes)
            arts["euclid_fits"] = str(saved)

        return _EuclidTierOutcome(
            attempted=True,
            status=cut_status,
            mer_status=str(mer_payload.status),
            artifacts=arts,
            warnings=warns,
            query_sha256=query_sha or cut_sha,
            vis_det=vis_det,
            mer_count=len(mer_matches),
            mer_nearest_arcsec=mer_nearest,
            mer_neighbor_within_1p5arcsec=mer_neighbor_1p5,
            mosaic_obs_id=mosaic_obs_id,
            truncated=truncated,
            timed_out=timed_out,
            client_error=client_error,
        )

    async def fetch(
        self,
        candidate: CandidateRecord,
        client: SurveyClientProtocol,
    ) -> SurveyPayload:
        """Execute independent optical/NIR waterfall tiers concurrently and record resolution."""
        ra = candidate.ra_deg
        dec = candidate.dec_deg
        cid = candidate.candidate_id
        fov_deg = self.fov_arcsec / 3600.0

        async def _run_mast() -> SurveyPayload | None:
            if not self.check_hst_jwst:
                return None
            if isinstance(client, SurveyClient):
                return await client.query_tap(
                    "mast_hst_jwst",
                    "mast.stsci.edu",
                    MAST_CAOM_TAP_URL,
                    build_mast_hst_jwst_adql(ra, dec),
                    candidate_id=cid,
                    maxrec=self.maxrec,
                    timeout_s=self.mast_timeout_s,
                    tap_format="votable",
                )
            return await client.query_tap(
                "mast_hst_jwst",
                "mast.stsci.edu",
                MAST_CAOM_TAP_URL,
                build_mast_hst_jwst_adql(ra, dec),
                candidate_id=cid,
                maxrec=self.maxrec,
            )

        euclid_covered = self.router.covers("euclid_dr1_foundation", ra, dec)

        mast_payload, euclid_res, opt_res, nir_res = await asyncio.gather(
            _run_mast(),
            self._run_euclid(client, cid=cid, ra=ra, dec=dec, euclid_covered=euclid_covered),
            self._run_optical(client, cid=cid, ra=ra, dec=dec, fov_deg=fov_deg),
            self._run_nir(client, cid=cid, ra=ra, dec=dec, fov_deg=fov_deg),
        )

        artifacts: dict[str, str] = {}
        warnings: list[str] = []
        tiers_attempted: list[str] = []
        tiers_succeeded: list[str] = []
        tier_statuses: dict[str, str] = {}
        query_sha = ""
        saw_truncated = False
        saw_timeout = False
        saw_client_error = False
        hst_obs_count = 0
        jwst_obs_count = 0

        if mast_payload is not None:
            tiers_attempted.append("hst_jwst")
            query_sha = query_sha or mast_payload.query_sha256
            tier_statuses["hst_jwst"] = str(mast_payload.status)
            warnings.extend(mast_payload.warnings)
            if mast_payload.status == FetchStatus.TRUNCATED_ABORT:
                saw_truncated = True
            elif mast_payload.status == FetchStatus.TIMEOUT_UNVERIFIED:
                saw_timeout = True
            elif mast_payload.status == FetchStatus.CLIENT_ERROR:
                saw_client_error = True
            elif mast_payload.status == FetchStatus.OK:
                for row in mast_payload.records:
                    coll = str(row.get("obs_collection", "")).upper()
                    if coll == "JWST":
                        jwst_obs_count += 1
                    elif coll == "HST":
                        hst_obs_count += 1
                if jwst_obs_count > 0:
                    tiers_succeeded.append("jwst")
                if hst_obs_count > 0:
                    tiers_succeeded.append("hst")
        else:
            tier_statuses["hst_jwst"] = "NOT_RUN"

        if euclid_res.attempted:
            tiers_attempted.append("euclid_dr1")
            query_sha = query_sha or euclid_res.query_sha256
            tier_statuses["euclid_dr1"] = str(euclid_res.status or FetchStatus.EMPTY_VERIFIED)
            tier_statuses["euclid_dr1_mer"] = euclid_res.mer_status
            warnings.extend(euclid_res.warnings)
            if euclid_res.truncated:
                saw_truncated = True
            if euclid_res.timed_out:
                saw_timeout = True
            if euclid_res.client_error:
                saw_client_error = True
            if euclid_res.status == FetchStatus.OK and "euclid_fits" in euclid_res.artifacts:
                artifacts["euclid_fits"] = euclid_res.artifacts["euclid_fits"]
                tiers_succeeded.append("euclid_dr1")

        tiers_attempted.extend(opt_res.attempted)
        tier_statuses.update(opt_res.statuses)
        artifacts.update(opt_res.artifacts)
        warnings.extend(opt_res.warnings)
        query_sha = query_sha or opt_res.query_sha256
        if opt_res.timed_out:
            saw_timeout = True
        if opt_res.client_error:
            saw_client_error = True
        if opt_res.optical_tier is not None:
            tiers_succeeded.append(opt_res.optical_tier)

        if nir_res.attempted:
            tiers_attempted.append("vhs_ukidss")
            tier_statuses.update(nir_res.statuses)
            artifacts.update(nir_res.artifacts)
            warnings.extend(nir_res.warnings)
            query_sha = query_sha or nir_res.query_sha256
            if nir_res.timed_out:
                saw_timeout = True
            if nir_res.client_error:
                saw_client_error = True
            if nir_res.resolution_key is not None:
                tiers_succeeded.append(nir_res.resolution_key)

        resolutions = [
            (TIER_RESOLUTION_ARCSEC[t], t) for t in tiers_succeeded if t in TIER_RESOLUTION_ARCSEC
        ]
        best_res_arcsec, best_tier = (
            min(resolutions, key=lambda pair: pair[0]) if resolutions else (None, None)
        )

        optical_timeout_unrecovered = (
            opt_res.optical_tier is None
            and opt_res.timed_out
            and "euclid_dr1" not in tiers_succeeded
        )

        if saw_truncated:
            status = FetchStatus.TRUNCATED_ABORT
        elif optical_timeout_unrecovered:
            status = FetchStatus.TIMEOUT_UNVERIFIED
        elif tiers_succeeded:
            status = FetchStatus.OK
        elif saw_timeout:
            status = FetchStatus.TIMEOUT_UNVERIFIED
        elif saw_client_error:
            status = FetchStatus.CLIENT_ERROR
        else:
            status = FetchStatus.EMPTY_VERIFIED

        summary_record: dict[str, Any] = {
            "best_tier": best_tier,
            "deblending_resolution_arcsec": best_res_arcsec,
            "optical_tier": opt_res.optical_tier,
            "nir_tier": nir_res.nir_tier,
            "has_residual": opt_res.has_residual,
            "euclid_covered": euclid_covered,
            "euclid_vis_det": euclid_res.vis_det,
            "euclid_mer_count": euclid_res.mer_count,
            "euclid_mer_nearest_arcsec": euclid_res.mer_nearest_arcsec,
            "euclid_mer_neighbor_within_1p5arcsec": euclid_res.mer_neighbor_within_1p5arcsec,
            "euclid_mosaic_obs_id": euclid_res.mosaic_obs_id,
            "hst_obs_count": hst_obs_count,
            "jwst_obs_count": jwst_obs_count,
            "tiers_attempted": tiers_attempted,
            "tiers_succeeded": tiers_succeeded,
            "tier_statuses": tier_statuses,
        }

        return SurveyPayload(
            survey_name=self.name,
            candidate_id=cid,
            status=status,
            row_count=1 if tiers_succeeded else 0,
            maxrec=self.maxrec,
            query_sha256=query_sha,
            records=[summary_record],
            artifacts=artifacts,
            warnings=warnings,
        )
