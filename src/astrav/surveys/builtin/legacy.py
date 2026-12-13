"""Full-sky optical/NIR imaging waterfall SurveyPlugin with exact deblending resolution."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import CandidateRecord, FetchStatus, SurveyPayload
from astrav.surveys.client import SurveyClient
from astrav.surveys.http_archive import fits_has_finite_pixels, has_fits_magic
from astrav.surveys.moc_router import MocSurveyRouter

LEGACY_CUTOUT_URL = "https://www.legacysurvey.org/viewer/fits-cutout"
CDS_HIPS2FITS_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
MAST_CAOM_TAP_URL = "https://mast.stsci.edu/vo-tap/api/v0.1/caom/sync"
EUCLID_VIS_HIPS = "CDS/P/Euclid/Q1/VIS"
PANSTARRS1_I_HIPS = "CDS/P/PanSTARRS/DR1/i"
VHS_KS_HIPS = "wfau.roe.ac.uk/P/VISTA/VHS/K"
UKIDSS_K_HIPS = "wfau.roe.ac.uk/P/UKIDSS/LAS/K"
TWOMASS_K_HIPS = "CDS/P/2MASS/K"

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
    """Build a CDS ``hips2fits`` cutout URL for Pan-STARRS1, VHS/UKIDSS, 2MASS, or Euclid HiPS."""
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
        check_hst_jwst: bool = True,
        mast_timeout_s: float = 12.0,
        maxrec: int = 200,
    ) -> None:
        self.size_px = size_px
        self.fov_arcsec = fov_arcsec
        self.layer = layer
        self.residual_layer = residual_layer
        self.router = router or MocSurveyRouter.with_default_surveys(moc_dir=moc_dir)
        self.check_hst_jwst = check_hst_jwst
        self.mast_timeout_s = mast_timeout_s
        self.maxrec = maxrec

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
        head = b""
        try:
            with path.open("rb") as handle:
                head = handle.read(64)
        except OSError:
            head = b""
        if not has_fits_magic(head):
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
            return payload.model_copy(
                update={
                    "status": FetchStatus.EMPTY_VERIFIED,
                    "row_count": 0,
                    "artifacts": {},
                    "warnings": [*payload.warnings, f"{survey_name}:zero_finite_pixels"],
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

        elif self.router.covers("decaps2", ra, dec):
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
            query_sha = decaps_p.query_sha256
            statuses["decaps2"] = str(decaps_p.status)
            warns.extend(decaps_p.warnings)
            if decaps_p.status == FetchStatus.TIMEOUT_UNVERIFIED:
                timed_out = True
            elif decaps_p.status == FetchStatus.CLIENT_ERROR:
                client_error = True
            elif decaps_p.status == FetchStatus.OK and decaps_art in decaps_p.artifacts:
                arts["optical_fits"] = decaps_p.artifacts[decaps_art]
                optical_tier = "decaps2"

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

        async def _run_euclid() -> SurveyPayload | None:
            if not euclid_covered:
                return None
            return await self._fetch_validated_fits_cutout(
                client,
                survey_name="euclid_dr1",
                host="alasky.cds.unistra.fr",
                url=build_hips2fits_url(
                    EUCLID_VIS_HIPS,
                    ra_deg=ra,
                    dec_deg=dec,
                    fov_deg=fov_deg,
                    width_px=self.size_px,
                    height_px=self.size_px,
                ),
                candidate_id=cid,
                artifact_name=f"{cid}_euclid_dr1.fits",
            )

        mast_payload, euclid_payload, opt_res, nir_res = await asyncio.gather(
            _run_mast(),
            _run_euclid(),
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

        if euclid_payload is not None:
            tiers_attempted.append("euclid_dr1")
            query_sha = query_sha or euclid_payload.query_sha256
            tier_statuses["euclid_dr1"] = str(euclid_payload.status)
            warnings.extend(euclid_payload.warnings)
            e_art = f"{cid}_euclid_dr1.fits"
            if euclid_payload.status == FetchStatus.TIMEOUT_UNVERIFIED:
                saw_timeout = True
            elif euclid_payload.status == FetchStatus.CLIENT_ERROR:
                saw_client_error = True
            elif euclid_payload.status == FetchStatus.OK and e_art in euclid_payload.artifacts:
                artifacts["euclid_fits"] = euclid_payload.artifacts[e_art]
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

        if saw_truncated:
            status = FetchStatus.TRUNCATED_ABORT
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
