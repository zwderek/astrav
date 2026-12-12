"""Full-sky optical/NIR imaging waterfall SurveyPlugin with exact deblending resolution."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from urllib.parse import quote

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import CandidateRecord, FetchStatus, SurveyPayload
from astrav.surveys.client import SurveyClient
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

        artifacts: dict[str, str] = {}
        warnings: list[str] = []
        tiers_attempted: list[str] = []
        tiers_succeeded: list[str] = []
        tier_statuses: dict[str, str] = {}
        query_sha = ""
        saw_truncated = False
        saw_timeout = False
        hst_obs_count = 0
        jwst_obs_count = 0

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
            euclid_url = build_hips2fits_url(
                EUCLID_VIS_HIPS,
                ra_deg=ra,
                dec_deg=dec,
                fov_deg=fov_deg,
                width_px=self.size_px,
                height_px=self.size_px,
            )
            return await client.fetch_cutout(
                "euclid_dr1",
                "alasky.cds.unistra.fr",
                euclid_url,
                candidate_id=cid,
                artifact_name=f"{cid}_euclid_dr1.fits",
            )

        async def _run_optical() -> tuple[
            list[str],
            dict[str, str],
            dict[str, str],
            list[str],
            str | None,
            bool,
            bool,
            str,
        ]:
            opt_attempted: list[str] = []
            opt_statuses: dict[str, str] = {}
            opt_arts: dict[str, str] = {}
            opt_warns: list[str] = []
            opt_tier: str | None = None
            has_resid = False
            opt_timeout = False
            opt_sha = ""

            if self.router.covers("legacy_dr10", ra, dec):
                opt_attempted.append("legacy_dr10")
                leg_art = f"{cid}_legacy_dr10.fits"
                resid_art = f"{cid}_legacy_dr10_resid.fits"
                leg_p, resid_p = await asyncio.gather(
                    client.fetch_cutout(
                        self.name,
                        self.host,
                        build_legacy_cutout_url(
                            ra_deg=ra, dec_deg=dec, size_px=self.size_px, layer=self.layer
                        ),
                        candidate_id=cid,
                        artifact_name=leg_art,
                    ),
                    client.fetch_cutout(
                        f"{self.name}_resid",
                        self.host,
                        build_legacy_cutout_url(
                            ra_deg=ra,
                            dec_deg=dec,
                            size_px=self.size_px,
                            layer=self.residual_layer,
                        ),
                        candidate_id=cid,
                        artifact_name=resid_art,
                    ),
                )
                opt_sha = leg_p.query_sha256
                opt_statuses["legacy_dr10"] = str(leg_p.status)
                opt_statuses["legacy_dr10_resid"] = str(resid_p.status)
                opt_warns.extend(leg_p.warnings)
                opt_warns.extend(resid_p.warnings)
                if leg_p.status == FetchStatus.TIMEOUT_UNVERIFIED:
                    opt_timeout = True
                elif leg_p.status == FetchStatus.OK and leg_art in leg_p.artifacts:
                    opt_arts[leg_art] = leg_p.artifacts[leg_art]
                    opt_arts["optical_fits"] = leg_p.artifacts[leg_art]
                    opt_tier = "legacy_dr10"
                    if resid_p.status == FetchStatus.OK and resid_art in resid_p.artifacts:
                        opt_arts["residual_fits"] = resid_p.artifacts[resid_art]
                        has_resid = True
                    elif resid_p.status == FetchStatus.TIMEOUT_UNVERIFIED:
                        opt_timeout = True

            elif self.router.covers("decaps2", ra, dec):
                opt_attempted.append("decaps2")
                decaps_art = f"{cid}_decaps2.fits"
                decaps_p = await client.fetch_cutout(
                    "decaps2",
                    self.host,
                    build_legacy_cutout_url(
                        ra_deg=ra, dec_deg=dec, size_px=self.size_px, layer="decaps2"
                    ),
                    candidate_id=cid,
                    artifact_name=decaps_art,
                )
                opt_sha = decaps_p.query_sha256
                opt_statuses["decaps2"] = str(decaps_p.status)
                opt_warns.extend(decaps_p.warnings)
                if decaps_p.status == FetchStatus.TIMEOUT_UNVERIFIED:
                    opt_timeout = True
                elif decaps_p.status == FetchStatus.OK and decaps_art in decaps_p.artifacts:
                    opt_arts["optical_fits"] = decaps_p.artifacts[decaps_art]
                    opt_tier = "decaps2"

            if opt_tier is None and self.router.covers("panstarrs1", ra, dec):
                opt_attempted.append("panstarrs1")
                ps1_art = f"{cid}_panstarrs1.fits"
                ps1_p = await client.fetch_cutout(
                    "panstarrs1",
                    "alasky.cds.unistra.fr",
                    build_hips2fits_url(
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
                opt_sha = opt_sha or ps1_p.query_sha256
                opt_statuses["panstarrs1"] = str(ps1_p.status)
                opt_warns.extend(ps1_p.warnings)
                if ps1_p.status == FetchStatus.TIMEOUT_UNVERIFIED:
                    opt_timeout = True
                elif ps1_p.status == FetchStatus.OK and ps1_art in ps1_p.artifacts:
                    opt_arts["optical_fits"] = ps1_p.artifacts[ps1_art]
                    opt_tier = "panstarrs1"

            return (
                opt_attempted,
                opt_statuses,
                opt_arts,
                opt_warns,
                opt_tier,
                has_resid,
                opt_timeout,
                opt_sha,
            )

        async def _run_nir() -> tuple[
            bool, str | None, str | None, dict[str, str], dict[str, str], list[str], bool, str
        ]:
            if not self.router.covers("vhs_ukidss", ra, dec):
                return False, None, None, {}, {}, [], False, ""
            nir_hips = VHS_KS_HIPS if dec <= 0.0 else UKIDSS_K_HIPS
            nir_sub = "vhs" if dec <= 0.0 else "ukidss"
            nir_art = f"{cid}_{nir_sub}_nir.fits"
            nir_p = await client.fetch_cutout(
                f"vhs_ukidss_{nir_sub}",
                "alasky.cds.unistra.fr",
                build_hips2fits_url(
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
            statuses_out = {"vhs_ukidss": str(nir_p.status)}
            warns_out = list(nir_p.warnings)
            if nir_p.status == FetchStatus.OK and nir_art in nir_p.artifacts:
                return (
                    True,
                    nir_sub,
                    "vhs_ukidss",
                    statuses_out,
                    {"nir_fits": nir_p.artifacts[nir_art]},
                    warns_out,
                    False,
                    nir_p.query_sha256,
                )

            # Fallback to 2MASS K-band via CDS hips2fits outside VHS/UKIDSS LAS footprint.
            tmass_art = f"{cid}_2mass_nir.fits"
            tm_p = await client.fetch_cutout(
                "2mass_k",
                "alasky.cds.unistra.fr",
                build_hips2fits_url(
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
            statuses_out["2mass"] = str(tm_p.status)
            warns_out.extend(tm_p.warnings)
            if tm_p.status == FetchStatus.OK and tmass_art in tm_p.artifacts:
                return (
                    True,
                    "2mass",
                    "2mass",
                    statuses_out,
                    {"nir_fits": tm_p.artifacts[tmass_art]},
                    warns_out,
                    False,
                    tm_p.query_sha256,
                )
            nir_to = (
                nir_p.status == FetchStatus.TIMEOUT_UNVERIFIED
                or tm_p.status == FetchStatus.TIMEOUT_UNVERIFIED
            )
            return True, None, None, statuses_out, {}, warns_out, nir_to, nir_p.query_sha256

        mast_payload, euclid_payload, opt_res, nir_res = await asyncio.gather(
            _run_mast(),
            _run_euclid(),
            _run_optical(),
            _run_nir(),
        )

        if mast_payload is not None:
            tiers_attempted.append("hst_jwst")
            query_sha = query_sha or mast_payload.query_sha256
            tier_statuses["hst_jwst"] = str(mast_payload.status)
            warnings.extend(mast_payload.warnings)
            if mast_payload.status == FetchStatus.TRUNCATED_ABORT:
                saw_truncated = True
            elif mast_payload.status == FetchStatus.TIMEOUT_UNVERIFIED:
                saw_timeout = True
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
            elif euclid_payload.status == FetchStatus.OK and e_art in euclid_payload.artifacts:
                artifacts["euclid_fits"] = euclid_payload.artifacts[e_art]
                tiers_succeeded.append("euclid_dr1")

        (
            opt_attempted,
            opt_statuses,
            opt_arts,
            opt_warns,
            optical_tier,
            has_residual,
            opt_timeout,
            opt_sha,
        ) = opt_res
        tiers_attempted.extend(opt_attempted)
        tier_statuses.update(opt_statuses)
        artifacts.update(opt_arts)
        warnings.extend(opt_warns)
        query_sha = query_sha or opt_sha
        if opt_timeout:
            saw_timeout = True
        if optical_tier is not None:
            tiers_succeeded.append(optical_tier)

        (
            nir_tried,
            nir_tier,
            nir_res_key,
            nir_statuses,
            nir_arts,
            nir_warns,
            nir_timeout,
            nir_sha,
        ) = nir_res
        if nir_tried:
            tiers_attempted.append("vhs_ukidss")
            tier_statuses.update(nir_statuses)
            artifacts.update(nir_arts)
            warnings.extend(nir_warns)
            query_sha = query_sha or nir_sha
            if nir_timeout:
                saw_timeout = True
            if nir_res_key is not None:
                tiers_succeeded.append(nir_res_key)

        resolutions = [
            (TIER_RESOLUTION_ARCSEC[t], t) for t in tiers_succeeded if t in TIER_RESOLUTION_ARCSEC
        ]
        if resolutions:
            best_res_arcsec, best_tier = min(resolutions, key=lambda pair: pair[0])
        else:
            best_res_arcsec = None
            best_tier = None

        if saw_truncated:
            status = FetchStatus.TRUNCATED_ABORT
        elif tiers_succeeded:
            status = FetchStatus.OK
        elif saw_timeout:
            status = FetchStatus.TIMEOUT_UNVERIFIED
        else:
            status = FetchStatus.EMPTY_VERIFIED

        summary_record: dict[str, Any] = {
            "best_tier": best_tier,
            "deblending_resolution_arcsec": best_res_arcsec,
            "optical_tier": optical_tier,
            "nir_tier": nir_tier,
            "has_residual": has_residual,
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
