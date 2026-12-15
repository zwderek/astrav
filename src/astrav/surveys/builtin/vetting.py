"""Built-in multi-archive vetting SurveyPlugin (X-ray, SDSS-V, SIMBAD, VSX, SkyBoT, ADS)."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from astropy.time import Time

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import CandidateRecord, FetchStatus, SurveyPayload
from astrav.surveys.client import SurveyClient
from astrav.surveys.http_archive import load_env_secret
from astrav.surveys.moc_router import MocSurveyRouter

EROSITA_DR2_SCS_ENDPOINT = "https://erosita.mpe.mpg.de/erodat/catalogue/SCS"
XMM_5DR15_TAP_ENDPOINT = "https://nxsa.esac.esa.int/tap-server/tap/sync"
SDSS5_VALIS_CONE_ENDPOINT = "https://api.sdss.org/valis/query/cone"
SIMBAD_TAP_ENDPOINT = "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"
SIMBAD_MIRROR_TAP_ENDPOINT = "https://simbad.harvard.edu/simbad/sim-tap/sync"
VSX_VIZIER_HARVARD_ENDPOINT = "https://vizier.cfa.harvard.edu/viz-bin/votable"
VSX_VIZIER_TAP_ENDPOINT = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
SKYBOT_CONE_ENDPOINT = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
NASA_ADS_SEARCH_ENDPOINT = "https://api.adsabs.harvard.edu/v1/search/query"
VETTING_TIMEOUT_S = 45.0
CORE_VETTING_ARCHIVES: tuple[str, ...] = ("simbad", "skybot", "ads")


def _jyear_to_skybot_iso(epoch_jyear: float) -> str:
    """Convert Julian year (e.g. 2016.0) to ISO UTC string accepted by IMCCE SkyBoT."""
    return str(Time(epoch_jyear, format="jyear", scale="utc").isot).split(".")[0]


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def filter_skybot_by_radius(
    matches: list[dict[str, Any]],
    *,
    max_radius_arcsec: float,
) -> list[dict[str, Any]]:
    """Keep only SkyBoT rows whose reported separation lies within ``max_radius_arcsec``."""
    filtered: list[dict[str, Any]] = []
    for row in matches:
        dist: float | None = None
        for key in ("d (arcsec)", "d", "distance", "sep_arcsec", "dist"):
            val = _finite_float(row.get(key))
            if val is not None:
                dist = val
                break
        if dist is None or dist <= max_radius_arcsec:
            filtered.append(row)
    return filtered


def build_erosita_dr2_scs_params(
    ra_deg: float,
    dec_deg: float,
    *,
    radius_arcsec: float = 15.0,
) -> dict[str, str]:
    """Build MPE eRODat DR2_Main Simple Cone Search parameters (180 < l < 360)."""
    radius_deg = radius_arcsec / 3600.0
    return {
        "CAT": "DR2_Main",
        "RA": f"{ra_deg:.6f}",
        "DEC": f"{dec_deg:.6f}",
        "SR": f"{radius_deg:.6f}",
        "VERB": "2",
    }


def build_xmm_5dr15_adql(ra_deg: float, dec_deg: float, *, radius_arcsec: float = 15.0) -> str:
    """Build 5XMM-DR15 X-ray catalog cone ADQL query."""
    radius_deg = radius_arcsec / 3600.0
    return (
        "SELECT iauname, sc_ra, sc_dec, sc_ep_8_flux, sc_ep_8_flux_err, sc_det_ml, sc_sum_flag "
        "FROM xsa.v_epic_source_cat "
        "WHERE CONTAINS(POINT('ICRS', sc_ra, sc_dec), "
        f"CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.6f})) = 1"
    )


def build_simbad_adql(ra_deg: float, dec_deg: float, *, radius_arcsec: float = 10.0) -> str:
    """Build SIMBAD main identifier, object type, and spectral type cone ADQL query."""
    radius_deg = radius_arcsec / 3600.0
    return (
        "SELECT main_id, otype, otype_txt, sp_type, ra, dec, rvz_radvel "
        "FROM basic "
        "WHERE CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.6f})) = 1"
    )


def build_simbad_bibcodes_adql(
    ra_deg: float,
    dec_deg: float,
    *,
    radius_arcsec: float = 10.0,
    top: int = 50,
) -> str:
    """Build SIMBAD TAP query joining ``basic``, ``has_ref``, and ``ref`` for object bibcodes."""
    radius_deg = radius_arcsec / 3600.0
    return (
        f"SELECT TOP {max(1, top)} b.main_id, r.bibcode, r.title "
        "FROM basic AS b "
        "JOIN has_ref AS hr ON hr.oidref = b.oid "
        "JOIN ref AS r ON r.oidbib = hr.oidbibref "
        "WHERE CONTAINS(POINT('ICRS', b.ra, b.dec), "
        f"CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.6f})) = 1"
    )


def build_vsx_vizier_params(
    ra_deg: float,
    dec_deg: float,
    *,
    radius_arcsec: float = 10.0,
    maxrec: int = 100,
) -> dict[str, str]:
    """Build Harvard VizieR VOTable cone query parameters for AAVSO VSX (``B/vsx/vsx``)."""
    return {
        "-source": "B/vsx/vsx",
        "-c": f"{ra_deg:.6f} {dec_deg:+.6f}",
        "-c.rs": f"{radius_arcsec:.2f}",
        "-out.max": str(maxrec),
        "-out": "OID,Name,Type,Period,max,min,RAJ2000,DEJ2000",
    }


def build_vsx_adql(ra_deg: float, dec_deg: float, *, radius_arcsec: float = 10.0) -> str:
    """Build AAVSO VSX variable star catalog cone ADQL query via VizieR TAP."""
    radius_deg = radius_arcsec / 3600.0
    return (
        'SELECT OID, Name, Type, Period, "max", "min", RAJ2000, DEJ2000 '
        'FROM "B/vsx/vsx" '
        "WHERE CONTAINS(POINT('ICRS', RAJ2000, DEJ2000), "
        f"CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.6f})) = 1"
    )


def build_ads_query(candidate: CandidateRecord, *, simbad_main_id: str | None = None) -> str:
    """Build a bounded NASA ADS query string from target identifiers."""
    terms: list[str] = []
    if simbad_main_id:
        cleaned = simbad_main_id.replace('"', "").strip()
        if cleaned:
            terms.append(f'full:"{cleaned}"')
    if candidate.gaia_source_id is not None:
        terms.append(f'full:"{candidate.gaia_source_id}"')
    tmass = str(candidate.metadata.get("tmass_id") or "").strip()
    if tmass:
        tmass_norm = tmass if tmass.upper().startswith(("J", "2MASS")) else f"J{tmass}"
        terms.append(f'full:"{tmass_norm}"')
    allwise = str(candidate.metadata.get("allwise_designation") or "").strip()
    if allwise:
        terms.append(f'full:"{allwise}"')
    if not terms:
        terms.append(f'full:"{candidate.candidate_id}"')
    return " OR ".join(terms)


def _extract_ads_num_found(payload: SurveyPayload) -> int | None:
    if not payload.records:
        return None
    first = payload.records[0]
    resp = first.get("response")
    raw = resp.get("numFound") if isinstance(resp, dict) else first.get("numFound")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _extract_list_rows(payload: SurveyPayload, *keys: str) -> list[dict[str, Any]]:
    if not payload.records:
        return []
    first = payload.records[0]
    for key in keys:
        node = first.get(key)
        if isinstance(node, list):
            return [dict(item) if isinstance(item, dict) else {"value": item} for item in node]
        if isinstance(node, dict):
            docs = node.get("docs") or node.get("data") or node.get("results")
            if isinstance(docs, list):
                return [dict(item) if isinstance(item, dict) else {"value": item} for item in docs]
    if len(payload.records) > 1 or any(
        k in first for k in ("sdss_id", "catalogid", "bibcode", "Name", "name", "num", "Num")
    ):
        return [dict(r) for r in payload.records]
    return []


def _aggregate_vetting_status(
    sub_statuses: Mapping[str, FetchStatus | str],
    total_matches: int,
) -> FetchStatus:
    active_vals = [s for s in sub_statuses.values() if isinstance(s, FetchStatus)]
    if any(s == FetchStatus.TRUNCATED_ABORT for s in active_vals):
        return FetchStatus.TRUNCATED_ABORT
    failure_states = (FetchStatus.TIMEOUT_UNVERIFIED, FetchStatus.CLIENT_ERROR)
    if active_vals and all(s in failure_states for s in active_vals):
        if any(s == FetchStatus.TIMEOUT_UNVERIFIED for s in active_vals):
            return FetchStatus.TIMEOUT_UNVERIFIED
        return FetchStatus.CLIENT_ERROR
    core_statuses = [sub_statuses.get(core) for core in CORE_VETTING_ARCHIVES]
    if any(s == FetchStatus.TIMEOUT_UNVERIFIED for s in core_statuses):
        return FetchStatus.TIMEOUT_UNVERIFIED
    if any(s == FetchStatus.CLIENT_ERROR for s in core_statuses):
        return FetchStatus.CLIENT_ERROR
    if total_matches > 0 or any(s == FetchStatus.OK for s in active_vals):
        return FetchStatus.OK
    return FetchStatus.EMPTY_VERIFIED


class VettingSurveyPlugin:
    """Multi-archive vetting plugin: eROSITA DR2, 5XMM-DR15, SDSS-V, SIMBAD, VSX, SkyBoT, ADS."""

    name: str = "vetting"
    host: str = "simbad.cds.unistra.fr"

    def __init__(
        self,
        *,
        xray_radius_arcsec: float = 15.0,
        catalog_radius_arcsec: float = 10.0,
        skybot_radius_arcsec: float = 30.0,
        vetting_timeout_s: float = VETTING_TIMEOUT_S,
        maxrec: int = 100,
        ads_rows: int = 20,
        router: MocSurveyRouter | None = None,
        moc_dir: str | Path = "./data/mocs",
        env_path: str | Path | None = ".env",
        check_xmm: bool = False,
        check_vsx: bool = True,
    ) -> None:
        self.xray_radius_arcsec = xray_radius_arcsec
        self.catalog_radius_arcsec = catalog_radius_arcsec
        self.skybot_radius_arcsec = skybot_radius_arcsec
        self.vetting_timeout_s = vetting_timeout_s
        self.maxrec = maxrec
        self.ads_rows = min(ads_rows, max(1, maxrec - 1))
        self.router = router or MocSurveyRouter.with_default_surveys(moc_dir=moc_dir)
        self.env_path = env_path
        self.check_xmm = check_xmm
        self.check_vsx = check_vsx

    async def _query_tap_with_timeout(
        self,
        client: SurveyClientProtocol,
        survey_name: str,
        host: str,
        endpoint: str,
        adql: str,
        *,
        candidate_id: str,
        timeout_s: float | None = None,
    ) -> SurveyPayload:
        if isinstance(client, SurveyClient):
            return await client.query_tap(
                survey_name,
                host,
                endpoint,
                adql,
                candidate_id=candidate_id,
                maxrec=self.maxrec,
                timeout_s=timeout_s,
            )
        return await client.query_tap(
            survey_name,
            host,
            endpoint,
            adql,
            candidate_id=candidate_id,
            maxrec=self.maxrec,
        )

    async def _query_scs_with_timeout(
        self,
        client: SurveyClientProtocol,
        survey_name: str,
        host: str,
        endpoint: str,
        params: dict[str, Any],
        *,
        candidate_id: str,
        timeout_s: float | None = None,
    ) -> SurveyPayload:
        if isinstance(client, SurveyClient):
            return await client.query_scs(
                survey_name,
                host,
                endpoint,
                params,
                candidate_id=candidate_id,
                maxrec=self.maxrec,
                timeout_s=timeout_s,
            )
        return SurveyPayload(
            survey_name=survey_name,
            candidate_id=candidate_id,
            status=FetchStatus.TIMEOUT_UNVERIFIED,
            warnings=[f"{survey_name}:scs_client_unavailable"],
        )

    async def _fetch_json_with_timeout(
        self,
        client: SurveyClientProtocol,
        survey_name: str,
        host: str,
        url: str,
        *,
        candidate_id: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> SurveyPayload:
        if isinstance(client, SurveyClient):
            return await client.fetch_json(
                survey_name,
                host,
                url,
                candidate_id=candidate_id,
                params=params,
                headers=headers,
                timeout_s=timeout_s,
                maxrec=self.maxrec,
            )
        return SurveyPayload(
            survey_name=survey_name,
            candidate_id=candidate_id,
            status=FetchStatus.TIMEOUT_UNVERIFIED,
            warnings=[f"{survey_name}:json_client_unavailable"],
        )

    async def fetch(
        self,
        candidate: CandidateRecord,
        client: SurveyClientProtocol,
    ) -> SurveyPayload:
        """Query independent vetting archives concurrently, then NASA ADS with strict timeouts."""
        ra = candidate.ra_deg
        dec = candidate.dec_deg
        cid = candidate.candidate_id

        sub_statuses: dict[str, FetchStatus | str] = {}
        warnings: list[str] = []
        query_sha = ""

        erosita_covered = self.router.covers("erosita_de_dr2", ra, dec)

        async def _run_erosita() -> SurveyPayload | None:
            if not erosita_covered:
                return None
            return await self._query_scs_with_timeout(
                client,
                "erosita_de_dr2",
                "erosita.mpe.mpg.de",
                EROSITA_DR2_SCS_ENDPOINT,
                build_erosita_dr2_scs_params(ra, dec, radius_arcsec=self.xray_radius_arcsec),
                candidate_id=cid,
                timeout_s=min(self.vetting_timeout_s, 25.0),
            )

        async def _run_xmm() -> SurveyPayload | None:
            if not self.check_xmm:
                return None
            return await self._query_tap_with_timeout(
                client,
                "5xmm_dr15",
                "nxsa.esac.esa.int",
                XMM_5DR15_TAP_ENDPOINT,
                build_xmm_5dr15_adql(ra, dec, radius_arcsec=self.xray_radius_arcsec),
                candidate_id=cid,
                timeout_s=min(self.vetting_timeout_s, 25.0),
            )

        async def _run_vsx() -> SurveyPayload | None:
            if not self.check_vsx:
                return None
            if isinstance(client, SurveyClient):
                primary = await client.query_scs(
                    "vsx",
                    "vizier.cfa.harvard.edu",
                    VSX_VIZIER_HARVARD_ENDPOINT,
                    build_vsx_vizier_params(
                        ra,
                        dec,
                        radius_arcsec=self.catalog_radius_arcsec,
                        maxrec=self.maxrec,
                    ),
                    candidate_id=cid,
                    maxrec=self.maxrec,
                    timeout_s=self.vetting_timeout_s,
                    cache_kind="vsx",
                )
                if primary.status not in (
                    FetchStatus.TIMEOUT_UNVERIFIED,
                    FetchStatus.CLIENT_ERROR,
                ):
                    return primary
            return await self._query_tap_with_timeout(
                client,
                "vsx_tap_fallback",
                "tapvizier.cds.unistra.fr",
                VSX_VIZIER_TAP_ENDPOINT,
                build_vsx_adql(ra, dec, radius_arcsec=self.catalog_radius_arcsec),
                candidate_id=cid,
                timeout_s=self.vetting_timeout_s,
            )

        async def _query_simbad_tap(tag: str, adql: str) -> SurveyPayload:
            primary = await self._query_tap_with_timeout(
                client,
                tag,
                "simbad.cds.unistra.fr",
                SIMBAD_TAP_ENDPOINT,
                adql,
                candidate_id=cid,
                timeout_s=self.vetting_timeout_s,
            )
            if primary.status not in (FetchStatus.TIMEOUT_UNVERIFIED, FetchStatus.CLIENT_ERROR):
                return primary
            return await self._query_tap_with_timeout(
                client,
                f"{tag}_cfa_mirror",
                "simbad.harvard.edu",
                SIMBAD_MIRROR_TAP_ENDPOINT,
                adql,
                candidate_id=cid,
                timeout_s=self.vetting_timeout_s,
            )

        async def _run_simbad() -> SurveyPayload:
            return await _query_simbad_tap(
                "simbad",
                build_simbad_adql(ra, dec, radius_arcsec=self.catalog_radius_arcsec),
            )

        (
            ero_payload,
            xmm_payload,
            valis_payload,
            simbad_payload,
            vsx_payload,
            skybot_payload,
        ) = await asyncio.gather(
            _run_erosita(),
            _run_xmm(),
            self._fetch_json_with_timeout(
                client,
                "sdss5_dr20_valis",
                "api.sdss.org",
                SDSS5_VALIS_CONE_ENDPOINT,
                candidate_id=cid,
                params={
                    "ra": f"{ra:.6f}",
                    "dec": f"{dec:.6f}",
                    "radius": f"{self.catalog_radius_arcsec / 3600.0:.6f}",
                    "release": "DR20",
                },
                timeout_s=min(self.vetting_timeout_s, 25.0),
            ),
            _run_simbad(),
            _run_vsx(),
            self._fetch_json_with_timeout(
                client,
                "skybot",
                "ssp.imcce.fr",
                SKYBOT_CONE_ENDPOINT,
                candidate_id=cid,
                params={
                    "-ep": _jyear_to_skybot_iso(candidate.epoch_jyear),
                    "-ra": f"{ra:.6f}",
                    "-dec": f"{dec:.6f}",
                    "-rs": f"{self.skybot_radius_arcsec:.2f}",
                    "-mime": "json",
                    "-output": "basic",
                },
                timeout_s=self.vetting_timeout_s,
            ),
        )

        # 1. eROSITA-DE DR2 (NOT_RUN outside Western Galactic hemisphere 180 < l < 360).
        erosita_matches: list[dict[str, Any]] = []
        if ero_payload is not None:
            query_sha = query_sha or ero_payload.query_sha256
            sub_statuses["erosita_de_dr2"] = ero_payload.status
            warnings.extend(ero_payload.warnings)
            erosita_matches = list(ero_payload.records)
        else:
            sub_statuses["erosita_de_dr2"] = "NOT_RUN"

        # 2. 5XMM-DR15 (disabled by default while upstream XSA TAP is unavailable).
        xmm_matches: list[dict[str, Any]] = []
        if xmm_payload is not None:
            query_sha = query_sha or xmm_payload.query_sha256
            sub_statuses["5xmm_dr15"] = xmm_payload.status
            warnings.extend(xmm_payload.warnings)
            xmm_matches = list(xmm_payload.records)
        else:
            sub_statuses["5xmm_dr15"] = "NOT_RUN"

        # 3. SDSS-V DR20 Valis.
        query_sha = query_sha or valis_payload.query_sha256
        valis_matches = _extract_list_rows(valis_payload, "results", "targets", "data", "rows")
        valis_status = valis_payload.status
        if len(valis_matches) >= self.maxrec:
            valis_status = FetchStatus.TRUNCATED_ABORT
            warnings.append(f"sdss5_dr20_valis_truncated:row_count={len(valis_matches)}")
        elif valis_status == FetchStatus.OK and not valis_matches:
            valis_status = FetchStatus.EMPTY_VERIFIED
        sub_statuses["sdss5_dr20_valis"] = valis_status
        warnings.extend(valis_payload.warnings)

        # 4. SIMBAD.
        query_sha = query_sha or simbad_payload.query_sha256
        sub_statuses["simbad"] = simbad_payload.status
        warnings.extend(simbad_payload.warnings)
        simbad_matches = list(simbad_payload.records)
        simbad_main_id = (
            str(simbad_matches[0].get("main_id", "")).strip() or None if simbad_matches else None
        )
        simbad_otypes = sorted(
            {
                str(r.get("otype") or r.get("otype_txt") or "").strip()
                for r in simbad_matches
                if r.get("otype") or r.get("otype_txt")
            }
        )

        # 5. VSX (disabled by default while upstream VizieR TAP is unavailable).
        vsx_matches: list[dict[str, Any]] = []
        if vsx_payload is not None:
            sub_statuses["vsx"] = vsx_payload.status
            warnings.extend(vsx_payload.warnings)
            vsx_matches = list(vsx_payload.records)
        else:
            sub_statuses["vsx"] = "NOT_RUN"

        # 6. SkyBoT (explicitly distance-filtered to skybot_radius_arcsec).
        raw_skybot = _extract_list_rows(skybot_payload, "data", "objects", "results")
        skybot_status = skybot_payload.status
        if len(raw_skybot) >= self.maxrec:
            skybot_status = FetchStatus.TRUNCATED_ABORT
            warnings.append(f"skybot_truncated:row_count={len(raw_skybot)}")
            skybot_matches = []
        else:
            skybot_matches = filter_skybot_by_radius(
                raw_skybot, max_radius_arcsec=self.skybot_radius_arcsec
            )
            if skybot_status == FetchStatus.OK and not skybot_matches:
                skybot_status = FetchStatus.EMPTY_VERIFIED
        sub_statuses["skybot"] = skybot_status
        warnings.extend(skybot_payload.warnings)

        # 7. SIMBAD bibcode links (when SIMBAD matched) and NASA ADS concurrently.
        ads_key = (
            load_env_secret("ADS_API_KEY", env_path=self.env_path)
            if self.env_path is not None
            else None
        )
        ads_query = build_ads_query(candidate, simbad_main_id=simbad_main_id)

        async def _run_simbad_bibcodes() -> SurveyPayload | None:
            if not simbad_matches:
                return None
            return await _query_simbad_tap(
                "simbad_bibcodes",
                build_simbad_bibcodes_adql(
                    ra,
                    dec,
                    radius_arcsec=self.catalog_radius_arcsec,
                    top=min(50, max(1, self.maxrec - 1)),
                ),
            )

        async def _run_ads() -> SurveyPayload | None:
            if not ads_key:
                return None
            return await self._fetch_json_with_timeout(
                client,
                "nasa_ads",
                "api.adsabs.harvard.edu",
                NASA_ADS_SEARCH_ENDPOINT,
                candidate_id=cid,
                params={
                    "q": ads_query,
                    "fl": "bibcode,title,abstract,year,pub,first_author",
                    "rows": str(self.ads_rows),
                    "sort": "date desc",
                },
                headers={"Authorization": f"Bearer {ads_key}"},
            )

        simbad_bib_payload, ads_payload = await asyncio.gather(
            _run_simbad_bibcodes(),
            _run_ads(),
        )

        simbad_bibcodes: list[str] = []
        simbad_references: list[dict[str, Any]] = []
        simbad_bib_status: FetchStatus | str = "NOT_RUN"
        if simbad_bib_payload is not None:
            simbad_bib_status = simbad_bib_payload.status
            warnings.extend(simbad_bib_payload.warnings)
            seen_simbad_bib: set[str] = set()
            for row in simbad_bib_payload.records:
                bib = str(row.get("bibcode") or "").strip()
                if not bib or bib in seen_simbad_bib:
                    continue
                seen_simbad_bib.add(bib)
                simbad_bibcodes.append(bib)
                simbad_references.append(
                    {
                        "bibcode": bib,
                        "main_id": str(row.get("main_id") or "").strip() or None,
                        "title": str(row.get("title") or "").strip(),
                    }
                )
            if simbad_bib_status == FetchStatus.OK and not simbad_bibcodes:
                simbad_bib_status = FetchStatus.EMPTY_VERIFIED

        ads_bibcodes: list[str] = []
        ads_abstracts: list[dict[str, Any]] = []
        ads_num_found: int | None = None
        if ads_payload is None:
            sub_statuses["ads"] = FetchStatus.TIMEOUT_UNVERIFIED
            warnings.append("ads_api_key_missing")
        else:
            docs = _extract_list_rows(ads_payload, "response", "docs")
            ads_num_found = _extract_ads_num_found(ads_payload)
            ads_status = ads_payload.status
            ads_truncated = (ads_num_found is not None and ads_num_found > len(docs)) or len(
                docs
            ) >= self.ads_rows
            if ads_truncated:
                ads_status = FetchStatus.TRUNCATED_ABORT
                warnings.append(
                    f"ads_truncated:returned={len(docs)},num_found={ads_num_found},"
                    f"ads_rows={self.ads_rows}"
                )
            elif ads_status == FetchStatus.OK and not docs:
                ads_status = FetchStatus.EMPTY_VERIFIED
            sub_statuses["ads"] = ads_status
            warnings.extend(ads_payload.warnings)
            for doc in docs:
                bibcode = str(doc.get("bibcode", "")).strip()
                if not bibcode:
                    continue
                raw_title = doc.get("title")
                title = (
                    str(raw_title[0])
                    if isinstance(raw_title, list) and raw_title
                    else str(raw_title or "")
                )
                ads_bibcodes.append(bibcode)
                ads_abstracts.append(
                    {
                        "bibcode": bibcode,
                        "year": doc.get("year"),
                        "title": title,
                        "first_author": doc.get("first_author"),
                        "abstract": str(doc.get("abstract") or ""),
                    }
                )

        # Record explicit per-archive warning for every unverified sub-archive.
        for arch_name, arch_status in sub_statuses.items():
            if arch_status in (FetchStatus.TIMEOUT_UNVERIFIED, FetchStatus.CLIENT_ERROR):
                warnings.append(f"vetting_sub_archive_unverified:{arch_name}")

        all_bibcodes = sorted(set(ads_bibcodes) | set(simbad_bibcodes))
        total_matches = (
            len(erosita_matches)
            + len(xmm_matches)
            + len(valis_matches)
            + len(simbad_matches)
            + len(vsx_matches)
            + len(skybot_matches)
            + len(ads_bibcodes)
            + len(simbad_bibcodes)
        )
        final_status = _aggregate_vetting_status(sub_statuses, total_matches)

        summary_record: dict[str, Any] = {
            "erosita_de_dr2": {
                "covered": erosita_covered,
                "status": str(sub_statuses["erosita_de_dr2"]),
                "match_count": len(erosita_matches),
                "matches": erosita_matches,
            },
            "5xmm_dr15": {
                "status": str(sub_statuses["5xmm_dr15"]),
                "match_count": len(xmm_matches),
                "matches": xmm_matches,
            },
            "sdss5_dr20_valis": {
                "status": str(sub_statuses["sdss5_dr20_valis"]),
                "match_count": len(valis_matches),
                "matches": valis_matches,
            },
            "simbad": {
                "status": str(sub_statuses["simbad"]),
                "main_id": simbad_main_id,
                "otypes": simbad_otypes,
                "match_count": len(simbad_matches),
                "matches": simbad_matches,
                "bibcodes_status": str(simbad_bib_status),
                "bibcodes": simbad_bibcodes,
                "references": simbad_references,
            },
            "vsx": {
                "status": str(sub_statuses["vsx"]),
                "match_count": len(vsx_matches),
                "matches": vsx_matches,
            },
            "skybot": {
                "status": str(sub_statuses["skybot"]),
                "match_count": len(skybot_matches),
                "matches": skybot_matches,
            },
            "ads": {
                "status": str(sub_statuses["ads"]),
                "query": ads_query,
                "num_found": ads_num_found,
                "bibcodes": ads_bibcodes,
                "abstracts": ads_abstracts,
                "match_count": len(ads_bibcodes),
            },
            "sub_statuses": {k: str(v) for k, v in sub_statuses.items()},
            "xray_detected": bool(erosita_matches or xmm_matches),
            "simbad_main_id": simbad_main_id,
            "simbad_otypes": simbad_otypes,
            "simbad_bibcodes": simbad_bibcodes,
            "is_vsx_variable": bool(vsx_matches),
            "skybot_solar_system_hit": bool(skybot_matches),
            "ads_bibcodes": ads_bibcodes,
            "all_bibcodes": all_bibcodes,
        }

        return SurveyPayload(
            survey_name=self.name,
            candidate_id=cid,
            status=final_status,
            row_count=total_matches,
            maxrec=self.maxrec,
            query_sha256=query_sha,
            records=[summary_record],
            warnings=warnings,
        )
