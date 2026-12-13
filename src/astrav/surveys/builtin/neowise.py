"""Built-in IRSA AllWISE, NEOWISE-R 10.6-yr, and CatWISE2020 co-motion SurveyPlugin."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import CandidateRecord, FetchStatus, SurveyPayload
from astrav.surveys.client import SurveyClient

NEOWISE_TAP_ENDPOINT = "https://irsa.ipac.caltech.edu/TAP/sync"
IRSA_GATOR_ENDPOINT = "https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query"
ALLWISE_TABLE = "allwise_p3as_psd"
NEOWISE_TABLE = "neowiser_p1bs_psd"
CATWISE_TABLE = "catwise_2020"
COMOTION_MAX_W1_W2_MAG = 13.5
COMOTION_MIN_PM_MAS_YR = 100.0
DAYS_PER_JULIAN_YEAR = 365.25

ALLWISE_SELCOLS = (
    "designation,ra,dec,w1mpro,w1sigmpro,w2mpro,w2sigmpro,w3mpro,w3sigmpro,"
    "w4mpro,w4sigmpro,w4rchi2,w4snr,w4sky,w4sigsk,cc_flags,ext_flg,var_flg,ph_qual,moon_lev,"
    "j_m_2mass,j_msig_2mass,h_m_2mass,h_msig_2mass,k_m_2mass,k_msig_2mass"
)
W4_CIRRUS_SELCOLS = "designation,ra,dec,w4sky,w4sigsk,w4mpro"
NEOWISE_SELCOLS = (
    "mjd,ra,dec,w1mpro,w1sigmpro,w2mpro,w2sigmpro,cc_flags,qual_frame,qi_fact,saa_sep,moon_masked"
)
CATWISE_SELCOLS = "source_name,ra,dec,ra_pm,dec_pm,pmra,pmdec,sigpmra,sigpmdec,w1mpro_pm,w2mpro_pm"


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _merge_status(statuses: Sequence[FetchStatus]) -> FetchStatus:
    for severe in (
        FetchStatus.TRUNCATED_ABORT,
        FetchStatus.TIMEOUT_UNVERIFIED,
        FetchStatus.CLIENT_ERROR,
    ):
        if any(s == severe for s in statuses):
            return severe
    if any(s == FetchStatus.OK for s in statuses):
        return FetchStatus.OK
    return FetchStatus.EMPTY_VERIFIED


def compute_band_variability(
    mjds: Sequence[float],
    mags: Sequence[float],
    errs: Sequence[float],
) -> dict[str, float | None]:
    """Compute weighted mean, reduced chi-squared, and linear slope (mag/yr) for one band."""
    pts = [
        (t, m, e)
        for t, m, e in zip(mjds, mags, errs, strict=True)
        if math.isfinite(t) and math.isfinite(m) and math.isfinite(e) and e > 0.0
    ]
    n = len(pts)
    if n == 0:
        return {
            "weighted_mean_mag": None,
            "reduced_chi2": None,
            "slope_mag_yr": None,
            "slope_err_mag_yr": None,
        }

    t_arr = np.array([p[0] for p in pts], dtype=np.float64)
    m_arr = np.array([p[1] for p in pts], dtype=np.float64)
    e_arr = np.array([p[2] for p in pts], dtype=np.float64)
    w = 1.0 / (e_arr * e_arr)
    w_sum = float(np.sum(w))
    mu = float(np.sum(w * m_arr) / w_sum)

    if n < 2:
        return {
            "weighted_mean_mag": mu,
            "reduced_chi2": None,
            "slope_mag_yr": None,
            "slope_err_mag_yr": None,
        }

    chi2 = float(np.sum(((m_arr - mu) / e_arr) ** 2))
    reduced_chi2 = chi2 / float(n - 1)

    t_yr = (t_arr - float(np.mean(t_arr))) / DAYS_PER_JULIAN_YEAR
    s_x = float(np.sum(w * t_yr))
    s_xx = float(np.sum(w * t_yr * t_yr))
    s_y = float(np.sum(w * m_arr))
    s_xy = float(np.sum(w * t_yr * m_arr))
    denom = w_sum * s_xx - s_x * s_x

    slope: float | None = None
    slope_err: float | None = None
    if denom > 1e-18:
        slope = float((w_sum * s_xy - s_x * s_y) / denom)
        slope_err = float(math.sqrt(max(0.0, w_sum / denom)))

    return {
        "weighted_mean_mag": mu,
        "reduced_chi2": reduced_chi2,
        "slope_mag_yr": slope,
        "slope_err_mag_yr": slope_err,
    }


def compute_stetson_j(
    w1_mags: Sequence[float],
    w1_errs: Sequence[float],
    w2_mags: Sequence[float],
    w2_errs: Sequence[float],
) -> float | None:
    """Compute the Stetson J correlated variability index across simultaneous W1/W2 epochs."""
    paired = [
        (m1, e1, m2, e2)
        for m1, e1, m2, e2 in zip(w1_mags, w1_errs, w2_mags, w2_errs, strict=True)
        if (
            math.isfinite(m1)
            and math.isfinite(e1)
            and e1 > 0.0
            and math.isfinite(m2)
            and math.isfinite(e2)
            and e2 > 0.0
        )
    ]
    n = len(paired)
    if n < 2:
        return None

    m1_arr = np.array([p[0] for p in paired], dtype=np.float64)
    e1_arr = np.array([p[1] for p in paired], dtype=np.float64)
    m2_arr = np.array([p[2] for p in paired], dtype=np.float64)
    e2_arr = np.array([p[3] for p in paired], dtype=np.float64)

    w1 = 1.0 / (e1_arr * e1_arr)
    w2 = 1.0 / (e2_arr * e2_arr)
    mu1 = float(np.sum(w1 * m1_arr) / np.sum(w1))
    mu2 = float(np.sum(w2 * m2_arr) / np.sum(w2))

    scale = math.sqrt(float(n) / float(n - 1))
    d1 = scale * (m1_arr - mu1) / e1_arr
    d2 = scale * (m2_arr - mu2) / e2_arr
    prod = d1 * d2
    return float(np.mean(np.sign(prod) * np.sqrt(np.abs(prod))))


def compute_w4_cirrus_variance(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute W4 2-arcmin spatial sky background variance as a Galactic cirrus diagnostic."""
    sky_vals: list[float] = []
    for row in records:
        val = _finite_float(row.get("w4sky"))
        if val is not None:
            sky_vals.append(val)
    if not sky_vals:
        return {
            "variance": None,
            "std": None,
            "median_sky": None,
            "source_count": len(records),
        }
    arr = np.array(sky_vals, dtype=np.float64)
    var = float(np.var(arr, ddof=1)) if len(arr) >= 2 else 0.0
    return {
        "variance": var,
        "std": float(math.sqrt(max(0.0, var))),
        "median_sky": float(np.median(arr)),
        "source_count": len(sky_vals),
    }


def compute_neowise_lightcurve_stats(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute cleaned 10.6-yr NEOWISE W1/W2 reduced chi2, linear slopes, and Stetson J."""
    mjds_w1: list[float] = []
    w1_m: list[float] = []
    w1_e: list[float] = []

    mjds_w2: list[float] = []
    w2_m: list[float] = []
    w2_e: list[float] = []

    pair_w1_m: list[float] = []
    pair_w1_e: list[float] = []
    pair_w2_m: list[float] = []
    pair_w2_e: list[float] = []

    clean_epochs = 0
    all_mjds: list[float] = []

    for row in records:
        qual = _finite_float(row.get("qual_frame"))
        if qual is not None and qual <= 0.0:
            continue
        mjd = _finite_float(row.get("mjd"))
        if mjd is None:
            continue
        m1 = _finite_float(row.get("w1mpro"))
        e1 = _finite_float(row.get("w1sigmpro"))
        m2 = _finite_float(row.get("w2mpro"))
        e2 = _finite_float(row.get("w2sigmpro"))

        valid_w1 = m1 is not None and e1 is not None and e1 > 0.0
        valid_w2 = m2 is not None and e2 is not None and e2 > 0.0
        if not (valid_w1 or valid_w2):
            continue

        clean_epochs += 1
        all_mjds.append(mjd)
        if valid_w1 and m1 is not None and e1 is not None:
            mjds_w1.append(mjd)
            w1_m.append(m1)
            w1_e.append(e1)
        if valid_w2 and m2 is not None and e2 is not None:
            mjds_w2.append(mjd)
            w2_m.append(m2)
            w2_e.append(e2)
        if (
            valid_w1
            and valid_w2
            and m1 is not None
            and e1 is not None
            and m2 is not None
            and e2 is not None
        ):
            pair_w1_m.append(m1)
            pair_w1_e.append(e1)
            pair_w2_m.append(m2)
            pair_w2_e.append(e2)

    w1_stats = compute_band_variability(mjds_w1, w1_m, w1_e)
    w2_stats = compute_band_variability(mjds_w2, w2_m, w2_e)
    stetson_j = compute_stetson_j(pair_w1_m, pair_w1_e, pair_w2_m, pair_w2_e)
    baseline_years = (
        float((max(all_mjds) - min(all_mjds)) / DAYS_PER_JULIAN_YEAR) if len(all_mjds) >= 2 else 0.0
    )

    return {
        "n_epochs_raw": len(records),
        "n_epochs_clean": clean_epochs,
        "baseline_years": round(baseline_years, 4),
        "w1_weighted_mean_mag": w1_stats["weighted_mean_mag"],
        "w2_weighted_mean_mag": w2_stats["weighted_mean_mag"],
        "w1_reduced_chi2": w1_stats["reduced_chi2"],
        "w2_reduced_chi2": w2_stats["reduced_chi2"],
        "w1_slope_mag_yr": w1_stats["slope_mag_yr"],
        "w1_slope_err_mag_yr": w1_stats["slope_err_mag_yr"],
        "w2_slope_mag_yr": w2_stats["slope_mag_yr"],
        "w2_slope_err_mag_yr": w2_stats["slope_err_mag_yr"],
        "stetson_j_w1_w2": stetson_j,
    }


def compute_neowise_centroid_pm(
    records: Sequence[dict[str, Any]],
    *,
    ref_dec_deg: float,
) -> tuple[float | None, float | None]:
    """Estimate linear NEOWISE centroid proper motion ``(pmra_mas_yr, pmdec_mas_yr)``."""
    pts: list[tuple[float, float, float]] = []
    for row in records:
        qual = _finite_float(row.get("qual_frame"))
        if qual is not None and qual <= 0.0:
            continue
        mjd = _finite_float(row.get("mjd"))
        ra = _finite_float(row.get("ra"))
        dec = _finite_float(row.get("dec"))
        if mjd is not None and ra is not None and dec is not None:
            pts.append((mjd, ra, dec))
    if len(pts) < 4:
        return None, None

    t_yr = np.array([p[0] for p in pts], dtype=np.float64)
    t_yr = (t_yr - float(np.mean(t_yr))) / DAYS_PER_JULIAN_YEAR
    if float(np.ptp(t_yr)) < 1.0:
        return None, None

    ra_arr = np.array([p[1] for p in pts], dtype=np.float64)
    dec_arr = np.array([p[2] for p in pts], dtype=np.float64)
    ra_ref = ra_arr[0]
    dra_deg = ((ra_arr - ra_ref + 180.0) % 360.0) - 180.0
    cos_dec = math.cos(math.radians(ref_dec_deg))

    denom = float(np.sum(t_yr * t_yr))
    if denom <= 1e-12:
        return None, None
    dra_slope_deg_yr = float(np.sum(t_yr * (dra_deg - float(np.mean(dra_deg)))) / denom)
    ddec_slope_deg_yr = float(np.sum(t_yr * (dec_arr - float(np.mean(dec_arr)))) / denom)
    pmra_mas_yr = dra_slope_deg_yr * cos_dec * 3.6e6
    pmdec_mas_yr = ddec_slope_deg_yr * 3.6e6
    return pmra_mas_yr, pmdec_mas_yr


def evaluate_comotion_gate(
    w1_mag: float | None,
    w2_mag: float | None,
    pmra_mas_yr: float | None,
    pmdec_mas_yr: float | None,
) -> tuple[bool, float | None, str]:
    """Strictly gate CatWISE2020/NEOWISE co-motion to W1, W2 <= 13.5 and PM >= 100 mas/yr."""
    pm_total = (
        math.hypot(pmra_mas_yr, pmdec_mas_yr)
        if pmra_mas_yr is not None and pmdec_mas_yr is not None
        else None
    )
    if w1_mag is None or w2_mag is None:
        return False, pm_total, "missing_w1_or_w2_photometry"
    if w1_mag > COMOTION_MAX_W1_W2_MAG or w2_mag > COMOTION_MAX_W1_W2_MAG:
        return False, pm_total, "w1_or_w2_fainter_than_13.5"
    if pm_total is None:
        return False, None, "missing_gaia_proper_motion"
    if pm_total < COMOTION_MIN_PM_MAS_YR:
        return False, pm_total, "proper_motion_below_100_mas_yr"
    return True, pm_total, "passed"


class NeowiseSurveyPlugin:
    """IRSA AllWISE + W4 cirrus + NEOWISE-R 10.6-yr + gated CatWISE2020 co-motion plugin."""

    name: str = "neowise"
    host: str = "irsa.ipac.caltech.edu"

    def __init__(
        self,
        *,
        radius_arcsec: float = 3.0,
        cirrus_radius_arcsec: float = 120.0,
        maxrec: int = 10000,
        use_gator: bool = True,
        gator_timeout_s: float = 60.0,
    ) -> None:
        self.radius_arcsec = radius_arcsec
        self.cirrus_radius_arcsec = cirrus_radius_arcsec
        self.maxrec = maxrec
        self.use_gator = use_gator
        self.gator_timeout_s = gator_timeout_s

    def build_gator_params(
        self,
        candidate: CandidateRecord,
        *,
        catalog: str,
        radius_arcsec: float,
        selcols: str,
    ) -> dict[str, str]:
        """Build fast IRSA Gator cone query parameters returning VOTable XML (outfmt=3)."""
        return {
            "catalog": catalog,
            "spatial": "cone",
            "objstr": f"{candidate.ra_deg:.6f} {candidate.dec_deg:.6f}",
            "radius": f"{radius_arcsec:.2f}",
            "radunits": "arcsec",
            "selcols": selcols,
            "outfmt": "3",
        }

    def build_allwise_adql(self, candidate: CandidateRecord) -> str:
        """Build AllWISE photometry and contamination/quality flag ADQL query."""
        radius_deg = self.radius_arcsec / 3600.0
        return (
            "SELECT designation, ra, dec, "
            "w1mpro, w1sigmpro, w2mpro, w2sigmpro, w3mpro, w3sigmpro, w4mpro, w4sigmpro, "
            "w4rchi2, w4snr, w4sky, w4sigsk, cc_flags, ext_flg, var_flg, ph_qual, moon_lev, "
            "j_m_2mass, j_msig_2mass, h_m_2mass, h_msig_2mass, k_m_2mass, k_msig_2mass "
            f"FROM {ALLWISE_TABLE} "
            "WHERE CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {candidate.ra_deg:.6f}, {candidate.dec_deg:.6f}, "
            f"{radius_deg:.6f})) = 1"
        )

    def build_w4_cirrus_adql(self, candidate: CandidateRecord) -> str:
        """Build AllWISE 2-arcmin cone query for W4 cirrus sky background variance."""
        radius_deg = self.cirrus_radius_arcsec / 3600.0
        return (
            "SELECT designation, ra, dec, w4sky, w4sigsk, w4mpro "
            f"FROM {ALLWISE_TABLE} "
            "WHERE CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {candidate.ra_deg:.6f}, {candidate.dec_deg:.6f}, "
            f"{radius_deg:.6f})) = 1"
        )

    def build_neowise_adql(self, candidate: CandidateRecord) -> str:
        """Build NEOWISE-R 10.6-yr single-exposure light curve ADQL query."""
        radius_deg = self.radius_arcsec / 3600.0
        return (
            "SELECT mjd, ra, dec, w1mpro, w1sigmpro, w2mpro, w2sigmpro, "
            "cc_flags, qual_frame, qi_fact, saa_sep, moon_masked "
            f"FROM {NEOWISE_TABLE} "
            "WHERE CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {candidate.ra_deg:.6f}, {candidate.dec_deg:.6f}, "
            f"{radius_deg:.6f})) = 1"
        )

    def build_catwise_adql(self, candidate: CandidateRecord) -> str:
        """Build CatWISE2020 proper-motion ADQL query for bright high-PM co-motion checks."""
        radius_deg = self.radius_arcsec / 3600.0
        return (
            "SELECT source_name, ra, dec, ra_pm, dec_pm, pmra, pmdec, sigpmra, sigpmdec, "
            "w1mpro_pm, w2mpro_pm "
            f"FROM {CATWISE_TABLE} "
            "WHERE CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {candidate.ra_deg:.6f}, {candidate.dec_deg:.6f}, "
            f"{radius_deg:.6f})) = 1"
        )

    async def _query_irsa(
        self,
        client: SurveyClientProtocol,
        survey_name: str,
        *,
        candidate: CandidateRecord,
        catalog: str,
        radius_arcsec: float,
        selcols: str,
        adql: str,
    ) -> SurveyPayload:
        if self.use_gator and isinstance(client, SurveyClient):
            return await client.query_gator(
                survey_name,
                self.host,
                IRSA_GATOR_ENDPOINT,
                self.build_gator_params(
                    candidate,
                    catalog=catalog,
                    radius_arcsec=radius_arcsec,
                    selcols=selcols,
                ),
                candidate_id=candidate.candidate_id,
                maxrec=self.maxrec,
                timeout_s=self.gator_timeout_s,
            )
        return await client.query_tap(
            survey_name,
            self.host,
            NEOWISE_TAP_ENDPOINT,
            adql,
            candidate_id=candidate.candidate_id,
            maxrec=self.maxrec,
        )

    async def fetch(
        self,
        candidate: CandidateRecord,
        client: SurveyClientProtocol,
    ) -> SurveyPayload:
        """Fetch AllWISE, W4 cirrus, and NEOWISE-R concurrently plus gated CatWISE2020."""
        allwise_payload, cirrus_payload, neo_payload = await asyncio.gather(
            self._query_irsa(
                client,
                f"{self.name}_allwise",
                candidate=candidate,
                catalog=ALLWISE_TABLE,
                radius_arcsec=self.radius_arcsec,
                selcols=ALLWISE_SELCOLS,
                adql=self.build_allwise_adql(candidate),
            ),
            self._query_irsa(
                client,
                f"{self.name}_w4_cirrus",
                candidate=candidate,
                catalog=ALLWISE_TABLE,
                radius_arcsec=self.cirrus_radius_arcsec,
                selcols=W4_CIRRUS_SELCOLS,
                adql=self.build_w4_cirrus_adql(candidate),
            ),
            self._query_irsa(
                client,
                f"{self.name}_lightcurve",
                candidate=candidate,
                catalog=NEOWISE_TABLE,
                radius_arcsec=self.radius_arcsec,
                selcols=NEOWISE_SELCOLS,
                adql=self.build_neowise_adql(candidate),
            ),
        )

        statuses = [allwise_payload.status, cirrus_payload.status, neo_payload.status]
        warnings = [
            *allwise_payload.warnings,
            *cirrus_payload.warnings,
            *neo_payload.warnings,
        ]

        allwise_primary = dict(allwise_payload.records[0]) if allwise_payload.records else None
        cirrus_stats = compute_w4_cirrus_variance(cirrus_payload.records)
        cirrus_stats["status"] = str(cirrus_payload.status)

        if neo_payload.status == FetchStatus.TRUNCATED_ABORT:
            lc_stats: dict[str, Any] = {
                "n_epochs_raw": len(neo_payload.records),
                "n_epochs_clean": 0,
                "baseline_years": None,
                "w1_weighted_mean_mag": None,
                "w2_weighted_mean_mag": None,
                "w1_reduced_chi2": None,
                "w2_reduced_chi2": None,
                "w1_slope_mag_yr": None,
                "w1_slope_err_mag_yr": None,
                "w2_slope_mag_yr": None,
                "w2_slope_err_mag_yr": None,
                "stetson_j_w1_w2": None,
                "status": str(neo_payload.status),
            }
        else:
            lc_stats = compute_neowise_lightcurve_stats(neo_payload.records)
            lc_stats["status"] = str(neo_payload.status)

        w1_mag = (
            (_finite_float(allwise_primary.get("w1mpro")) if allwise_primary else None)
            or lc_stats["w1_weighted_mean_mag"]
            or _finite_float(candidate.metadata.get("w1mpro"))
        )
        w2_mag = (
            (_finite_float(allwise_primary.get("w2mpro")) if allwise_primary else None)
            or lc_stats["w2_weighted_mean_mag"]
            or _finite_float(candidate.metadata.get("w2mpro"))
        )

        gate_passed, pm_total, skip_reason = evaluate_comotion_gate(
            w1_mag, w2_mag, candidate.pmra_mas_yr, candidate.pmdec_mas_yr
        )

        comotion: dict[str, Any] = {
            "gate_passed": gate_passed,
            "skip_reason": None if gate_passed else skip_reason,
            "gaia_pm_total_mas_yr": pm_total,
            "w1_mag": w1_mag,
            "w2_mag": w2_mag,
            "catwise_pmra_mas_yr": None,
            "catwise_pmdec_mas_yr": None,
            "catwise_sigpmra_mas_yr": None,
            "catwise_sigpmdec_mas_yr": None,
            "neowise_pmra_mas_yr": None,
            "neowise_pmdec_mas_yr": None,
            "comotion_chi2": None,
            "comotion_consistent": None,
            "catwise_status": "SKIPPED_GATE",
        }

        if gate_passed:
            cat_payload = await self._query_irsa(
                client,
                f"{self.name}_catwise2020",
                candidate=candidate,
                catalog=CATWISE_TABLE,
                radius_arcsec=self.radius_arcsec,
                selcols=CATWISE_SELCOLS,
                adql=self.build_catwise_adql(candidate),
            )
            statuses.append(cat_payload.status)
            warnings.extend(cat_payload.warnings)
            comotion["catwise_status"] = str(cat_payload.status)

            neo_pmra, neo_pmdec = compute_neowise_centroid_pm(
                neo_payload.records, ref_dec_deg=candidate.dec_deg
            )
            comotion["neowise_pmra_mas_yr"] = neo_pmra
            comotion["neowise_pmdec_mas_yr"] = neo_pmdec

            if cat_payload.records:
                cat_row = cat_payload.records[0]
                # IRSA CatWISE2020 pmra/pmdec are in arcsec/yr; convert to mas/yr when < 20.
                raw_pmra = _finite_float(cat_row.get("pmra"))
                raw_pmdec = _finite_float(cat_row.get("pmdec"))
                raw_sigra = _finite_float(cat_row.get("sigpmra"))
                raw_sigdec = _finite_float(cat_row.get("sigpmdec"))
                scale = (
                    1000.0
                    if (
                        raw_pmra is not None
                        and raw_pmdec is not None
                        and math.hypot(raw_pmra, raw_pmdec) < 20.0
                    )
                    else 1.0
                )
                c_pmra = raw_pmra * scale if raw_pmra is not None else None
                c_pmdec = raw_pmdec * scale if raw_pmdec is not None else None
                c_sigra = raw_sigra * scale if raw_sigra is not None else None
                c_sigdec = raw_sigdec * scale if raw_sigdec is not None else None

                comotion["catwise_pmra_mas_yr"] = c_pmra
                comotion["catwise_pmdec_mas_yr"] = c_pmdec
                comotion["catwise_sigpmra_mas_yr"] = c_sigra
                comotion["catwise_sigpmdec_mas_yr"] = c_sigdec

                if (
                    c_pmra is not None
                    and c_pmdec is not None
                    and candidate.pmra_mas_yr is not None
                    and candidate.pmdec_mas_yr is not None
                ):
                    sig_ra = max(c_sigra or 15.0, 5.0)
                    sig_dec = max(c_sigdec or 15.0, 5.0)
                    chi2 = ((c_pmra - candidate.pmra_mas_yr) / sig_ra) ** 2 + (
                        (c_pmdec - candidate.pmdec_mas_yr) / sig_dec
                    ) ** 2
                    comotion["comotion_chi2"] = float(chi2)
                    comotion["comotion_consistent"] = bool(chi2 <= 13.82)

        final_status = _merge_status(statuses)
        summary_record: dict[str, Any] = {
            "allwise": allwise_primary,
            "allwise_status": str(allwise_payload.status),
            "w4_cirrus_2arcmin": cirrus_stats,
            "lightcurve_stats": lc_stats,
            "comotion": comotion,
            "w1mpro": w1_mag,
            "w2mpro": w2_mag,
            "w3mpro": _finite_float(allwise_primary.get("w3mpro")) if allwise_primary else None,
            "w4mpro": _finite_float(allwise_primary.get("w4mpro")) if allwise_primary else None,
            "j_m_2mass": (
                _finite_float(allwise_primary.get("j_m_2mass")) if allwise_primary else None
            ),
            "h_m_2mass": (
                _finite_float(allwise_primary.get("h_m_2mass")) if allwise_primary else None
            ),
            "k_m_2mass": (
                _finite_float(allwise_primary.get("k_m_2mass")) if allwise_primary else None
            ),
            "cc_flags": allwise_primary.get("cc_flags") if allwise_primary else None,
            "ext_flg": allwise_primary.get("ext_flg") if allwise_primary else None,
            "var_flg": allwise_primary.get("var_flg") if allwise_primary else None,
            "ph_qual": allwise_primary.get("ph_qual") if allwise_primary else None,
            "moon_lev": allwise_primary.get("moon_lev") if allwise_primary else None,
            "w4_cirrus_2arcmin_variance": cirrus_stats["variance"],
            "w1_reduced_chi2": lc_stats["w1_reduced_chi2"],
            "w2_reduced_chi2": lc_stats["w2_reduced_chi2"],
            "w1_slope_mag_yr": lc_stats["w1_slope_mag_yr"],
            "w2_slope_mag_yr": lc_stats["w2_slope_mag_yr"],
            "stetson_j_w1_w2": lc_stats["stetson_j_w1_w2"],
            "comotion_gate_passed": gate_passed,
        }

        records = (
            [summary_record]
            if final_status == FetchStatus.OK or allwise_primary or neo_payload.records
            else []
        )
        return SurveyPayload(
            survey_name=self.name,
            candidate_id=candidate.candidate_id,
            status=final_status,
            row_count=len(records),
            maxrec=self.maxrec,
            query_sha256=neo_payload.query_sha256 or allwise_payload.query_sha256,
            records=records,
            warnings=warnings,
        )
