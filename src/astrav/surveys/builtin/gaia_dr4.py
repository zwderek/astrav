"""Built-in ESA Gaia DR4 plugin with auth, indexed lookups, TAP_UPLOAD, NSS, and OBMT guard."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import Any
from xml.sax.saxutils import escape

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import CandidateRecord, FetchStatus, SurveyPayload
from astrav.surveys.client import SurveyClient
from astrav.surveys.http_archive import load_env_secret

DATAMODEL_GAIA = "GAIA"
DATAMODEL_STANDARD = "STANDARD"
DR3_NEIGHBOURHOOD_TABLE = "gaiadr4.dr3_neighbourhood"
GAIA_DR4_SOURCE_TABLE = "gaiadr4.gaia_source"
GAIA_DR4_NSS_TABLE = "gaiadr4.nss_two_body_orbit"
GAIA_DR4_NSS_ACCEL_TABLE = "gaiadr4.nss_acceleration_astro"
GAIA_DR4_VARI_SUMMARY_TABLE = "gaiadr4.vari_summary"
GAIA_DR4_VARI_EB_TABLE = "gaiadr4.vari_eclipsing_binary"
GAIA_DR4_VARI_ROT_TABLE = "gaiadr4.vari_rotation_modulation"
GAIA_DR3_SOURCE_TABLE = "gaiadr3.gaia_source"
GAIA_DR3_NSS_TABLE = "gaiadr3.nss_two_body_orbit"
GAIA_LOGIN_ENDPOINT = "https://gea.esac.esa.int/tap-server/login"
GAIA_DR4_TAP_ENDPOINT = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_DR4_TAP_ASYNC_ENDPOINT = "https://gea.esac.esa.int/tap-server/tap/async"
OBMT_NS_THRESHOLD = 1e12
MAX_GAIA_CONCURRENT_SLOTS = 3
NEIGHBOR_RADII_ARCSEC: tuple[float, float, float] = (3.0, 10.0, 30.0)


def _parse_finite_float(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int | float):
        num = float(val)
        return num if math.isfinite(num) else None
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return None
        try:
            num = float(text)
        except ValueError:
            return None
        return num if math.isfinite(num) else None
    return None


def _parse_int(val: Any) -> int | None:
    if val in (None, "") or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _angular_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1 = math.radians(ra1), math.radians(dec1)
    r2, d2 = math.radians(ra2), math.radians(dec2)
    sin_d = math.sin((d2 - d1) / 2.0)
    sin_r = math.sin((r2 - r1) / 2.0)
    a = sin_d * sin_d + math.cos(d1) * math.cos(d2) * sin_r * sin_r
    c = 2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))
    return math.degrees(c) * 3600.0


def _merge_fetch_status(primary: FetchStatus, secondary: FetchStatus) -> FetchStatus:
    for severe in (
        FetchStatus.TRUNCATED_ABORT,
        FetchStatus.TIMEOUT_UNVERIFIED,
        FetchStatus.CLIENT_ERROR,
    ):
        if primary == severe or secondary == severe:
            return severe
    if primary == FetchStatus.OK:
        return FetchStatus.OK
    return primary


def _is_direct_dr4_candidate(candidate: CandidateRecord) -> bool:
    catalog = candidate.source_catalog.lower()
    return "dr4" in catalog or candidate.candidate_id.startswith("CTRL_")


def _rank_dr3_matches(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda r: (
            0 if str(r.get("probable_match", "")).lower() in ("true", "1") else 1,
            _parse_finite_float(r.get("angular_distance")) or 999.0,
        ),
    )


def normalize_gaia_dr4_obmt(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Detect and correct the Gaia DR4 OBMT nanosecond bug when median(observation_time) > 1e12."""
    samples: list[float] = []
    for rec in records:
        val = rec.get("observation_time")
        if isinstance(val, list):
            for item in val:
                parsed = _parse_finite_float(item)
                if parsed is not None:
                    samples.append(parsed)
        else:
            parsed = _parse_finite_float(val)
            if parsed is not None:
                samples.append(parsed)

    if not samples or median(samples) <= OBMT_NS_THRESHOLD:
        return [dict(r) for r in records], False

    corrected: list[dict[str, Any]] = []
    for rec in records:
        updated = dict(rec)
        val = updated.get("observation_time")
        if isinstance(val, list):
            new_list: list[Any] = []
            for item in val:
                parsed = _parse_finite_float(item)
                new_list.append((parsed / 1e9) if parsed is not None else item)
            updated["observation_time"] = new_list
            updated["obmt_unit"] = "s_corrected_from_ns"
        else:
            parsed = _parse_finite_float(val)
            if parsed is not None:
                updated["observation_time"] = parsed / 1e9
                updated["obmt_unit"] = "s_corrected_from_ns"
        corrected.append(updated)
    return corrected, True


def compute_bp_rp_excess_factor(record: dict[str, Any]) -> float | None:
    """Return ``phot_bp_rp_excess_factor`` directly or from Gaia DR4 mean fluxes."""
    direct = _parse_finite_float(record.get("phot_bp_rp_excess_factor"))
    if direct is not None:
        return direct
    bp = _parse_finite_float(record.get("phot_bp_mean_flux"))
    rp = _parse_finite_float(record.get("phot_rp_mean_flux"))
    g_flux = _parse_finite_float(record.get("phot_g_mean_flux"))
    if bp is not None and rp is not None and g_flux is not None and g_flux > 0.0:
        return (bp + rp) / g_flux
    return None


def compute_neighbor_ratios(
    target_ra: float,
    target_dec: float,
    target_source_id: int | None,
    target_g_mag: float | None,
    target_g_flux: float | None,
    neighbors: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute 3/10/30 arcsec Gaia neighbor counts and neighbor-to-target G flux ratios."""
    counts = {int(r): 0 for r in NEIGHBOR_RADII_ARCSEC}
    flux_ratios = {int(r): 0.0 for r in NEIGHBOR_RADII_ARCSEC}
    max_radius = max(NEIGHBOR_RADII_ARCSEC)
    nearest_arcsec: float | None = None

    for row in neighbors:
        sid = _parse_int(row.get("source_id"))
        if target_source_id is not None and sid == target_source_id:
            continue

        sep = _parse_finite_float(row.get("sep_arcsec"))
        if sep is None:
            nb_ra = _parse_finite_float(row.get("ra"))
            nb_dec = _parse_finite_float(row.get("dec"))
            if nb_ra is None or nb_dec is None:
                continue
            sep = _angular_sep_arcsec(target_ra, target_dec, nb_ra, nb_dec)

        if target_source_id is None and sep < 0.05:
            continue
        if sep > max_radius:
            continue

        if nearest_arcsec is None or sep < nearest_arcsec:
            nearest_arcsec = sep

        nb_flux = _parse_finite_float(row.get("phot_g_mean_flux"))
        nb_mag = _parse_finite_float(row.get("phot_g_mean_mag"))
        ratio = 0.0
        if nb_flux is not None and target_g_flux is not None and target_g_flux > 0.0:
            ratio = max(0.0, nb_flux / target_g_flux)
        elif nb_mag is not None and target_g_mag is not None:
            ratio = 10.0 ** (-0.4 * (nb_mag - target_g_mag))

        for radius in NEIGHBOR_RADII_ARCSEC:
            if sep <= radius:
                key = int(radius)
                counts[key] += 1
                flux_ratios[key] += ratio

    return {
        "neighbor_count_3arcsec": counts[3],
        "neighbor_count_10arcsec": counts[10],
        "neighbor_count_30arcsec": counts[30],
        "neighbor_flux_ratio_3arcsec": round(flux_ratios[3], 6),
        "neighbor_flux_ratio_10arcsec": round(flux_ratios[10], 6),
        "neighbor_flux_ratio_30arcsec": round(flux_ratios[30], 6),
        "nearest_neighbor_arcsec": round(nearest_arcsec, 4) if nearest_arcsec is not None else None,
    }


def build_dr3_upload_votable(candidates: Sequence[CandidateRecord]) -> str:
    """Serialize candidate IDs and Gaia DR3 source IDs into an IVOA VOTable for ``TAP_UPLOAD``."""
    rows_xml: list[str] = []
    for cand in candidates:
        if cand.gaia_source_id is None:
            continue
        cid = escape(cand.candidate_id)
        rows_xml.append(f"        <TR><TD>{cid}</TD><TD>{cand.gaia_source_id}</TD></TR>")
    body = "\n".join(rows_xml)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">\n'
        '  <RESOURCE type="results">\n'
        '    <TABLE name="dr3_targets">\n'
        '      <FIELD name="candidate_id" datatype="char" arraysize="*"/>\n'
        '      <FIELD name="dr3_source_id" datatype="long"/>\n'
        "      <DATA>\n"
        "        <TABLEDATA>\n"
        f"{body}\n"
        "        </TABLEDATA>\n"
        "      </DATA>\n"
        "    </TABLE>\n"
        "  </RESOURCE>\n"
        "</VOTABLE>\n"
    )


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int | float):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in ("true", "t", "1", "yes")
    return False


def _merge_nss_fields(rec: dict[str, Any], nss_row: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(rec)
    if nss_row:
        out["nss_solution_type"] = nss_row.get("nss_solution_type") or nss_row.get("solution_type")
        out["nss_period_days"] = nss_row.get("nss_period_days") or nss_row.get("period")
        out["nss_eccentricity"] = nss_row.get("nss_eccentricity") or nss_row.get("eccentricity")
        out["nss_significance"] = nss_row.get("nss_significance") or nss_row.get("significance")
        out["nss_semi_major_axis"] = nss_row.get("nss_semi_major_axis") or nss_row.get(
            "semi_major_axis"
        )
    return out


def _merge_nss_accel_fields(
    rec: dict[str, Any],
    nss_accel_row: dict[str, Any] | None,
) -> dict[str, Any]:
    out = dict(rec)
    if nss_accel_row:
        out["nss_accel_solution_type"] = nss_accel_row.get(
            "nss_accel_solution_type"
        ) or nss_accel_row.get("solution_type")
        out["nss_accel_significance"] = _parse_finite_float(
            nss_accel_row.get("nss_accel_significance") or nss_accel_row.get("significance")
        )
        out["nss_accel_ra"] = _parse_finite_float(
            nss_accel_row.get("nss_accel_ra") or nss_accel_row.get("acceleration_ra")
        )
        out["nss_accel_dec"] = _parse_finite_float(
            nss_accel_row.get("nss_accel_dec") or nss_accel_row.get("acceleration_dec")
        )
    return out


def _merge_variability_fields(
    rec: dict[str, Any],
    *,
    vari_summary_row: dict[str, Any] | None = None,
    vari_eb_row: dict[str, Any] | None = None,
    vari_rot_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = dict(rec)
    raw_flag = out.get("phot_variable_flag") or out.get("gaia_phot_variable_flag")
    flag_str = str(raw_flag).strip() if raw_flag not in (None, "") else None
    out["gaia_phot_variable_flag"] = flag_str

    best_cls = out.get("phot_variable_best_class") or out.get("gaia_phot_variable_best_class")
    out["gaia_phot_variable_best_class"] = (
        str(best_cls).strip() if best_cls not in (None, "") else None
    )
    out["gaia_phot_variable_score"] = _parse_finite_float(
        out.get("phot_variable_score")
        if "phot_variable_score" in out
        else out.get("gaia_phot_variable_score")
    )

    has_summary = bool(vari_summary_row)
    out["has_vari_summary"] = has_summary
    if vari_summary_row:
        out["vari_num_selected_g_fov"] = _parse_int(vari_summary_row.get("num_selected_g_fov"))
        out["vari_std_dev_mag_g_fov"] = _parse_finite_float(
            vari_summary_row.get("std_dev_mag_g_fov")
        )
        out["vari_range_mag_g_fov"] = _parse_finite_float(vari_summary_row.get("range_mag_g_fov"))
        out["vari_stetson_mag_g_fov"] = _parse_finite_float(
            vari_summary_row.get("stetson_mag_g_fov")
        )
    else:
        out.setdefault("vari_num_selected_g_fov", None)
        out.setdefault("vari_std_dev_mag_g_fov", None)
        out.setdefault("vari_range_mag_g_fov", None)
        out.setdefault("vari_stetson_mag_g_fov", None)

    in_eb = (
        _parse_bool(vari_summary_row.get("in_vari_eclipsing_binary")) if vari_summary_row else False
    )
    has_eb = bool(vari_eb_row) or in_eb or _parse_bool(out.get("has_vari_eclipsing_binary"))
    out["has_vari_eclipsing_binary"] = has_eb
    if vari_eb_row:
        freq = _parse_finite_float(vari_eb_row.get("frequency"))
        out["vari_eb_frequency"] = freq
        out["vari_eb_period_days"] = (1.0 / freq) if (freq is not None and freq > 0.0) else None
        mt = vari_eb_row.get("model_type")
        out["vari_eb_model_type"] = str(mt).strip() if mt not in (None, "") else None
        out["vari_eb_classification_score"] = _parse_finite_float(
            vari_eb_row.get("classification_score")
        )
    else:
        out.setdefault("vari_eb_frequency", None)
        out.setdefault("vari_eb_period_days", None)
        out.setdefault("vari_eb_model_type", None)
        out.setdefault("vari_eb_classification_score", None)

    in_rot = (
        _parse_bool(vari_summary_row.get("in_vari_rotation_modulation"))
        if vari_summary_row
        else False
    )
    has_rot = bool(vari_rot_row) or in_rot or _parse_bool(out.get("has_vari_rotation_modulation"))
    out["has_vari_rotation_modulation"] = has_rot
    if vari_rot_row:
        out["vari_rot_period_days"] = _parse_finite_float(
            vari_rot_row.get("best_rotation_period") or vari_rot_row.get("vari_rot_period_days")
        )
        out["vari_rot_period_fap"] = _parse_finite_float(
            vari_rot_row.get("best_rotation_period_fap")
        )
        out["vari_rot_activity_index_g"] = _parse_finite_float(
            vari_rot_row.get("max_activity_index_g")
        )
    else:
        out.setdefault("vari_rot_period_days", None)
        out.setdefault("vari_rot_period_fap", None)
        out.setdefault("vari_rot_activity_index_g", None)
    return out


def _enrich_primary_record(
    rec: dict[str, Any],
    *,
    nss_row: dict[str, Any] | None = None,
    nss_accel_row: dict[str, Any] | None = None,
    vari_summary_row: dict[str, Any] | None = None,
    vari_eb_row: dict[str, Any] | None = None,
    vari_rot_row: dict[str, Any] | None = None,
    neighbor_metrics: dict[str, Any] | None = None,
    use_dr3_fallback: bool = False,
) -> dict[str, Any]:
    out = _merge_nss_fields(rec, nss_row)
    out = _merge_nss_accel_fields(out, nss_accel_row)
    out = _merge_variability_fields(
        out,
        vari_summary_row=vari_summary_row,
        vari_eb_row=vari_eb_row,
        vari_rot_row=vari_rot_row,
    )
    excess = compute_bp_rp_excess_factor(out)
    if excess is not None:
        out["phot_bp_rp_excess_factor"] = excess
    nss_type = out.get("nss_solution_type") or out.get("solution_type")
    out["has_nss_two_body_orbit"] = bool(nss_type not in (None, ""))
    accel_type = out.get("nss_accel_solution_type")
    accel_sig = _parse_finite_float(out.get("nss_accel_significance"))
    out["has_nss_acceleration_astro"] = bool(
        nss_accel_row is not None
        or accel_type not in (None, "")
        or accel_sig is not None
        or _parse_bool(out.get("has_nss_acceleration_astro"))
    )
    out["gaia_release"] = "gaiadr3_dev_fallback" if use_dr3_fallback else "gaiadr4"
    if neighbor_metrics:
        out.update(neighbor_metrics)
    return out


class GaiaDr4SurveyPlugin:
    """ESA Gaia DR4 plugin with auth, fast indexed lookups, TAP_UPLOAD batching, and OBMT guard."""

    name: str = "gaia_dr4"
    host: str = "gea.esac.esa.int"

    def __init__(
        self,
        *,
        datamodel: str = DATAMODEL_GAIA,
        radius_arcsec: float = 5.0,
        neighbor_radius_arcsec: float = 30.0,
        maxrec: int = 2000,
        use_dr3_fallback: bool = False,
        fetch_neighbors: bool = True,
        fetch_nss: bool = True,
        fetch_variability: bool = True,
        auto_authenticate: bool = True,
        env_path: str | Path | None = ".env",
        max_concurrent_jobs: int = MAX_GAIA_CONCURRENT_SLOTS,
    ) -> None:
        if datamodel not in (DATAMODEL_GAIA, DATAMODEL_STANDARD):
            msg = f"Invalid Gaia datamodel {datamodel!r}; use DATAMODEL_GAIA or DATAMODEL_STANDARD."
            raise ValueError(msg)
        if max_concurrent_jobs < 1 or max_concurrent_jobs > MAX_GAIA_CONCURRENT_SLOTS:
            msg = (
                f"max_concurrent_jobs must be between 1 and {MAX_GAIA_CONCURRENT_SLOTS}; "
                f"got {max_concurrent_jobs}."
            )
            raise ValueError(msg)
        self.datamodel = datamodel
        self.radius_arcsec = radius_arcsec
        self.neighbor_radius_arcsec = neighbor_radius_arcsec
        self.maxrec = maxrec
        self.use_dr3_fallback = use_dr3_fallback
        self.fetch_neighbors = fetch_neighbors
        self.fetch_nss = fetch_nss
        self.fetch_variability = fetch_variability
        self.auto_authenticate = auto_authenticate
        self.env_path = env_path
        self.max_concurrent_jobs = max_concurrent_jobs

    def _source_table(self) -> str:
        return GAIA_DR3_SOURCE_TABLE if self.use_dr3_fallback else GAIA_DR4_SOURCE_TABLE

    def _nss_table(self) -> str:
        return GAIA_DR3_NSS_TABLE if self.use_dr3_fallback else GAIA_DR4_NSS_TABLE

    def _phot_columns(self) -> str:
        if self.use_dr3_fallback:
            return (
                "g.phot_g_mean_mag, g.phot_g_mean_flux, g.bp_rp, "
                "g.phot_bp_rp_excess_factor, g.phot_variable_flag"
            )
        return (
            "g.phot_g_mean_mag, g.phot_g_mean_flux, g.phot_bp_mean_flux, "
            "g.phot_rp_mean_flux, g.bp_rp, g.phot_variable_flag, "
            "g.phot_variable_best_class, g.phot_variable_score"
        )

    def _source_columns(self) -> str:
        return (
            "g.source_id, g.ra, g.dec, g.ref_epoch, g.pmra, g.pmdec, "
            "g.parallax, g.parallax_error, g.parallax_over_error, g.l, g.b, "
            f"g.ruwe, g.ipd_frac_multi_peak, {self._phot_columns()}"
        )

    def build_adql(self, candidate: CandidateRecord) -> str:
        """Build primary indexed ADQL lookup (``dr3_neighbourhood`` for DR3 IDs, else source)."""
        if candidate.gaia_source_id is not None and not self.use_dr3_fallback:
            if _is_direct_dr4_candidate(candidate):
                return self.build_source_by_ids_adql([candidate.gaia_source_id])
            return self.build_dr3_lookup_adql(candidate.gaia_source_id)
        if candidate.gaia_source_id is not None and self.use_dr3_fallback:
            return self.build_source_by_ids_adql([candidate.gaia_source_id])
        radius_deg = self.radius_arcsec / 3600.0
        return (
            f"SELECT {self._source_columns()} "
            f"FROM {self._source_table()} AS g "
            f"WHERE 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), "
            f"CIRCLE('ICRS', {candidate.ra_deg:.6f}, {candidate.dec_deg:.6f}, {radius_deg:.6f}))"
        )

    def build_dr3_lookup_adql(self, dr3_source_id: int) -> str:
        """Build fast indexed ``gaiadr4.dr3_neighbourhood`` lookup for one DR3 source ID."""
        return (
            "SELECT n.dr3_source_id, n.source_id AS dr4_source_id, "
            "n.angular_distance, n.probable_match "
            f"FROM {DR3_NEIGHBOURHOOD_TABLE} AS n "
            f"WHERE n.dr3_source_id = {dr3_source_id}"
        )

    def build_source_by_ids_adql(self, source_ids: Sequence[int]) -> str:
        """Build primary-key indexed ``gaia_source`` lookup for one or more source IDs."""
        id_list = ", ".join(str(int(sid)) for sid in source_ids)
        return (
            f"SELECT {self._source_columns()} "
            f"FROM {self._source_table()} AS g "
            f"WHERE g.source_id IN ({id_list})"
        )

    def build_nss_by_ids_adql(self, source_ids: Sequence[int]) -> str:
        """Build indexed ``nss_two_body_orbit`` lookup for one or more source IDs."""
        id_list = ", ".join(str(int(sid)) for sid in source_ids)
        return (
            "SELECT nss.source_id, nss.solution_type AS nss_solution_type, "
            "nss.period AS nss_period_days, nss.eccentricity AS nss_eccentricity, "
            "nss.significance AS nss_significance, nss.semi_major_axis AS nss_semi_major_axis "
            f"FROM {self._nss_table()} AS nss "
            f"WHERE nss.source_id IN ({id_list})"
        )

    def build_nss_acceleration_by_ids_adql(self, source_ids: Sequence[int]) -> str:
        """Build indexed ``nss_acceleration_astro`` lookup for one or more DR4 source IDs."""
        id_list = ", ".join(str(int(sid)) for sid in source_ids)
        return (
            "SELECT acc.source_id, acc.solution_type AS nss_accel_solution_type, "
            "acc.significance AS nss_accel_significance, "
            "acc.acceleration_ra AS nss_accel_ra, acc.acceleration_dec AS nss_accel_dec, "
            "acc.gof, acc.ruwe "
            f"FROM {GAIA_DR4_NSS_ACCEL_TABLE} AS acc "
            f"WHERE acc.source_id IN ({id_list})"
        )

    def build_vari_summary_by_ids_adql(self, source_ids: Sequence[int]) -> str:
        """Build indexed ``gaiadr4.vari_summary`` lookup for one or more DR4 source IDs."""
        id_list = ", ".join(str(int(sid)) for sid in source_ids)
        return (
            "SELECT vs.source_id, vs.num_selected_g_fov, vs.std_dev_mag_g_fov, "
            "vs.range_mag_g_fov, vs.stetson_mag_g_fov, "
            "vs.in_vari_eclipsing_binary, vs.in_vari_rotation_modulation "
            f"FROM {GAIA_DR4_VARI_SUMMARY_TABLE} AS vs "
            f"WHERE vs.source_id IN ({id_list})"
        )

    def build_vari_eb_by_ids_adql(self, source_ids: Sequence[int]) -> str:
        """Build indexed ``gaiadr4.vari_eclipsing_binary`` lookup for one or more DR4 source IDs."""
        id_list = ", ".join(str(int(sid)) for sid in source_ids)
        return (
            "SELECT eb.source_id, eb.frequency, eb.model_type, "
            "eb.sample_classification, eb.classification_score "
            f"FROM {GAIA_DR4_VARI_EB_TABLE} AS eb "
            f"WHERE eb.source_id IN ({id_list})"
        )

    def build_vari_rotation_by_ids_adql(self, source_ids: Sequence[int]) -> str:
        """Build indexed ``gaiadr4.vari_rotation_modulation`` lookup for DR4 source IDs."""
        id_list = ", ".join(str(int(sid)) for sid in source_ids)
        return (
            "SELECT rot.source_id, rot.best_rotation_period, rot.best_rotation_period_fap, "
            "rot.max_activity_index_g, rot.num_segments "
            f"FROM {GAIA_DR4_VARI_ROT_TABLE} AS rot "
            f"WHERE rot.source_id IN ({id_list})"
        )

    def build_neighbors_adql(self, ra_deg: float, dec_deg: float) -> str:
        """Build 30-arcsec Gaia cone query to compute 3/10/30 arcsec neighbor flux ratios."""
        radius_deg = self.neighbor_radius_arcsec / 3600.0
        src_tbl = self._source_table()
        return (
            "SELECT g.source_id, g.ra, g.dec, g.phot_g_mean_mag, g.phot_g_mean_flux, "
            f"DISTANCE(POINT('ICRS', {ra_deg:.6f}, {dec_deg:.6f}), "
            "POINT('ICRS', g.ra, g.dec)) * 3600.0 AS sep_arcsec "
            f"FROM {src_tbl} AS g "
            "WHERE 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), "
            f"CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.6f}))"
        )

    def build_batch_upload_adql(self, upload_name: str = "dr3_targets") -> str:
        """Build indexed ``TAP_UPLOAD`` ADQL joining DR3 IDs via ``gaiadr4.dr3_neighbourhood``."""
        if self.use_dr3_fallback:
            return (
                f"SELECT u.candidate_id, u.dr3_source_id, {self._source_columns()} "
                f"FROM TAP_UPLOAD.{upload_name} AS u "
                f"JOIN {self._source_table()} AS g ON g.source_id = u.dr3_source_id"
            )
        return (
            "SELECT u.candidate_id, n.dr3_source_id, n.source_id AS dr4_source_id, "
            "n.angular_distance, n.probable_match "
            f"FROM TAP_UPLOAD.{upload_name} AS u "
            f"JOIN {DR3_NEIGHBOURHOOD_TABLE} AS n ON n.dr3_source_id = u.dr3_source_id"
        )

    async def ensure_authenticated(self, client: SurveyClientProtocol) -> bool:
        """Authenticate against ESA Gaia Archive using credentials from environment or ``.env``."""
        if not self.auto_authenticate or not isinstance(client, SurveyClient):
            return False
        if client.has_session_cookies(self.host):
            return True
        if self.env_path is None:
            return False
        user = load_env_secret("GAIA_ARCHIVE_USER", env_path=self.env_path)
        password = load_env_secret("GAIA_ARCHIVE_PASSWORD", env_path=self.env_path)
        if not user or not password:
            return False
        status = await client.authenticate_form(
            self.host,
            GAIA_LOGIN_ENDPOINT,
            username=user,
            password=password,
        )
        return status == FetchStatus.OK

    async def fetch(
        self,
        candidate: CandidateRecord,
        client: SurveyClientProtocol,
    ) -> SurveyPayload:
        """Query ESA Gaia DR4 via fast indexed lookups, enrich NSS/neighbors, and guard OBMT."""
        await self.ensure_authenticated(client)
        warnings: list[str] = [f"datamodel={self.datamodel}"]
        if self.use_dr3_fallback:
            warnings.append("gaia_dr3_dev_fallback_active")

        dr3_meta: dict[str, Any] = {}
        primary_payload: SurveyPayload

        # Step 1: Resolve DR3 -> DR4 via indexed dr3_neighbourhood (with direct DR4 fallback).
        if (
            candidate.gaia_source_id is not None
            and not self.use_dr3_fallback
            and not _is_direct_dr4_candidate(candidate)
        ):
            nb_lookup = await client.query_tap(
                f"{self.name}_dr3_map",
                self.host,
                GAIA_DR4_TAP_ENDPOINT,
                self.build_dr3_lookup_adql(candidate.gaia_source_id),
                candidate_id=candidate.candidate_id,
                maxrec=self.maxrec,
            )
            warnings.extend(nb_lookup.warnings)
            if nb_lookup.status in (
                FetchStatus.TRUNCATED_ABORT,
                FetchStatus.TIMEOUT_UNVERIFIED,
                FetchStatus.CLIENT_ERROR,
            ):
                return nb_lookup.model_copy(update={"survey_name": self.name, "warnings": warnings})

            if nb_lookup.records:
                ranked = _rank_dr3_matches(nb_lookup.records)
                best = ranked[0]
                # Support single-call mocks that already include gaia_source columns.
                has_source_cols = any(
                    k in best for k in ("ruwe", "phot_g_mean_mag", "ra", "observation_time")
                )
                if (
                    has_source_cols
                    and not self.fetch_nss
                    and not self.fetch_neighbors
                    and not self.fetch_variability
                ):
                    primary_payload = nb_lookup.model_copy(update={"records": ranked})
                else:
                    dr4_id = _parse_int(best.get("dr4_source_id") or best.get("source_id"))
                    dr3_meta = {
                        "dr3_source_id": _parse_int(best.get("dr3_source_id"))
                        or candidate.gaia_source_id,
                        "dr4_source_id": dr4_id,
                        "angular_distance": best.get("angular_distance"),
                        "probable_match": best.get("probable_match"),
                    }
                    if dr4_id is None:
                        primary_payload = nb_lookup.model_copy(
                            update={"status": FetchStatus.EMPTY_VERIFIED, "records": []}
                        )
                    else:
                        primary_payload = await client.query_tap(
                            self.name,
                            self.host,
                            GAIA_DR4_TAP_ENDPOINT,
                            self.build_source_by_ids_adql([dr4_id]),
                            candidate_id=candidate.candidate_id,
                            maxrec=self.maxrec,
                        )
            else:
                # Fallback: gaia_source_id may already be a Gaia DR4 source_id.
                primary_payload = await client.query_tap(
                    self.name,
                    self.host,
                    GAIA_DR4_TAP_ENDPOINT,
                    self.build_source_by_ids_adql([candidate.gaia_source_id]),
                    candidate_id=candidate.candidate_id,
                    maxrec=self.maxrec,
                )
                dr3_meta = {"dr4_source_id": candidate.gaia_source_id}
        else:
            primary_payload = await client.query_tap(
                self.name,
                self.host,
                GAIA_DR4_TAP_ENDPOINT,
                self.build_adql(candidate),
                candidate_id=candidate.candidate_id,
                maxrec=self.maxrec,
            )
            if candidate.gaia_source_id is not None and not self.use_dr3_fallback:
                dr3_meta = {"dr4_source_id": candidate.gaia_source_id}

        status = primary_payload.status
        warnings.extend(primary_payload.warnings)
        corrected_records, obmt_fixed = normalize_gaia_dr4_obmt(primary_payload.records)
        if obmt_fixed:
            warnings.append("gaia_dr4_obmt_ns_bug_corrected")

        nss_row: dict[str, Any] | None = None
        nss_accel_row: dict[str, Any] | None = None
        vari_summary_row: dict[str, Any] | None = None
        vari_eb_row: dict[str, Any] | None = None
        vari_rot_row: dict[str, Any] | None = None
        neighbor_metrics: dict[str, Any] | None = None

        if status == FetchStatus.OK and corrected_records:
            primary = corrected_records[0]
            t_ra = _parse_finite_float(primary.get("ra")) or candidate.ra_deg
            t_dec = _parse_finite_float(primary.get("dec")) or candidate.dec_deg
            t_sid = _parse_int(primary.get("source_id") or primary.get("dr4_source_id"))
            t_g = _parse_finite_float(primary.get("phot_g_mean_mag"))
            t_flux = _parse_finite_float(primary.get("phot_g_mean_flux"))

            tasks: list[Any] = []
            task_names: list[str] = []
            if self.fetch_nss and t_sid is not None and "nss_solution_type" not in primary:
                tasks.append(
                    client.query_tap(
                        f"{self.name}_nss",
                        self.host,
                        GAIA_DR4_TAP_ENDPOINT,
                        self.build_nss_by_ids_adql([t_sid]),
                        candidate_id=candidate.candidate_id,
                        maxrec=self.maxrec,
                    )
                )
                task_names.append("nss")
                if not self.use_dr3_fallback and "nss_accel_solution_type" not in primary:
                    tasks.append(
                        client.query_tap(
                            f"{self.name}_nss_accel",
                            self.host,
                            GAIA_DR4_TAP_ENDPOINT,
                            self.build_nss_acceleration_by_ids_adql([t_sid]),
                            candidate_id=candidate.candidate_id,
                            maxrec=self.maxrec,
                        )
                    )
                    task_names.append("nss_accel")
            if self.fetch_variability and t_sid is not None and not self.use_dr3_fallback:
                tasks.append(
                    client.query_tap(
                        f"{self.name}_vari_summary",
                        self.host,
                        GAIA_DR4_TAP_ENDPOINT,
                        self.build_vari_summary_by_ids_adql([t_sid]),
                        candidate_id=candidate.candidate_id,
                        maxrec=self.maxrec,
                    )
                )
                task_names.append("vari_summary")
                tasks.append(
                    client.query_tap(
                        f"{self.name}_vari_eb",
                        self.host,
                        GAIA_DR4_TAP_ENDPOINT,
                        self.build_vari_eb_by_ids_adql([t_sid]),
                        candidate_id=candidate.candidate_id,
                        maxrec=self.maxrec,
                    )
                )
                task_names.append("vari_eb")
                tasks.append(
                    client.query_tap(
                        f"{self.name}_vari_rot",
                        self.host,
                        GAIA_DR4_TAP_ENDPOINT,
                        self.build_vari_rotation_by_ids_adql([t_sid]),
                        candidate_id=candidate.candidate_id,
                        maxrec=self.maxrec,
                    )
                )
                task_names.append("vari_rot")
            if self.fetch_neighbors:
                tasks.append(
                    client.query_tap(
                        f"{self.name}_neighbors",
                        self.host,
                        GAIA_DR4_TAP_ENDPOINT,
                        self.build_neighbors_adql(t_ra, t_dec),
                        candidate_id=candidate.candidate_id,
                        maxrec=self.maxrec,
                    )
                )
                task_names.append("neighbors")

            if tasks:
                sub_results = await asyncio.gather(*tasks)
                for name, sub_payload in zip(task_names, sub_results, strict=True):
                    status = _merge_fetch_status(status, sub_payload.status)
                    warnings.extend(sub_payload.warnings)
                    if name == "nss" and sub_payload.records:
                        nss_row = sub_payload.records[0]
                    elif name == "nss_accel" and sub_payload.records:
                        nss_accel_row = sub_payload.records[0]
                    elif name == "vari_summary" and sub_payload.records:
                        vari_summary_row = sub_payload.records[0]
                    elif name == "vari_eb" and sub_payload.records:
                        vari_eb_row = sub_payload.records[0]
                    elif name == "vari_rot" and sub_payload.records:
                        vari_rot_row = sub_payload.records[0]
                    elif name == "neighbors" and sub_payload.status in (
                        FetchStatus.OK,
                        FetchStatus.EMPTY_VERIFIED,
                    ):
                        neighbor_metrics = compute_neighbor_ratios(
                            t_ra, t_dec, t_sid, t_g, t_flux, sub_payload.records
                        )

        enriched: list[dict[str, Any]] = []
        for idx, rec in enumerate(corrected_records):
            merged = {**dr3_meta, **rec}
            if "dr4_source_id" not in merged and not self.use_dr3_fallback:
                sid = _parse_int(merged.get("source_id"))
                if sid is not None:
                    merged["dr4_source_id"] = sid
            enriched.append(
                _enrich_primary_record(
                    merged,
                    nss_row=nss_row if idx == 0 else None,
                    nss_accel_row=nss_accel_row if idx == 0 else None,
                    vari_summary_row=vari_summary_row if idx == 0 else None,
                    vari_eb_row=vari_eb_row if idx == 0 else None,
                    vari_rot_row=vari_rot_row if idx == 0 else None,
                    neighbor_metrics=neighbor_metrics if idx == 0 else None,
                    use_dr3_fallback=self.use_dr3_fallback,
                )
            )

        return primary_payload.model_copy(
            update={
                "survey_name": self.name,
                "status": status,
                "row_count": len(enriched),
                "records": enriched,
                "warnings": warnings,
            }
        )

    async def fetch_batch(
        self,
        candidates: Sequence[CandidateRecord],
        client: SurveyClient,
        *,
        batch_size: int = 200,
        async_mode: bool = True,
        cleanup_job: bool = True,
        poll_interval_s: float = 0.2,
    ) -> dict[str, SurveyPayload]:
        """Resolve a batch via DR3 ``TAP_UPLOAD``, PK ``gaia_source``, NSS, and neighbors."""
        if batch_size < 1:
            msg = "batch_size must be >= 1."
            raise ValueError(msg)

        await self.ensure_authenticated(client)
        dr3_cands: list[CandidateRecord] = []
        direct_dr4_cands: list[CandidateRecord] = []
        without_ids: list[CandidateRecord] = []

        for cand in candidates:
            if cand.gaia_source_id is None:
                without_ids.append(cand)
            elif not self.use_dr3_fallback and _is_direct_dr4_candidate(cand):
                direct_dr4_cands.append(cand)
            else:
                dr3_cands.append(cand)

        sem = asyncio.Semaphore(self.max_concurrent_jobs)
        dr3_map_by_cid: dict[str, dict[str, Any]] = {}
        batch_status_by_cid: dict[str, FetchStatus] = {}
        batch_sha_by_cid: dict[str, str] = {}
        batch_warnings_by_cid: dict[str, list[str]] = {}
        inline_source_by_cid: dict[str, list[dict[str, Any]]] = {}

        async def _resolve_dr3_chunk(chunk: Sequence[CandidateRecord], chunk_idx: int) -> None:
            upload_name = f"dr3_targets_{chunk_idx}"
            votable = build_dr3_upload_votable(chunk)
            adql = self.build_batch_upload_adql(upload_name)
            endpoint = GAIA_DR4_TAP_ASYNC_ENDPOINT if async_mode else GAIA_DR4_TAP_ENDPOINT
            async with sem:
                batch_payload = await client.query_tap_upload(
                    f"{self.name}_batch",
                    self.host,
                    endpoint,
                    adql,
                    candidate_id=f"batch_{chunk_idx}",
                    upload_name=upload_name,
                    upload_votable=votable,
                    maxrec=self.maxrec,
                    async_mode=async_mode,
                    cleanup_job=cleanup_job,
                    poll_interval_s=poll_interval_s,
                )

            corrected, obmt_fixed = normalize_gaia_dr4_obmt(batch_payload.records)
            by_cid: dict[str, list[dict[str, Any]]] = {}
            for rec in corrected:
                cid = str(rec.get("candidate_id", ""))
                by_cid.setdefault(cid, []).append(rec)

            for cand in chunk:
                cid = cand.candidate_id
                batch_sha_by_cid[cid] = batch_payload.query_sha256
                warns = list(batch_payload.warnings)
                if obmt_fixed:
                    warns.append("gaia_dr4_obmt_ns_bug_corrected")
                batch_warnings_by_cid[cid] = warns

                if batch_payload.status in (
                    FetchStatus.TRUNCATED_ABORT,
                    FetchStatus.TIMEOUT_UNVERIFIED,
                    FetchStatus.CLIENT_ERROR,
                ):
                    batch_status_by_cid[cid] = batch_payload.status
                    continue

                rows = _rank_dr3_matches(by_cid.get(cid, []))
                if not rows:
                    continue
                best = rows[0]
                if self.use_dr3_fallback or any(
                    k in best for k in ("ruwe", "phot_g_mean_mag", "ra")
                ):
                    inline_source_by_cid[cid] = rows
                else:
                    dr3_map_by_cid[cid] = best

        dr3_chunks = [dr3_cands[i : i + batch_size] for i in range(0, len(dr3_cands), batch_size)]
        if dr3_chunks:
            await asyncio.gather(
                *(_resolve_dr3_chunk(chunk, idx) for idx, chunk in enumerate(dr3_chunks))
            )

        # Build target source_id map for indexed gaia_source & NSS lookups.
        target_sid_by_cid: dict[str, int] = {}
        for cand in dr3_cands:
            cid = cand.candidate_id
            if cid in batch_status_by_cid or cid in inline_source_by_cid:
                continue
            if cid in dr3_map_by_cid:
                sid = _parse_int(
                    dr3_map_by_cid[cid].get("dr4_source_id") or dr3_map_by_cid[cid].get("source_id")
                )
                if sid is not None:
                    target_sid_by_cid[cid] = sid
            elif not self.use_dr3_fallback and cand.gaia_source_id is not None:
                # Fallback: source_id may already be a Gaia DR4 ID.
                target_sid_by_cid[cid] = cand.gaia_source_id
        for cand in direct_dr4_cands:
            if cand.gaia_source_id is not None:
                target_sid_by_cid[cand.candidate_id] = cand.gaia_source_id

        unique_sids = sorted(set(target_sid_by_cid.values()))
        source_by_sid: dict[int, dict[str, Any]] = {}
        nss_by_sid: dict[int, dict[str, Any]] = {}
        nss_accel_by_sid: dict[int, dict[str, Any]] = {}
        vari_summary_by_sid: dict[int, dict[str, Any]] = {}
        vari_eb_by_sid: dict[int, dict[str, Any]] = {}
        vari_rot_by_sid: dict[int, dict[str, Any]] = {}
        source_chunk_status: dict[int, FetchStatus] = {}
        source_chunk_sha: dict[int, str] = {}
        source_chunk_warnings: dict[int, list[str]] = {}
        aux_statuses_by_sid: dict[int, list[FetchStatus]] = {}
        aux_warnings_by_sid: dict[int, list[str]] = {}

        async def _fetch_source_chunk(sids: Sequence[int], idx: int) -> None:
            async with sem:
                p_src = await client.query_tap(
                    f"{self.name}_source_batch",
                    self.host,
                    GAIA_DR4_TAP_ENDPOINT,
                    self.build_source_by_ids_adql(sids),
                    candidate_id=f"src_batch_{idx}",
                    maxrec=self.maxrec,
                )
            for sid in sids:
                source_chunk_status[sid] = p_src.status
                source_chunk_sha[sid] = p_src.query_sha256
                if p_src.warnings:
                    source_chunk_warnings.setdefault(sid, []).extend(p_src.warnings)
            corrected, _ = normalize_gaia_dr4_obmt(p_src.records)
            for rec in corrected:
                sid = _parse_int(rec.get("source_id"))
                if sid is not None:
                    source_by_sid[sid] = rec

        async def _fetch_aux_chunk(
            sids: Sequence[int],
            idx: int,
            *,
            tag: str,
            adql: str,
            target_map: dict[int, dict[str, Any]],
        ) -> None:
            async with sem:
                p_aux = await client.query_tap(
                    f"{self.name}_{tag}_batch",
                    self.host,
                    GAIA_DR4_TAP_ENDPOINT,
                    adql,
                    candidate_id=f"{tag}_batch_{idx}",
                    maxrec=self.maxrec,
                )
            for sid in sids:
                aux_statuses_by_sid.setdefault(sid, []).append(p_aux.status)
                if p_aux.warnings:
                    aux_warnings_by_sid.setdefault(sid, []).extend(p_aux.warnings)
            for rec in p_aux.records:
                sid = _parse_int(rec.get("source_id"))
                if sid is not None:
                    target_map[sid] = rec

        sid_chunks = [
            unique_sids[i : i + batch_size] for i in range(0, len(unique_sids), batch_size)
        ]
        if sid_chunks:
            chunk_tasks: list[Any] = [_fetch_source_chunk(ch, i) for i, ch in enumerate(sid_chunks)]
            if self.fetch_nss:
                for i, ch in enumerate(sid_chunks):
                    chunk_tasks.append(
                        _fetch_aux_chunk(
                            ch,
                            i,
                            tag="nss",
                            adql=self.build_nss_by_ids_adql(ch),
                            target_map=nss_by_sid,
                        )
                    )
                    if not self.use_dr3_fallback:
                        chunk_tasks.append(
                            _fetch_aux_chunk(
                                ch,
                                i,
                                tag="nss_accel",
                                adql=self.build_nss_acceleration_by_ids_adql(ch),
                                target_map=nss_accel_by_sid,
                            )
                        )
            if self.fetch_variability and not self.use_dr3_fallback:
                for i, ch in enumerate(sid_chunks):
                    chunk_tasks.append(
                        _fetch_aux_chunk(
                            ch,
                            i,
                            tag="vari_summary",
                            adql=self.build_vari_summary_by_ids_adql(ch),
                            target_map=vari_summary_by_sid,
                        )
                    )
                    chunk_tasks.append(
                        _fetch_aux_chunk(
                            ch,
                            i,
                            tag="vari_eb",
                            adql=self.build_vari_eb_by_ids_adql(ch),
                            target_map=vari_eb_by_sid,
                        )
                    )
                    chunk_tasks.append(
                        _fetch_aux_chunk(
                            ch,
                            i,
                            tag="vari_rot",
                            adql=self.build_vari_rotation_by_ids_adql(ch),
                            target_map=vari_rot_by_sid,
                        )
                    )
            await asyncio.gather(*chunk_tasks)

        # Assemble candidate records and optionally enrich 3/10/30 arcsec neighbors concurrently.
        neighbor_by_cid: dict[str, tuple[FetchStatus, dict[str, Any] | None, list[str]]] = {}
        if self.fetch_neighbors:

            async def _fetch_nb(cand: CandidateRecord, rec: dict[str, Any]) -> None:
                t_ra = _parse_finite_float(rec.get("ra")) or cand.ra_deg
                t_dec = _parse_finite_float(rec.get("dec")) or cand.dec_deg
                t_sid = _parse_int(rec.get("source_id") or rec.get("dr4_source_id"))
                t_g = _parse_finite_float(rec.get("phot_g_mean_mag"))
                t_flux = _parse_finite_float(rec.get("phot_g_mean_flux"))
                async with sem:
                    nb_p = await client.query_tap(
                        f"{self.name}_neighbors",
                        self.host,
                        GAIA_DR4_TAP_ENDPOINT,
                        self.build_neighbors_adql(t_ra, t_dec),
                        candidate_id=cand.candidate_id,
                        maxrec=self.maxrec,
                    )
                metrics: dict[str, Any] | None = None
                if nb_p.status in (FetchStatus.OK, FetchStatus.EMPTY_VERIFIED):
                    metrics = compute_neighbor_ratios(t_ra, t_dec, t_sid, t_g, t_flux, nb_p.records)
                neighbor_by_cid[cand.candidate_id] = (nb_p.status, metrics, list(nb_p.warnings))

            nb_tasks = []
            for cand in [*dr3_cands, *direct_dr4_cands]:
                cid = cand.candidate_id
                primary_rec: dict[str, Any] | None = None
                if inline_source_by_cid.get(cid):
                    primary_rec = inline_source_by_cid[cid][0]
                elif cid in target_sid_by_cid:
                    primary_rec = source_by_sid.get(target_sid_by_cid[cid])
                if primary_rec is not None:
                    nb_tasks.append(_fetch_nb(cand, primary_rec))
            if nb_tasks:
                await asyncio.gather(*nb_tasks)

        results: dict[str, SurveyPayload] = {}
        for cand in [*dr3_cands, *direct_dr4_cands]:
            cid = cand.candidate_id
            warns = list(batch_warnings_by_cid.get(cid, []))
            warns.append(f"datamodel={self.datamodel}")
            if self.use_dr3_fallback:
                warns.append("gaia_dr3_dev_fallback_active")

            if cid in batch_status_by_cid:
                results[cid] = SurveyPayload(
                    survey_name=self.name,
                    candidate_id=cid,
                    status=batch_status_by_cid[cid],
                    row_count=0,
                    maxrec=self.maxrec,
                    query_sha256=batch_sha_by_cid.get(cid, ""),
                    records=[],
                    warnings=warns,
                )
                continue

            raw_rows: list[dict[str, Any]] = []
            c_status = FetchStatus.EMPTY_VERIFIED
            q_sha = batch_sha_by_cid.get(cid, "")

            if cid in inline_source_by_cid:
                raw_rows = inline_source_by_cid[cid]
                c_status = FetchStatus.OK if raw_rows else FetchStatus.EMPTY_VERIFIED
            elif cid in target_sid_by_cid:
                sid = target_sid_by_cid[cid]
                q_sha = q_sha or source_chunk_sha.get(sid, "")
                warns.extend(source_chunk_warnings.get(sid, ()))
                chunk_st = source_chunk_status.get(sid, FetchStatus.EMPTY_VERIFIED)
                if chunk_st in (
                    FetchStatus.TRUNCATED_ABORT,
                    FetchStatus.TIMEOUT_UNVERIFIED,
                    FetchStatus.CLIENT_ERROR,
                ):
                    c_status = chunk_st
                elif sid in source_by_sid:
                    meta = dr3_map_by_cid.get(cid, {"dr4_source_id": sid})
                    raw_rows = [{**meta, **source_by_sid[sid]}]
                    c_status = FetchStatus.OK
                else:
                    c_status = FetchStatus.EMPTY_VERIFIED
                for aux_st in aux_statuses_by_sid.get(sid, ()):
                    c_status = _merge_fetch_status(c_status, aux_st)
                warns.extend(aux_warnings_by_sid.get(sid, ()))

            nb_metrics: dict[str, Any] | None = None
            if cid in neighbor_by_cid:
                nb_st, nb_metrics, nb_warns = neighbor_by_cid[cid]
                c_status = _merge_fetch_status(c_status, nb_st)
                warns.extend(nb_warns)

            enriched: list[dict[str, Any]] = []
            for idx, rec in enumerate(raw_rows):
                sid = _parse_int(rec.get("source_id") or rec.get("dr4_source_id"))
                nss_rec = nss_by_sid.get(sid) if sid is not None else None
                nss_accel_rec = nss_accel_by_sid.get(sid) if sid is not None else None
                vari_sum_rec = vari_summary_by_sid.get(sid) if sid is not None else None
                vari_eb_rec = vari_eb_by_sid.get(sid) if sid is not None else None
                vari_rot_rec = vari_rot_by_sid.get(sid) if sid is not None else None
                enriched.append(
                    _enrich_primary_record(
                        rec,
                        nss_row=nss_rec if idx == 0 else None,
                        nss_accel_row=nss_accel_rec if idx == 0 else None,
                        vari_summary_row=vari_sum_rec if idx == 0 else None,
                        vari_eb_row=vari_eb_rec if idx == 0 else None,
                        vari_rot_row=vari_rot_rec if idx == 0 else None,
                        neighbor_metrics=nb_metrics if idx == 0 else None,
                        use_dr3_fallback=self.use_dr3_fallback,
                    )
                )

            results[cid] = SurveyPayload(
                survey_name=self.name,
                candidate_id=cid,
                status=c_status,
                row_count=len(enriched),
                maxrec=self.maxrec,
                query_sha256=q_sha,
                records=enriched,
                warnings=warns,
            )

        for cand in without_ids:
            results[cand.candidate_id] = await self.fetch(cand, client)

        return results
