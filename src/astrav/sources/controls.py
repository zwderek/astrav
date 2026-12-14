"""Deterministic Gaia DR4 matched FGK control star sampler."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import ks_2samp

from astrav.core.plugins import SurveyClientProtocol
from astrav.core.schemas import CandidateRecord, FetchStatus, SelectionManifest, SurveyPayload

GAIA_DR4_TAP_ENDPOINT = "https://gea.esac.esa.int/tap-server/tap/sync"
DEFAULT_CONTROL_SEED = 20240318
FEATURE_SCALES_FLOOR: tuple[float, float, float] = (0.15, 0.04, 2.0)
FEATURE_SCALES_FLOOR_4D: tuple[float, float, float, float] = (0.15, 0.04, 2.0, 10.0)
ALLWISE_MAG_ERR_TO_SNR_CONST = 2.5 / math.log(10.0)
DEFAULT_W1_W3_CLEAN_LOCUS: tuple[float, float] = (0.0, 0.05)

_OPTIONAL_ALLWISE_FLOAT_COLS: tuple[str, ...] = (
    "w1mpro",
    "w1mpro_error",
    "w2mpro",
    "w2mpro_error",
    "w3mpro",
    "w3mpro_error",
    "w4mpro",
    "w4mpro_error",
    "w3_snr",
    "w1_minus_w2",
    "w1_minus_w3",
    "w1_minus_w3_excess",
)
_OPTIONAL_ALLWISE_STR_COLS: tuple[str, ...] = (
    "allwise_designation",
    "cc_flags",
    "ext_flag",
    "var_flag",
    "ph_qual",
)


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _extract_abs_b(row: Mapping[str, Any]) -> float | None:
    for key in ("abs_b_deg", "abs_b"):
        val = _finite_float(row.get(key))
        if val is not None:
            return abs(val)
    for key in ("b_deg", "b"):
        val = _finite_float(row.get(key))
        if val is not None:
            return abs(val)
    return None


def _extract_dec(row: Mapping[str, Any]) -> float | None:
    for key in ("dec_deg", "dec"):
        val = _finite_float(row.get(key))
        if val is not None:
            return val
    return None


def _extract_feature_triple(row: Mapping[str, Any]) -> tuple[float, float, float] | None:
    g_mag = _finite_float(row.get("phot_g_mean_mag"))
    bp_rp = _finite_float(row.get("bp_rp"))
    abs_b = _extract_abs_b(row)
    if g_mag is None or bp_rp is None or abs_b is None:
        return None
    return (g_mag, bp_rp, abs_b)


def _extract_feature_quad(row: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    triple = _extract_feature_triple(row)
    dec = _extract_dec(row)
    if triple is None or dec is None:
        return None
    return (triple[0], triple[1], triple[2], dec)


def _is_clean_wise_flags(row: Mapping[str, Any]) -> bool:
    """Return True when ``cc_flags == '0000'`` and ``ext_flag < 2``."""
    cc_raw = row.get("cc_flags")
    if cc_raw in (None, ""):
        return False
    cc_str = str(cc_raw).strip()
    if cc_str == "0":
        cc_str = "0000"
    if cc_str != "0000":
        return False
    ext_raw = row.get("ext_flag") if "ext_flag" in row else row.get("ext_flg")
    ext_val = _finite_float(ext_raw)
    if ext_val is None:
        return False
    return ext_val < 2.0


def _compute_bp_rp_excess(row: Mapping[str, Any]) -> float | None:
    direct = _finite_float(row.get("phot_bp_rp_excess_factor"))
    if direct is not None:
        return direct
    bp = _finite_float(row.get("phot_bp_mean_flux"))
    rp = _finite_float(row.get("phot_rp_mean_flux"))
    g_flux = _finite_float(row.get("phot_g_mean_flux"))
    if bp is not None and rp is not None and g_flux is not None and g_flux > 0.0:
        return (bp + rp) / g_flux
    return None


def load_target_rows(table_path: str | Path) -> list[dict[str, Any]]:
    """Load target catalog rows from CSV or Parquet for control matching."""
    path = Path(table_path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if suffix == ".parquet":
        return [dict(row) for row in pl.read_parquet(path).iter_rows(named=True)]
    msg = f"Unsupported target table format for control matching: {path.suffix!r}"
    raise ValueError(msg)


def compute_w3_snr(w3mpro_error: Any) -> float | None:
    """Convert AllWISE W3 magnitude uncertainty into photometric SNR (``2.5 / (ln(10) * err)``)."""
    err = _finite_float(w3mpro_error)
    if err is None or err <= 0.0:
        return None
    return ALLWISE_MAG_ERR_TO_SNR_CONST / err


def fit_clean_w1_w3_locus(
    rows: Sequence[Mapping[str, Any]],
    *,
    min_w3_snr: float = 3.0,
) -> tuple[float, float]:
    """Fit a robust linear clean FGK ``(W1 - W3) = intercept + slope * (BP - RP)`` locus."""
    pts: list[tuple[float, float]] = []
    for row in rows:
        bprp = _finite_float(row.get("bp_rp"))
        w1 = _finite_float(row.get("w1mpro"))
        w3 = _finite_float(row.get("w3mpro"))
        snr = _finite_float(row.get("w3_snr")) or compute_w3_snr(row.get("w3mpro_error"))
        if bprp is None or w1 is None or w3 is None or snr is None or snr < min_w3_snr:
            continue
        color = w1 - w3
        if -1.0 <= color <= 1.5:
            pts.append((bprp, color))
    if len(pts) < 10:
        return DEFAULT_W1_W3_CLEAN_LOCUS

    x = np.array([p[0] for p in pts], dtype=np.float64)
    y = np.array([p[1] for p in pts], dtype=np.float64)
    med = float(np.median(y))
    mad = float(np.median(np.abs(y - med)))
    sigma = max(0.05, 1.4826 * mad)
    keep = np.abs(y - med) <= 3.0 * sigma
    if int(np.sum(keep)) < 10:
        return (med, 0.0)
    xk = x[keep]
    yk = y[keep]
    if float(np.std(xk)) < 1e-4:
        return (float(np.median(yk)), 0.0)
    slope, intercept = np.polyfit(xk, yk, 1)
    return (float(intercept), float(slope))


def compute_w1_w3_excess(
    row: Mapping[str, Any],
    *,
    clean_locus: tuple[float, float] = DEFAULT_W1_W3_CLEAN_LOCUS,
) -> tuple[float | None, float | None, float | None]:
    """Return ``(w3_snr, w1_minus_w3, w1_minus_w3_excess)`` relative to the clean FGK locus."""
    w3_snr = _finite_float(row.get("w3_snr")) or compute_w3_snr(row.get("w3mpro_error"))
    w1 = _finite_float(row.get("w1mpro"))
    w3 = _finite_float(row.get("w3mpro"))
    bprp = _finite_float(row.get("bp_rp"))
    if w1 is None or w3 is None:
        return w3_snr, None, None
    w1_w3 = w1 - w3
    if bprp is None:
        return w3_snr, w1_w3, None
    pred = clean_locus[0] + clean_locus[1] * bprp
    return w3_snr, w1_w3, w1_w3 - pred


def build_gaia_dr4_control_pool_adql(
    targets: Sequence[Mapping[str, Any]],
    *,
    pool_limit: int = 4000,
    g_pad: float = 0.25,
    bp_rp_pad: float = 0.08,
    abs_b_pad: float = 2.0,
    dec_pad: float = 2.0,
    max_ruwe: float = 1.4,
    min_parallax_snr: float = 5.0,
    mg_bounds: tuple[float, float] = (3.0, 7.5),
    random_index_range: tuple[int, int] = (0, 1500000),
    use_dr3_fallback: bool = False,
) -> str:
    """Build a deterministic Gaia DR4 (or dev-only DR3) ADQL query for clean FGK controls."""
    if pool_limit < 1:
        msg = "pool_limit must be >= 1."
        raise ValueError(msg)

    triples = [t for row in targets if (t := _extract_feature_triple(row)) is not None]
    if not triples:
        msg = "Cannot build control pool ADQL without valid (G, BP-RP, |b|) target features."
        raise ValueError(msg)

    g_vals = [t[0] for t in triples]
    bprp_vals = [t[1] for t in triples]
    abs_b_vals = [t[2] for t in triples]
    dec_vals = [
        d
        for row in targets
        if (d := _finite_float(row.get("dec_deg") if "dec_deg" in row else row.get("dec")))
        is not None
    ]

    g_min = min(g_vals) - g_pad
    g_max = max(g_vals) + g_pad
    bprp_min = min(bprp_vals) - bp_rp_pad
    bprp_max = max(bprp_vals) + bp_rp_pad
    abs_b_min = max(0.0, min(abs_b_vals) - abs_b_pad)
    abs_b_max = min(90.0, max(abs_b_vals) + abs_b_pad)
    dec_filter = ""
    if dec_vals:
        dec_min = max(-90.0, min(dec_vals) - dec_pad)
        dec_max = min(90.0, max(dec_vals) + dec_pad)
        dec_filter = f"AND g.dec BETWEEN {dec_min:.4f} AND {dec_max:.4f} "

    table = "gaiadr3.gaia_source" if use_dr3_fallback else "gaiadr4.gaia_source"
    extra_cols = (
        "g.phot_bp_rp_excess_factor, g.teff_gspphot AS teff, g.logg_gspphot AS logg"
        if use_dr3_fallback
        else (
            "g.phot_bp_mean_flux, g.phot_rp_mean_flux, g.phot_g_mean_flux, "
            "g.teff, g.logg, g.blended"
        )
    )
    blended_filter = "" if use_dr3_fallback else "AND (g.blended = 0 OR g.blended IS NULL) "
    plx_lo_const = 10.0 + mg_bounds[0]
    plx_hi_const = 10.0 + mg_bounds[1]
    return (
        f"SELECT TOP {pool_limit} "
        "g.source_id, g.ra, g.dec, g.ref_epoch, g.pmra, g.pmdec, "
        "g.parallax, g.parallax_error, g.parallax_over_error, "
        "g.l, g.b, g.phot_g_mean_mag, g.bp_rp, "
        "g.ruwe, g.ipd_frac_multi_peak, g.random_index, "
        f"{extra_cols} "
        f"FROM {table} AS g "
        f"WHERE g.phot_g_mean_mag BETWEEN {g_min:.4f} AND {g_max:.4f} "
        f"AND g.bp_rp BETWEEN {bprp_min:.4f} AND {bprp_max:.4f} "
        f"AND ABS(g.b) BETWEEN {abs_b_min:.4f} AND {abs_b_max:.4f} "
        f"{dec_filter}"
        f"AND g.ruwe < {max_ruwe:.3f} "
        "AND g.ipd_frac_multi_peak = 0 "
        f"AND g.parallax_over_error >= {min_parallax_snr:.2f} "
        "AND g.parallax > 0.1 "
        f"AND g.parallax BETWEEN POWER(10.0, ({plx_lo_const:.2f} - g.phot_g_mean_mag) / 5.0) "
        f"AND POWER(10.0, ({plx_hi_const:.2f} - g.phot_g_mean_mag) / 5.0) "
        f"{blended_filter}"
        f"AND g.random_index BETWEEN {random_index_range[0]} AND {random_index_range[1]} "
        "ORDER BY g.random_index"
    )


build_gaia_control_pool_adql = build_gaia_dr4_control_pool_adql


def build_gaia_allwise_control_pool_adql(
    targets: Sequence[Mapping[str, Any]],
    *,
    pool_limit: int = 3000,
    g_pad: float = 0.25,
    bp_rp_pad: float = 0.08,
    abs_b_pad: float = 2.0,
    dec_pad: float = 2.0,
    max_ruwe: float = 1.4,
    max_ipd: int = 0,
    min_parallax_snr: float = 5.0,
    mg_bounds: tuple[float, float] = (3.0, 7.5),
    random_index_range: tuple[int, int] = (2000000, 8000000),
    require_w3_excess: bool = False,
    min_w3_snr: float = 5.0,
    min_w1_minus_w3: float = 0.55,
    min_w1_minus_w2: float | None = 0.15,
    require_clean_wise_flags: bool = True,
) -> str:
    """Build an all-sky Gaia+AllWISE ADQL pool query ordered by ``g.random_index``."""
    if pool_limit < 1:
        msg = "pool_limit must be >= 1."
        raise ValueError(msg)

    triples = [t for row in targets if (t := _extract_feature_triple(row)) is not None]
    if not triples:
        msg = "Cannot build AllWISE control pool ADQL without valid (G, BP-RP, |b|) features."
        raise ValueError(msg)

    g_vals = [t[0] for t in triples]
    bprp_vals = [t[1] for t in triples]
    abs_b_vals = [t[2] for t in triples]
    dec_vals = [
        d
        for row in targets
        if (d := _finite_float(row.get("dec_deg") if "dec_deg" in row else row.get("dec")))
        is not None
    ]

    g_min = min(g_vals) - g_pad
    g_max = max(g_vals) + g_pad
    bprp_min = min(bprp_vals) - bp_rp_pad
    bprp_max = max(bprp_vals) + bp_rp_pad
    abs_b_min = max(0.0, min(abs_b_vals) - abs_b_pad)
    abs_b_max = min(90.0, max(abs_b_vals) + abs_b_pad)
    dec_filter = ""
    if dec_vals:
        dec_min = max(-90.0, min(dec_vals) - dec_pad)
        dec_max = min(90.0, max(dec_vals) + dec_pad)
        dec_filter = f"AND g.dec BETWEEN {dec_min:.4f} AND {dec_max:.4f} "

    plx_lo_const = 10.0 + mg_bounds[0]
    plx_hi_const = 10.0 + mg_bounds[1]
    ipd_filter = (
        "AND g.ipd_frac_multi_peak = 0 "
        if max_ipd <= 0
        else f"AND g.ipd_frac_multi_peak <= {max_ipd} "
    )
    if require_w3_excess:
        max_w3_err = ALLWISE_MAG_ERR_TO_SNR_CONST / max(1e-3, min_w3_snr)
        wise_parts = [
            "AND aw.w1mpro IS NOT NULL AND aw.w2mpro IS NOT NULL AND aw.w3mpro IS NOT NULL ",
            "AND aw.w3mpro_error IS NOT NULL AND aw.w3mpro_error > 0.0 ",
            f"AND aw.w3mpro_error <= {max_w3_err:.5f} ",
            f"AND (aw.w1mpro - aw.w3mpro) >= {min_w1_minus_w3:.3f} ",
        ]
        if min_w1_minus_w2 is not None:
            wise_parts.append(f"AND (aw.w1mpro - aw.w2mpro) >= {min_w1_minus_w2:.3f} ")
        if require_clean_wise_flags:
            wise_parts.append("AND aw.cc_flags = '0000' AND aw.ext_flag < 2 ")
        wise_filter = "".join(wise_parts)
    else:
        wise_filter = "AND aw.w1mpro IS NOT NULL AND aw.w2mpro IS NOT NULL "

    return (
        f"SELECT TOP {pool_limit} "
        "g.source_id AS dr3_source_id, g.ra, g.dec, g.ref_epoch, g.pmra, g.pmdec, "
        "g.parallax, g.parallax_error, g.parallax_over_error, "
        "g.l, g.b, g.phot_g_mean_mag, g.bp_rp, "
        "g.ruwe, g.ipd_frac_multi_peak, g.random_index, "
        "g.phot_bp_rp_excess_factor, g.teff_gspphot AS teff, g.logg_gspphot AS logg, "
        "aw.designation AS allwise_designation, "
        "aw.w1mpro, aw.w1mpro_error, aw.w2mpro, aw.w2mpro_error, "
        "aw.w3mpro, aw.w3mpro_error, aw.w4mpro, aw.w4mpro_error, "
        "aw.cc_flags, aw.ext_flag, aw.var_flag, aw.ph_qual "
        "FROM gaiadr3.gaia_source AS g "
        "JOIN gaiadr3.allwise_best_neighbour AS xw ON xw.source_id = g.source_id "
        "JOIN gaiadr1.allwise_original_valid AS aw ON aw.allwise_oid = xw.allwise_oid "
        f"WHERE g.phot_g_mean_mag BETWEEN {g_min:.4f} AND {g_max:.4f} "
        f"AND g.bp_rp BETWEEN {bprp_min:.4f} AND {bprp_max:.4f} "
        f"AND ABS(g.b) BETWEEN {abs_b_min:.4f} AND {abs_b_max:.4f} "
        f"{dec_filter}"
        f"AND g.ruwe < {max_ruwe:.3f} "
        f"{ipd_filter}"
        f"AND g.parallax_over_error >= {min_parallax_snr:.2f} "
        "AND g.parallax > 0.1 "
        f"AND g.parallax BETWEEN POWER(10.0, ({plx_lo_const:.2f} - g.phot_g_mean_mag) / 5.0) "
        f"AND POWER(10.0, ({plx_hi_const:.2f} - g.phot_g_mean_mag) / 5.0) "
        f"{wise_filter}"
        f"AND g.random_index BETWEEN {random_index_range[0]} AND {random_index_range[1]} "
        "ORDER BY g.random_index"
    )


def match_controls(
    targets: Sequence[Mapping[str, Any]],
    pool: Sequence[Mapping[str, Any]],
    *,
    n_controls: int = 200,
    seed: int = DEFAULT_CONTROL_SEED,
    exclude_source_ids: set[int] | None = None,
    source_catalog: str = "gaia_dr3_control_200",
    candidate_id_prefix: str = "CTRL",
    default_epoch_jyear: float = 2016.0,
    max_ruwe: float = 1.4,
    max_ipd_frac_multi_peak: float = 0.0,
    match_dec: bool = True,
) -> list[dict[str, Any]]:
    """Deterministically match ``n_controls`` unique FGK stars in ``(G, BP-RP, |b|, Dec)``."""
    if n_controls < 1:
        msg = "n_controls must be >= 1."
        raise ValueError(msg)

    raw_valid: list[tuple[str, tuple[float, float, float], float | None]] = []
    excluded: set[int] = set(exclude_source_ids or set())
    for idx, row in enumerate(targets):
        triple = _extract_feature_triple(row)
        if triple is None:
            continue
        cid = str(row.get("candidate_id") or f"TARGET_{idx + 1:03d}")
        raw_valid.append((cid, triple, _extract_dec(row)))
        for id_key in ("gaia_source_id", "source_id", "dr3_source_id", "dr4_source_id"):
            raw_sid = row.get(id_key)
            if raw_sid not in (None, ""):
                excluded.add(int(raw_sid))

    if not raw_valid:
        msg = "No valid target stars with finite (G, BP-RP, |b|) features."
        raise ValueError(msg)

    use_dec = match_dec and all(t[2] is not None for t in raw_valid)
    valid_targets: list[tuple[str, tuple[float, ...]]] = [
        (cid, (t[0], t[1], t[2], float(dec_val))) if (use_dec and dec_val is not None) else (cid, t)
        for cid, t, dec_val in raw_valid
    ]

    has_allwise_cols = any(
        any(k in raw for k in ("w1mpro", "w3mpro", "allwise_designation")) for raw in pool
    )

    # Deduplicate and filter clean pool stars deterministically by source_id.
    clean_pool: list[tuple[int, dict[str, Any], tuple[float, ...]]] = []
    seen_ids: set[int] = set()
    for raw in pool:
        sid_raw = raw.get("source_id") or raw.get("gaia_source_id") or raw.get("dr3_source_id")
        if sid_raw in (None, ""):
            continue
        sid = int(sid_raw)
        dr3_raw = raw.get("dr3_source_id")
        dr3_sid = int(dr3_raw) if dr3_raw not in (None, "") else None
        if sid in excluded or sid in seen_ids or (dr3_sid is not None and dr3_sid in excluded):
            continue
        triple = _extract_feature_triple(raw)
        ra = _finite_float(raw.get("ra") if "ra" in raw else raw.get("ra_deg"))
        dec = _extract_dec(raw)
        if triple is None or ra is None or dec is None:
            continue
        ruwe = _finite_float(raw.get("ruwe"))
        if ruwe is not None and ruwe >= max_ruwe:
            continue
        ipd = _finite_float(raw.get("ipd_frac_multi_peak"))
        if ipd is not None and ipd > max_ipd_frac_multi_peak:
            continue
        seen_ids.add(sid)
        feat: tuple[float, ...] = (triple[0], triple[1], triple[2], dec) if use_dec else triple
        clean_pool.append((sid, dict(raw), feat))

    if len(clean_pool) < n_controls:
        msg = (
            f"Control pool has only {len(clean_pool)} eligible unique stars; "
            f"need at least {n_controls}."
        )
        raise ValueError(msg)

    clean_pool.sort(key=lambda item: item[0])

    target_arr = np.array([t[1] for t in valid_targets], dtype=np.float64)
    scale_floor = FEATURE_SCALES_FLOOR_4D if use_dec else FEATURE_SCALES_FLOOR
    scales = np.maximum(
        np.std(target_arr, axis=0),
        np.array(scale_floor, dtype=np.float64),
    )
    pool_arr = np.array([p[2] for p in clean_pool], dtype=np.float64)

    n_targets = len(valid_targets)
    base_quota, remainder = divmod(n_controls, n_targets)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_targets).tolist()

    # Build deterministic slot schedule so every target gets balanced coverage.
    target_slots: list[int] = []
    for _ in range(base_quota):
        target_slots.extend(order)
    target_slots.extend(order[:remainder])

    used_mask = np.zeros(len(clean_pool), dtype=bool)
    matched: list[dict[str, Any]] = []

    for ctrl_idx, t_idx in enumerate(target_slots, start=1):
        target_id, t_feat = valid_targets[t_idx]
        t_vec = np.array(t_feat, dtype=np.float64)
        diff = (pool_arr - t_vec) / scales
        dists = np.linalg.norm(diff, axis=1)
        dists[used_mask] = np.inf
        best_pos = int(np.argmin(dists))
        used_mask[best_pos] = True

        sid, row, p_feat = clean_pool[best_pos]
        ra_val = float(row["ra"] if "ra" in row else row["ra_deg"])
        dec_val = float(row["dec"] if "dec" in row else row["dec_deg"])
        b_val = _finite_float(row.get("b") if "b" in row else row.get("b_deg"))
        l_val = _finite_float(row.get("l") if "l" in row else row.get("l_deg"))
        epoch_val = _finite_float(row.get("ref_epoch") or row.get("epoch_jyear"))
        record: dict[str, Any] = {
            "candidate_id": f"{candidate_id_prefix}_{ctrl_idx:03d}",
            "ra_deg": ra_val % 360.0,
            "dec_deg": dec_val,
            "source_catalog": source_catalog,
            "gaia_source_id": sid,
            "epoch_jyear": epoch_val if epoch_val is not None else default_epoch_jyear,
            "pmra_mas_yr": _finite_float(row.get("pmra") or row.get("pmra_mas_yr")),
            "pmdec_mas_yr": _finite_float(row.get("pmdec") or row.get("pmdec_mas_yr")),
            "parallax_mas": _finite_float(row.get("parallax") or row.get("parallax_mas")),
            "parallax_error_mas": _finite_float(
                row.get("parallax_error") or row.get("parallax_error_mas")
            ),
            "l_deg": l_val,
            "b_deg": b_val if b_val is not None else p_feat[2],
            "abs_b_deg": p_feat[2],
            "phot_g_mean_mag": p_feat[0],
            "bp_rp": p_feat[1],
            "ruwe": _finite_float(row.get("ruwe")),
            "ipd_frac_multi_peak": _finite_float(row.get("ipd_frac_multi_peak")),
            "phot_bp_rp_excess_factor": _compute_bp_rp_excess(row),
            "teff": _finite_float(row.get("teff") or row.get("teff_gspphot")),
            "logg": _finite_float(row.get("logg") or row.get("logg_gspphot")),
            "matched_target_id": target_id,
            "match_distance": float(dists[best_pos]),
            "delta_g": float(p_feat[0] - t_feat[0]),
            "delta_bp_rp": float(p_feat[1] - t_feat[1]),
            "delta_abs_b": float(p_feat[2] - t_feat[2]),
            "delta_dec": float(dec_val - t_feat[3]) if use_dec else None,
        }
        if has_allwise_cols:
            for col in _OPTIONAL_ALLWISE_FLOAT_COLS:
                record[col] = _finite_float(row.get(col))
            for col in _OPTIONAL_ALLWISE_STR_COLS:
                val = row.get(col)
                record[col] = str(val).strip() if val not in (None, "") else None
            if record["w3_snr"] is None:
                record["w3_snr"] = compute_w3_snr(record.get("w3mpro_error"))
            if record["w1_minus_w2"] is None:
                w1v, w2v = record.get("w1mpro"), record.get("w2mpro")
                if w1v is not None and w2v is not None:
                    record["w1_minus_w2"] = float(w1v - w2v)
            if record["w1_minus_w3"] is None:
                w1v, w3v = record.get("w1mpro"), record.get("w3mpro")
                if w1v is not None and w3v is not None:
                    record["w1_minus_w3"] = float(w1v - w3v)
        matched.append(record)

    return matched


def assign_stratified_splits(
    records: Sequence[Mapping[str, Any]],
    *,
    calibrate_count: int | None = None,
    seed: int = DEFAULT_CONTROL_SEED,
) -> list[dict[str, Any]]:
    """Deterministically assign stratified ``calibrate`` / ``validate`` splits."""
    n_total = len(records)
    target_cal = n_total // 2 if calibrate_count is None else calibrate_count
    if target_cal < 0 or target_cal > n_total:
        msg = f"calibrate_count ({target_cal}) must be between 0 and {n_total}."
        raise ValueError(msg)

    by_target: dict[str, list[int]] = {}
    for idx, row in enumerate(records):
        key = str(row.get("matched_target_id") or f"ROW_{idx:04d}")
        by_target.setdefault(key, []).append(idx)

    rng = np.random.default_rng(seed)
    cal_indices: set[int] = set()
    leftovers: list[int] = []

    for key in sorted(by_target):
        idxs = list(by_target[key])
        rng.shuffle(idxs)
        n_half = len(idxs) // 2
        cal_indices.update(idxs[:n_half])
        if len(idxs) % 2 == 1:
            leftovers.append(idxs[-1])

    rng.shuffle(leftovers)
    for idx in leftovers:
        if len(cal_indices) < target_cal:
            cal_indices.add(idx)

    # Adjust if non-50/50 calibrate_count was requested.
    if len(cal_indices) < target_cal:
        remaining = [i for i in range(n_total) if i not in cal_indices]
        rng.shuffle(remaining)
        for idx in remaining[: target_cal - len(cal_indices)]:
            cal_indices.add(idx)
    elif len(cal_indices) > target_cal:
        chosen = sorted(cal_indices)
        rng.shuffle(chosen)
        for idx in chosen[: len(cal_indices) - target_cal]:
            cal_indices.remove(idx)

    out: list[dict[str, Any]] = []
    for idx, row in enumerate(records):
        rec = dict(row)
        rec["split"] = "calibrate" if idx in cal_indices else "validate"
        out.append(rec)
    return out


def match_controls_with_split(
    targets: Sequence[Mapping[str, Any]],
    pool: Sequence[Mapping[str, Any]],
    *,
    n_controls: int = 500,
    calibrate_count: int = 250,
    seed: int = DEFAULT_CONTROL_SEED,
    exclude_source_ids: set[int] | None = None,
    source_catalog: str = "gaia_dr3_control_500",
    default_epoch_jyear: float = 2016.0,
) -> list[dict[str, Any]]:
    """Deterministically match ``n_controls`` clean FGK stars with stratified calibrate/validate."""
    matched = match_controls(
        targets,
        pool,
        n_controls=n_controls,
        seed=seed,
        exclude_source_ids=exclude_source_ids,
        source_catalog=source_catalog,
        candidate_id_prefix="CTRL",
        default_epoch_jyear=default_epoch_jyear,
        max_ruwe=1.4,
        max_ipd_frac_multi_peak=0.0,
    )
    return assign_stratified_splits(matched, calibrate_count=calibrate_count, seed=seed)


def match_excess_controls(
    targets: Sequence[Mapping[str, Any]],
    pool: Sequence[Mapping[str, Any]],
    *,
    n_controls: int = 150,
    min_w3_snr: float = 5.0,
    min_w1_w3_excess: float = 0.50,
    min_w1_minus_w2: float | None = 0.15,
    require_clean_wise_flags: bool = True,
    clean_locus: tuple[float, float] = DEFAULT_W1_W3_CLEAN_LOCUS,
    seed: int = DEFAULT_CONTROL_SEED + 1,
    exclude_source_ids: set[int] | None = None,
    source_catalog: str = "gaia_dr3_control_excess_150",
    default_epoch_jyear: float = 2016.0,
    max_ruwe: float = 1.4,
    max_ipd_frac_multi_peak: float = 2.0,
) -> list[dict[str, Any]]:
    """Match clean warm-excess FGK controls (cc_flags='0000', ext_flag<2, warm W1-W2 & W3)."""
    enriched_pool: list[dict[str, Any]] = []
    for raw in pool:
        if require_clean_wise_flags and not _is_clean_wise_flags(raw):
            continue
        w1 = _finite_float(raw.get("w1mpro"))
        w2 = _finite_float(raw.get("w2mpro"))
        w1_w2 = (w1 - w2) if (w1 is not None and w2 is not None) else None
        if min_w1_minus_w2 is not None and (w1_w2 is None or w1_w2 < min_w1_minus_w2):
            continue
        w3_snr, w1_w3, excess = compute_w1_w3_excess(raw, clean_locus=clean_locus)
        if w3_snr is None or w3_snr < min_w3_snr:
            continue
        if w1_w3 is None or excess is None or excess < min_w1_w3_excess:
            continue
        rec = dict(raw)
        rec["w3_snr"] = float(w3_snr)
        rec["w1_minus_w2"] = float(w1_w2) if w1_w2 is not None else None
        rec["w1_minus_w3"] = float(w1_w3)
        rec["w1_minus_w3_excess"] = float(excess)
        enriched_pool.append(rec)

    return match_controls(
        targets,
        enriched_pool,
        n_controls=n_controls,
        seed=seed,
        exclude_source_ids=exclude_source_ids,
        source_catalog=source_catalog,
        candidate_id_prefix="CTRLX",
        default_epoch_jyear=default_epoch_jyear,
        max_ruwe=max_ruwe,
        max_ipd_frac_multi_peak=max_ipd_frac_multi_peak,
    )


def evaluate_control_match_balance(
    targets: Sequence[Mapping[str, Any]],
    controls: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Compute two-sample KS statistics and median offsets in ``(G, BP-RP, |b|, Dec)``."""
    t_triples = [t for row in targets if (t := _extract_feature_triple(row)) is not None]
    c_triples = [t for row in controls if (t := _extract_feature_triple(row)) is not None]
    if not t_triples or not c_triples:
        msg = "Both targets and controls must contain valid (G, BP-RP, |b|) triples."
        raise ValueError(msg)

    t_arr = np.array(t_triples, dtype=np.float64)
    c_arr = np.array(c_triples, dtype=np.float64)
    names = ("g", "bp_rp", "abs_b")
    summary: dict[str, float] = {}
    for col_idx, name in enumerate(names):
        ks_res = ks_2samp(t_arr[:, col_idx], c_arr[:, col_idx])
        summary[f"ks_stat_{name}"] = float(ks_res.statistic)
        summary[f"ks_pvalue_{name}"] = float(ks_res.pvalue)
        summary[f"median_diff_{name}"] = float(
            np.median(c_arr[:, col_idx]) - np.median(t_arr[:, col_idx])
        )

    t_dec = [d for row in targets if (d := _extract_dec(row)) is not None]
    c_dec = [d for row in controls if (d := _extract_dec(row)) is not None]
    if t_dec and c_dec:
        t_dec_arr = np.array(t_dec, dtype=np.float64)
        c_dec_arr = np.array(c_dec, dtype=np.float64)
        ks_dec = ks_2samp(t_dec_arr, c_dec_arr)
        summary["ks_stat_dec"] = float(ks_dec.statistic)
        summary["ks_pvalue_dec"] = float(ks_dec.pvalue)
        summary["median_diff_dec"] = float(np.median(c_dec_arr) - np.median(t_dec_arr))
    return summary


def write_control_catalog(records: Sequence[Mapping[str, Any]], output_path: str | Path) -> Path:
    """Persist matched control stars to a deterministic Parquet catalog."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(list(records))
    df.write_parquet(out)
    return out


async def fetch_gaia_dr4_control_pool(
    client: SurveyClientProtocol,
    targets: Sequence[Mapping[str, Any]],
    *,
    pool_limit: int = 4000,
    maxrec: int = 5000,
    use_dr3_fallback: bool = False,
) -> SurveyPayload:
    """Fetch a clean FGK control pool from ESA Gaia DR4 TAP enforcing ``row_count < maxrec``."""
    if pool_limit >= maxrec:
        msg = f"pool_limit ({pool_limit}) must be strictly less than maxrec ({maxrec})."
        raise ValueError(msg)
    adql = build_gaia_dr4_control_pool_adql(
        targets,
        pool_limit=pool_limit,
        use_dr3_fallback=use_dr3_fallback,
    )
    payload = await client.query_tap(
        "gaia_dr4_control_pool",
        "gea.esac.esa.int",
        GAIA_DR4_TAP_ENDPOINT,
        adql,
        candidate_id="control_pool",
        maxrec=maxrec,
    )
    if payload.row_count >= maxrec and payload.status != FetchStatus.TRUNCATED_ABORT:
        warnings = [*payload.warnings, f"control_pool_truncated:row_count={payload.row_count}"]
        return payload.model_copy(
            update={"status": FetchStatus.TRUNCATED_ABORT, "warnings": warnings}
        )
    return payload


class GaiaDr4ControlSource:
    """``astrav.sources`` plugin yielding matched Gaia DR4 FGK control ``CandidateRecord`` rows."""

    name: str = "gaia_dr4_controls"

    def __init__(self, control_parquet: str | Path | None = None) -> None:
        self._control_parquet = Path(control_parquet) if control_parquet is not None else None

    def iter_candidates(self, manifest: SelectionManifest) -> Iterator[CandidateRecord]:
        """Yield validated ``CandidateRecord`` items from the matched control Parquet catalog."""
        raw_path = self._control_parquet or manifest.cuts.get("control_catalog_path")
        if raw_path is None:
            return
        path = Path(str(raw_path))
        df = pl.read_parquet(path)
        split_filter = manifest.cuts.get("control_split")
        if split_filter is not None and "split" in df.columns:
            df = df.filter(pl.col("split") == str(split_filter))
        reserved = {
            "candidate_id",
            "ra_deg",
            "dec_deg",
            "source_catalog",
            "gaia_source_id",
            "epoch_jyear",
            "pmra_mas_yr",
            "pmdec_mas_yr",
        }
        for row in df.iter_rows(named=True):
            gaia_raw = row.get("gaia_source_id")
            yield CandidateRecord(
                candidate_id=str(row["candidate_id"]),
                ra_deg=float(row["ra_deg"]),
                dec_deg=float(row["dec_deg"]),
                source_catalog=str(row.get("source_catalog") or manifest.manifest_id),
                gaia_source_id=int(gaia_raw) if gaia_raw is not None else None,
                epoch_jyear=float(row.get("epoch_jyear") or 2017.5),
                pmra_mas_yr=_finite_float(row.get("pmra_mas_yr")),
                pmdec_mas_yr=_finite_float(row.get("pmdec_mas_yr")),
                metadata={k: v for k, v in row.items() if k not in reserved and v is not None},
            )
