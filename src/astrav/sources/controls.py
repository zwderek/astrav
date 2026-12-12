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


def _extract_feature_triple(row: Mapping[str, Any]) -> tuple[float, float, float] | None:
    g_mag = _finite_float(row.get("phot_g_mean_mag"))
    bp_rp = _finite_float(row.get("bp_rp"))
    abs_b = _extract_abs_b(row)
    if g_mag is None or bp_rp is None or abs_b is None:
        return None
    return (g_mag, bp_rp, abs_b)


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


def build_gaia_dr4_control_pool_adql(
    targets: Sequence[Mapping[str, Any]],
    *,
    pool_limit: int = 4000,
    g_pad: float = 0.25,
    bp_rp_pad: float = 0.08,
    abs_b_pad: float = 2.0,
    max_ruwe: float = 1.4,
    min_parallax_snr: float = 5.0,
    mg_bounds: tuple[float, float] = (3.0, 7.5),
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

    g_min = min(g_vals) - g_pad
    g_max = max(g_vals) + g_pad
    bprp_min = min(bprp_vals) - bp_rp_pad
    bprp_max = max(bprp_vals) + bp_rp_pad
    abs_b_min = max(0.0, min(abs_b_vals) - abs_b_pad)
    abs_b_max = min(90.0, max(abs_b_vals) + abs_b_pad)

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
        f"AND g.ruwe < {max_ruwe:.3f} "
        "AND g.ipd_frac_multi_peak = 0 "
        f"AND g.parallax_over_error >= {min_parallax_snr:.2f} "
        "AND g.parallax > 0.1 "
        f"AND (g.phot_g_mean_mag + 5.0 * LOG10(g.parallax) - 10.0) "
        f"BETWEEN {mg_bounds[0]:.2f} AND {mg_bounds[1]:.2f} "
        f"{blended_filter}"
        "AND g.random_index BETWEEN 0 AND 1500000"
    )


def match_controls(
    targets: Sequence[Mapping[str, Any]],
    pool: Sequence[Mapping[str, Any]],
    *,
    n_controls: int = 200,
    seed: int = DEFAULT_CONTROL_SEED,
    exclude_source_ids: set[int] | None = None,
    source_catalog: str = "gaia_dr4_control_200",
    default_epoch_jyear: float = 2017.5,
) -> list[dict[str, Any]]:
    """Deterministically match ``n_controls`` unique FGK stars in (G, BP-RP, |b|)."""
    if n_controls < 1:
        msg = "n_controls must be >= 1."
        raise ValueError(msg)

    valid_targets: list[tuple[str, tuple[float, float, float]]] = []
    excluded: set[int] = set(exclude_source_ids or set())
    for idx, row in enumerate(targets):
        triple = _extract_feature_triple(row)
        if triple is None:
            continue
        cid = str(row.get("candidate_id") or f"TARGET_{idx + 1:03d}")
        valid_targets.append((cid, triple))
        raw_sid = row.get("gaia_source_id") or row.get("source_id")
        if raw_sid not in (None, ""):
            excluded.add(int(raw_sid))

    if not valid_targets:
        msg = "No valid target stars with finite (G, BP-RP, |b|) features."
        raise ValueError(msg)

    # Deduplicate and filter clean pool stars deterministically by source_id.
    clean_pool: list[tuple[int, dict[str, Any], tuple[float, float, float]]] = []
    seen_ids: set[int] = set()
    for raw in pool:
        sid_raw = raw.get("source_id") or raw.get("gaia_source_id")
        if sid_raw in (None, ""):
            continue
        sid = int(sid_raw)
        if sid in excluded or sid in seen_ids:
            continue
        triple = _extract_feature_triple(raw)
        ra = _finite_float(raw.get("ra") if "ra" in raw else raw.get("ra_deg"))
        dec = _finite_float(raw.get("dec") if "dec" in raw else raw.get("dec_deg"))
        if triple is None or ra is None or dec is None:
            continue
        ruwe = _finite_float(raw.get("ruwe"))
        if ruwe is not None and ruwe >= 1.4:
            continue
        ipd = _finite_float(raw.get("ipd_frac_multi_peak"))
        if ipd is not None and ipd > 0.0:
            continue
        seen_ids.add(sid)
        clean_pool.append((sid, dict(raw), triple))

    if len(clean_pool) < n_controls:
        msg = (
            f"Control pool has only {len(clean_pool)} eligible unique stars; "
            f"need at least {n_controls}."
        )
        raise ValueError(msg)

    clean_pool.sort(key=lambda item: item[0])

    target_arr = np.array([t[1] for t in valid_targets], dtype=np.float64)
    scales = np.maximum(
        np.std(target_arr, axis=0),
        np.array(FEATURE_SCALES_FLOOR, dtype=np.float64),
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
        matched.append(
            {
                "candidate_id": f"CTRL_{ctrl_idx:03d}",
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
            }
        )

    return matched


def evaluate_control_match_balance(
    targets: Sequence[Mapping[str, Any]],
    controls: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Compute two-sample KS statistics and median offsets in (G, BP-RP, |b|)."""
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
