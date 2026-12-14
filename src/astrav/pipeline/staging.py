"""Plane A -> Plane B batch staging and execution helpers."""

from __future__ import annotations

import json
import math
import shutil
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from pydantic import BaseModel, ConfigDict, Field

from astrav.core.ports import ArtifactStore, SandboxRunner
from astrav.core.schemas import (
    CandidateRecord,
    EvidencePacket,
    FetchStatus,
    SandboxBatchRequest,
    SurveyPayload,
)
from astrav.guardrails import (
    ASTROMETRY_FILE,
    BATCH_MANIFEST_FILE,
    BLEND_FILE,
    CUTOUT_SUFFIX,
    PHOTOMETRY_FILE,
    VARIABILITY_FILE,
)
from astrav.guardrails.astrometry import (
    AstrometryPayload,
    EpochPropagationInput,
    propagate_epoch,
)
from astrav.guardrails.blends import BlendInput
from astrav.guardrails.cutouts import (
    DEFAULT_OPTICAL_MIN_FLUX_RATIO,
    DEFAULT_OPTICAL_OUTER_RADIUS_ARCSEC,
    MAX_CUTOUT_SIDE_PX,
    detect_optical_secondary_peaks,
    infer_pixel_scale_arcsec,
    is_radio_band,
    load_cutout,
)
from astrav.guardrails.photometry import (
    MAG_TO_FLUX_ERR_FACTOR,
    ColorLocusTable,
    convert_magnitude_point,
    score_color_locus_excess,
)
from astrav.guardrails.variability import VariabilityPayload
from astrav.pipeline.calibration import CalibrationReference, load_calibration_reference
from astrav.stores.artifacts import LocalArtifactStore, _uri_to_local_path
from astrav.surveys.builtin.legacy import TIER_RESOLUTION_ARCSEC
from astrav.surveys.http_archive import has_fits_magic

COVERAGE_FILE = "coverage.json"
SUB_SOURCE_HEALTH_FILE = "sub_source_health.json"
SUB_SOURCE_HEALTH_GATE_FILE = "sub_source_health_gate.json"
DEFAULT_MAX_SUB_SOURCE_FAILURE_RATE = 0.20

ALL_MODALITIES: tuple[str, ...] = (
    "astrometry",
    "photometry",
    "optical_deblending",
    "radio",
    "vetting",
)
REQUIRED_VETO_MODALITIES: tuple[str, ...] = (
    "astrometry",
    "photometry",
    "optical_deblending",
    "radio",
)

_ALL_STATUS_KEYS: tuple[str, ...] = (
    FetchStatus.OK.value,
    FetchStatus.EMPTY_VERIFIED.value,
    FetchStatus.TIMEOUT_UNVERIFIED.value,
    FetchStatus.CLIENT_ERROR.value,
    FetchStatus.TRUNCATED_ABORT.value,
)
_VALID_FETCH_STATUSES: frozenset[str] = frozenset(s.value for s in FetchStatus)
_UNVERIFIED_STATUS_STRINGS: frozenset[str] = frozenset(
    {
        FetchStatus.TIMEOUT_UNVERIFIED.value,
        FetchStatus.CLIENT_ERROR.value,
        FetchStatus.TRUNCATED_ABORT.value,
    }
)
_OPTICAL_EUCLID_BAND_TO_TIER: dict[str, str] = {
    "euclid_vis": "euclid_dr1",
    "ls_dr10": "legacy_dr10",
    "decaps2": "decaps2",
    "panstarrs1": "panstarrs1",
}
_STAGED_BAND_RESOLUTION_ARCSEC: dict[str, float] = {
    "euclid_vis": TIER_RESOLUTION_ARCSEC["euclid_dr1"],
    "vhs_nir": TIER_RESOLUTION_ARCSEC["vhs_ukidss"],
    "ukidss_nir": TIER_RESOLUTION_ARCSEC["vhs_ukidss"],
    "ls_dr10": TIER_RESOLUTION_ARCSEC["legacy_dr10"],
    "decaps2": TIER_RESOLUTION_ARCSEC["decaps2"],
    "panstarrs1": TIER_RESOLUTION_ARCSEC["panstarrs1"],
    "nir": TIER_RESOLUTION_ARCSEC["2mass"],
}
_OPTICAL_EUCLID_BANDS: frozenset[str] = frozenset({*_OPTICAL_EUCLID_BAND_TO_TIER, "optical"})
_RADIO_BANDS: frozenset[str] = frozenset({"vlass", "racs", "lotss", "radio"})

SURVEY_STAGE_ORDER: tuple[str, ...] = (
    "gaia_dr4",
    "neowise",
    "legacy_dr10",
    "radio_cutout",
    "vetting",
)

# Gaia DR3/DR4 Vega photometric zero points (Riello et al. 2021, A&A 649, A3).
_GAIA_BP_VEGA_ZP = 25.3385
_GAIA_RP_VEGA_ZP = 24.7479
_ALLWISE_EPOCH_JYEAR = 2010.5
_MIN_MAG_ERR_FLOOR = 0.02
_DEFAULT_WISE_MAG_ERR = 0.05
_DEFAULT_2MASS_MAG_ERR = 0.03

_BAND_WAVELENGTH_UM: dict[str, float] = {
    "GAIA_BP": 0.511,
    "GAIA_G": 0.622,
    "GAIA_RP": 0.777,
    "2MASS_J": 1.235,
    "2MASS_H": 1.662,
    "2MASS_KS": 2.159,
    "WISE_W1": 3.368,
    "WISE_W2": 4.618,
    "WISE_W3": 12.082,
    "WISE_W4": 22.194,
}


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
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


def _finite_int(val: Any) -> int | None:
    num = _finite_float(val)
    if num is None:
        return None
    rounded = round(num)
    return rounded if math.isclose(num, float(rounded), abs_tol=1e-6) else None


def _as_dict(val: Any) -> dict[str, Any]:
    return dict(val) if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    return list(val) if isinstance(val, list) else []


def _first_record(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {}
    recs = payload.get("records")
    if isinstance(recs, list) and recs and isinstance(recs[0], dict):
        return dict(recs[0])
    return {}


def _read_raw_payload(
    artifact_store: ArtifactStore,
    run_id: str,
    candidate_id: str,
    plugin_name: str,
) -> dict[str, Any] | None:
    rel = f"{candidate_id}/raw/{plugin_name}.json"
    uri = artifact_store.resolve_uri(run_id, rel)
    if not artifact_store.exists(uri):
        return None
    return artifact_store.read_json(uri)


def _vega_point(band: str, mag: float, mag_err: float) -> dict[str, Any] | None:
    wav_um = _BAND_WAVELENGTH_UM[band]
    eff_err = max(_MIN_MAG_ERR_FLOOR, mag_err)
    try:
        conv = convert_magnitude_point(
            band=band,
            wavelength_um=wav_um,
            mag=mag,
            mag_err=eff_err,
            mag_system="Vega",
        )
    except ValueError:
        return None
    return {
        "band": band,
        "wavelength_um": wav_um,
        "flux_mjy": round(conv.flux_mjy, 6),
        "flux_err_mjy": round(max(1e-6, conv.flux_err_mjy), 6),
    }


def _flux_to_vega_mag_and_err(
    flux: float | None,
    flux_err: float | None,
    zp: float,
) -> tuple[float | None, float]:
    if flux is None or flux <= 0.0:
        return None, 0.03
    mag = -2.5 * math.log10(flux) + zp
    if flux_err is not None and flux_err > 0.0:
        err = max(_MIN_MAG_ERR_FLOOR, (2.5 / math.log(10.0)) * (flux_err / flux))
    else:
        err = 0.03
    return mag, err


def _is_wise_detection(ph_qual: str | None, band_idx: int, mag_err: float | None) -> bool:
    """Return True when WISE band ``band_idx`` (0..3) is a real detection, not an upper limit."""
    if mag_err is not None and mag_err > 0.0:
        return True
    if ph_qual is None or len(ph_qual) <= band_idx:
        # Synthetic/unit-test payloads without ph_qual treat provided magnitudes as detections.
        return True
    code = ph_qual[band_idx].upper()
    return code not in ("U", "X")


def _extract_photometry_from_surveys(
    candidate: CandidateRecord,
    payloads_by_plugin: Mapping[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Synthesize broadband SED points across Gaia DR4, 2MASS, and AllWISE/NEOWISE."""
    meta = candidate.metadata
    gaia_rec = _first_record(payloads_by_plugin.get("gaia_dr4"))
    neo_rec = _first_record(payloads_by_plugin.get("neowise"))
    allwise = _as_dict(neo_rec.get("allwise"))
    lc_stats = _as_dict(neo_rec.get("lightcurve_stats"))

    points_by_band: dict[str, dict[str, Any]] = {}

    def _add(band: str, mag: float | None, err: float | None, default_err: float) -> None:
        if band in points_by_band or mag is None:
            return
        pt = _vega_point(band, mag, err if (err is not None and err > 0.0) else default_err)
        if pt is not None:
            points_by_band[band] = pt

    # 1. Gaia G, BP, RP (direct magnitude -> Gaia photo-electron flux -> (G, BP-RP) fallback).
    g_mag = _finite_float(gaia_rec.get("phot_g_mean_mag")) or _finite_float(
        meta.get("phot_g_mean_mag")
    )
    g_err = _finite_float(gaia_rec.get("phot_g_mean_mag_error")) or _finite_float(
        meta.get("phot_g_mean_mag_error")
    )
    _add("GAIA_G", g_mag, g_err, _MIN_MAG_ERR_FLOOR)

    bp_mag = _finite_float(gaia_rec.get("phot_bp_mean_mag")) or _finite_float(
        meta.get("phot_bp_mean_mag")
    )
    bp_err = _finite_float(gaia_rec.get("phot_bp_mean_mag_error")) or _finite_float(
        meta.get("phot_bp_mean_mag_error")
    )
    if bp_mag is None:
        bp_mag, bp_err_f = _flux_to_vega_mag_and_err(
            _finite_float(gaia_rec.get("phot_bp_mean_flux"))
            or _finite_float(meta.get("phot_bp_mean_flux")),
            _finite_float(gaia_rec.get("phot_bp_mean_flux_error")),
            _GAIA_BP_VEGA_ZP,
        )
        bp_err = bp_err or bp_err_f

    rp_mag = _finite_float(gaia_rec.get("phot_rp_mean_mag")) or _finite_float(
        meta.get("phot_rp_mean_mag")
    )
    rp_err = _finite_float(gaia_rec.get("phot_rp_mean_mag_error")) or _finite_float(
        meta.get("phot_rp_mean_mag_error")
    )
    if rp_mag is None:
        rp_mag, rp_err_f = _flux_to_vega_mag_and_err(
            _finite_float(gaia_rec.get("phot_rp_mean_flux"))
            or _finite_float(meta.get("phot_rp_mean_flux")),
            _finite_float(gaia_rec.get("phot_rp_mean_flux_error")),
            _GAIA_RP_VEGA_ZP,
        )
        rp_err = rp_err or rp_err_f

    bp_rp = _finite_float(gaia_rec.get("bp_rp")) or _finite_float(meta.get("bp_rp"))
    if bp_mag is None and rp_mag is None and g_mag is not None and bp_rp is not None:
        bp_mag = g_mag + 0.35 * bp_rp
        rp_mag = bp_mag - bp_rp
        bp_err = 0.05
        rp_err = 0.05

    _add("GAIA_BP", bp_mag, bp_err, 0.03)
    _add("GAIA_RP", rp_mag, rp_err, 0.03)

    # 2. 2MASS NIR J, H, Ks (from AllWISE cross-match, Gaia/Vetting records, or catalog metadata).
    for band, mag_keys, err_keys in (
        ("2MASS_J", ("j_m", "j_m_2mass"), ("j_msigcom", "j_msig_2mass", "j_m_error")),
        ("2MASS_H", ("h_m", "h_m_2mass"), ("h_msigcom", "h_msig_2mass", "h_m_error")),
        (
            "2MASS_KS",
            ("ks_m", "k_m", "k_m_2mass"),
            ("ks_msigcom", "k_msigcom", "k_msig_2mass", "ks_m_error"),
        ),
    ):
        m_val: float | None = None
        e_val: float | None = None
        for source in (allwise, neo_rec, gaia_rec, meta):
            if m_val is None:
                for mk in mag_keys:
                    m_val = _finite_float(source.get(mk))
                    if m_val is not None:
                        break
            if e_val is None:
                for ek in err_keys:
                    e_val = _finite_float(source.get(ek))
                    if e_val is not None:
                        break
        _add(band, m_val, e_val, _DEFAULT_2MASS_MAG_ERR)

    # 3. AllWISE / NEOWISE W1-W4 (skipping W3/W4 95% upper limits marked ph_qual == 'U'/'X').
    raw_ph_qual = neo_rec.get("ph_qual") or allwise.get("ph_qual") or meta.get("ph_qual")
    ph_qual = (
        str(raw_ph_qual).strip() if isinstance(raw_ph_qual, str) and raw_ph_qual.strip() else None
    )

    wise_specs = (
        (
            "WISE_W1",
            0,
            "w1mpro",
            "w1sigmpro",
            "w1mpro_error",
            "w1_weighted_mean_mag",
            "unwise_w1_mag",
        ),
        (
            "WISE_W2",
            1,
            "w2mpro",
            "w2sigmpro",
            "w2mpro_error",
            "w2_weighted_mean_mag",
            "unwise_w2_mag",
        ),
        ("WISE_W3", 2, "w3mpro", "w3sigmpro", "w3mpro_error", None, None),
        ("WISE_W4", 3, "w4mpro", "w4sigmpro", "w4mpro_error", None, None),
    )
    for band, idx, m_key, sig_key, meta_err_key, lc_key, unwise_key in wise_specs:
        w_mag = (
            _finite_float(neo_rec.get(m_key))
            or _finite_float(allwise.get(m_key))
            or (_finite_float(lc_stats.get(lc_key)) if lc_key is not None else None)
            or _finite_float(meta.get(m_key))
            or (_finite_float(meta.get(unwise_key)) if unwise_key is not None else None)
        )
        w_err = (
            _finite_float(allwise.get(sig_key))
            or _finite_float(neo_rec.get(sig_key))
            or _finite_float(meta.get(sig_key))
            or _finite_float(meta.get(meta_err_key))
        )
        if w_mag is not None and _is_wise_detection(ph_qual, idx, w_err):
            _add(band, w_mag, w_err, _DEFAULT_WISE_MAG_ERR)

    # Fallback scan over any additional unrecognized raw payload records.
    for payload in payloads_by_plugin.values():
        records = payload.get("records", [])
        if not isinstance(records, list):
            continue
        for rec in records:
            if not isinstance(rec, dict):
                continue
            for col, band in (
                ("phot_g_mean_mag", "GAIA_G"),
                ("phot_bp_mean_mag", "GAIA_BP"),
                ("phot_rp_mean_mag", "GAIA_RP"),
                ("w1mpro", "WISE_W1"),
                ("w2mpro", "WISE_W2"),
                ("w3mpro", "WISE_W3"),
                ("w4mpro", "WISE_W4"),
            ):
                if band not in points_by_band:
                    val = _finite_float(rec.get(col))
                    if val is not None and (
                        not band.startswith("WISE_W")
                        or _is_wise_detection(ph_qual, int(band[-1]) - 1, None)
                    ):
                        _add(band, val, None, _DEFAULT_WISE_MAG_ERR)

    return sorted(
        points_by_band.values(), key=lambda p: (float(p["wavelength_um"]), str(p["band"]))
    )


def _estimate_excess_flux_mjy(
    candidate: CandidateRecord,
    phot_points: Sequence[Mapping[str, Any]],
) -> tuple[float, bool]:
    """Return ``(excess_flux_mjy, has_measured_excess)`` for W3/W4 Hot DOG blend priors."""
    explicit = _finite_float(candidate.metadata.get("excess_flux_mjy"))
    if explicit is not None and 1.0e-6 <= explicit <= 1.0e7:
        return explicit, True

    by_band = {
        str(pt["band"]): float(pt["flux_mjy"])
        for pt in phot_points
        if "band" in pt and "flux_mjy" in pt
    }
    ref_flux = by_band.get("WISE_W1") or by_band.get("2MASS_KS")
    ref_lam = 3.368 if "WISE_W1" in by_band else (2.159 if "2MASS_KS" in by_band else None)

    excess_candidates: list[float] = []
    for ir_band, ir_lam in (("WISE_W4", 22.194), ("WISE_W3", 12.082)):
        ir_flux = by_band.get(ir_band)
        if ir_flux is None:
            continue
        if ref_flux is not None and ref_lam is not None:
            rj_phot = ref_flux * ((ref_lam / ir_lam) ** 2)
            excess_candidates.append(max(0.0, ir_flux - rj_phot))
        else:
            excess_candidates.append(max(0.0, ir_flux))

    if excess_candidates:
        best = max(excess_candidates)
        if best >= 1.0e-4:
            return min(round(best, 6), 1.0e7), True
    return 0.25, False


def _angular_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1 = math.radians(ra1), math.radians(dec1)
    r2, d2 = math.radians(ra2), math.radians(dec2)
    sin_d = math.sin((d2 - d1) / 2.0)
    sin_r = math.sin((r2 - r1) / 2.0)
    a = sin_d * sin_d + math.cos(d1) * math.cos(d2) * sin_r * sin_r
    c = 2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))
    return math.degrees(c) * 3600.0


def _build_astrometry_payload(
    candidate: CandidateRecord,
    payloads_by_plugin: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build validated Plane B ``astrometry.json`` payload from Gaia DR4 and Vetting records."""
    meta = candidate.metadata
    gaia_rec = _first_record(payloads_by_plugin.get("gaia_dr4"))
    vet_rec = _first_record(payloads_by_plugin.get("vetting"))

    ref_epoch = _finite_float(gaia_rec.get("ref_epoch")) or candidate.epoch_jyear
    if not (1900.0 <= ref_epoch <= 2100.0):
        ref_epoch = 2016.0

    pmra = _finite_float(gaia_rec.get("pmra"))
    if pmra is None:
        pmra = candidate.pmra_mas_yr
    pmdec = _finite_float(gaia_rec.get("pmdec"))
    if pmdec is None:
        pmdec = candidate.pmdec_mas_yr

    rv = _finite_float(gaia_rec.get("radial_velocity")) or _finite_float(
        meta.get("radial_velocity_km_s")
    )
    if rv is None:
        simbad = _as_dict(vet_rec.get("simbad"))
        matches = _as_list(simbad.get("matches"))
        if matches and isinstance(matches[0], dict):
            rv = _finite_float(matches[0].get("rvz_radvel"))

    parallax = _finite_float(gaia_rec.get("parallax"))
    if parallax is None:
        parallax = _finite_float(meta.get("parallax_mas"))
    parallax_err = _finite_float(gaia_rec.get("parallax_error"))
    if parallax_err is None:
        parallax_err = _finite_float(meta.get("parallax_error_mas"))

    raw_astro: dict[str, Any] = {
        "epoch_jyear": ref_epoch,
        "target_epoch_jyear": _ALLWISE_EPOCH_JYEAR,
    }
    if pmra is not None and -20000.0 <= pmra <= 20000.0:
        raw_astro["pmra_mas_yr"] = round(pmra, 6)
    if pmdec is not None and -20000.0 <= pmdec <= 20000.0:
        raw_astro["pmdec_mas_yr"] = round(pmdec, 6)
    if rv is not None and -5000.0 <= rv <= 5000.0:
        raw_astro["radial_velocity_km_s"] = round(rv, 4)
    if parallax is not None and -1000.0 <= parallax <= 1000.0:
        raw_astro["parallax_mas"] = round(parallax, 6)
    if parallax_err is not None and 0.0 < parallax_err <= 1000.0:
        raw_astro["parallax_error_mas"] = round(parallax_err, 6)

    for prefix in ("geo", "photogeo"):
        lo = _finite_float(gaia_rec.get(f"r_lo_{prefix}_pc") or meta.get(f"r_lo_{prefix}_pc"))
        med = _finite_float(gaia_rec.get(f"r_med_{prefix}_pc") or meta.get(f"r_med_{prefix}_pc"))
        hi = _finite_float(gaia_rec.get(f"r_hi_{prefix}_pc") or meta.get(f"r_hi_{prefix}_pc"))
        if (
            med is not None
            and med > 0.0
            and (lo is None or (0.0 < lo <= med))
            and (hi is None or hi >= med)
        ):
            raw_astro[f"r_med_{prefix}_pc"] = round(med, 4)
            if lo is not None:
                raw_astro[f"r_lo_{prefix}_pc"] = round(lo, 4)
            if hi is not None:
                raw_astro[f"r_hi_{prefix}_pc"] = round(hi, 4)

    validated = AstrometryPayload.model_validate(raw_astro)
    return validated.model_dump(mode="json", exclude_none=True)


def _normalize_wise_cc_flags(raw_val: Any) -> str | None:
    if raw_val is None:
        return None
    text = str(raw_val).strip()
    if text == "0":
        return "0000"
    return text if len(text) == 4 else None


def _resolve_verified_deblending_resolution(
    leg_rec: Mapping[str, Any],
    staged_bands: set[str],
) -> float | None:
    """Return deblending resolution (arcsec) computed strictly from finite staged cutouts."""
    verified_opt = staged_bands & _OPTICAL_EUCLID_BANDS
    if not verified_opt:
        return None

    band_resolutions = [
        _STAGED_BAND_RESOLUTION_ARCSEC[band]
        for band in staged_bands
        if band in _STAGED_BAND_RESOLUTION_ARCSEC
    ]
    if band_resolutions:
        return round(min(band_resolutions), 4)

    # Generic "optical" band fallback (reject < 0.5" space resolutions without euclid_vis).
    raw_res = _finite_float(leg_rec.get("deblending_resolution_arcsec"))
    if raw_res is not None and 0.5 <= raw_res <= 60.0:
        return round(raw_res, 4)
    return 1.1


def _resolve_candidate_bp_rp(
    candidate: CandidateRecord,
    payloads_by_plugin: Mapping[str, Mapping[str, Any]],
) -> float | None:
    gaia_rec = _first_record(payloads_by_plugin.get("gaia_dr4"))
    bp_rp = _finite_float(gaia_rec.get("bp_rp"))
    if bp_rp is None:
        bp_rp = _finite_float(candidate.metadata.get("bp_rp"))
    if bp_rp is not None and -1.0 <= bp_rp <= 6.0:
        return bp_rp
    return None


def _resolve_candidate_g_mag(
    candidate: CandidateRecord,
    payloads_by_plugin: Mapping[str, Mapping[str, Any]],
) -> float | None:
    gaia_rec = _first_record(payloads_by_plugin.get("gaia_dr4"))
    g_mag = _finite_float(gaia_rec.get("phot_g_mean_mag"))
    if g_mag is None:
        g_mag = _finite_float(candidate.metadata.get("phot_g_mean_mag"))
    if g_mag is not None and -5.0 <= g_mag <= 30.0:
        return g_mag
    return None


def _normalize_wise_ph_qual(raw_val: Any) -> str | None:
    if not isinstance(raw_val, str):
        return None
    cleaned = raw_val.strip().upper()
    return cleaned if len(cleaned) == 4 else None


def _extract_simbad_otype(vet_rec: Mapping[str, Any], meta: Mapping[str, Any]) -> str | None:
    otypes = _as_list(vet_rec.get("simbad_otypes"))
    tokens: list[str] = [str(item).strip() for item in otypes if str(item).strip()]
    if not tokens:
        simbad = _as_dict(vet_rec.get("simbad"))
        for match in _as_list(simbad.get("matches")):
            if isinstance(match, Mapping):
                ot = str(match.get("otype") or match.get("otype_txt") or "").strip()
                if ot and ot not in tokens:
                    tokens.append(ot)
    if not tokens:
        direct = vet_rec.get("simbad_otype") or meta.get("simbad_otype")
        if isinstance(direct, str) and direct.strip():
            tokens.append(direct.strip())
    if not tokens:
        return None
    acc: list[str] = []
    cur_len = 0
    for tok in tokens:
        add_len = len(tok) if not acc else len(tok) + 1
        if cur_len + add_len > 64:
            break
        acc.append(tok)
        cur_len += add_len
    return "|".join(acc) if acc else tokens[0][:64]


def _is_optical_cutout_band_name(band: str) -> bool:
    low = band.strip().lower()
    if "resid" in low or is_radio_band(low):
        return False
    wise_tokens = ("wise", "unwise", "allwise", "neowise", "w1", "w2", "w3", "w4")
    return not any(tok == low or tok in low.split("_") or "wise" in low for tok in wise_tokens)


def _compute_calibrated_excess_diagnostics(
    candidate: CandidateRecord,
    phot_points: Sequence[Mapping[str, Any]],
    *,
    bp_rp: float | None,
    color_locus: ColorLocusTable,
) -> dict[str, Any]:
    """Compute band-specific calibrated IR excess flux, error, SNR, and W3 excess SNR."""
    locus_res = score_color_locus_excess(
        phot_points,
        bp_rp=bp_rp,
        color_locus=color_locus,
    )
    obs_by_band: dict[str, tuple[float, float]] = {}
    for pt in phot_points:
        b_name = str(pt.get("band", "")).strip().upper()
        f_val = _finite_float(pt.get("flux_mjy"))
        e_val = _finite_float(pt.get("flux_err_mjy"))
        if b_name and f_val is not None and f_val > 0.0 and e_val is not None and e_val > 0.0:
            obs_by_band[b_name] = (f_val, e_val)

    out: dict[str, Any] = {}
    if locus_res.w3_excess_snr is not None and math.isfinite(locus_res.w3_excess_snr):
        out["w3_excess_snr"] = round(float(locus_res.w3_excess_snr), 6)

    if locus_res.bp_rp is None or not locus_res.phot_expected_flux_mjy:
        exc_mjy, has_exc = _estimate_excess_flux_mjy(candidate, phot_points)
        out["excess_flux_mjy"] = exc_mjy
        out["has_measured_excess"] = has_exc
        return out

    knot = color_locus.interpolate(locus_res.bp_rp)
    band_candidates: list[tuple[str, float, float, float]] = []
    for canon, short_band, loc_sig in (
        ("WISE_W3", "W3", knot.w1_w3_sigma),
        ("WISE_W4", "W4", knot.w1_w3_sigma),
        ("WISE_W2", "W2", knot.ks_w2_sigma),
        ("WISE_W1", "W1", knot.ks_w1_sigma),
    ):
        if canon not in obs_by_band or canon not in locus_res.phot_expected_flux_mjy:
            continue
        obs_f, obs_e = obs_by_band[canon]
        phot_f = float(locus_res.phot_expected_flux_mjy[canon])
        exc_f = obs_f - phot_f
        phot_e = phot_f * MAG_TO_FLUX_ERR_FACTOR * loc_sig
        tot_e = max(1.0e-6, math.hypot(obs_e, phot_e))
        snr = exc_f / tot_e
        band_candidates.append((short_band, exc_f, tot_e, snr))

    if not band_candidates:
        exc_mjy, has_exc = _estimate_excess_flux_mjy(candidate, phot_points)
        out["excess_flux_mjy"] = exc_mjy
        out["has_measured_excess"] = has_exc
        return out

    chosen = next(
        (item for item in band_candidates if item[3] >= 3.0 and item[1] >= 1.0e-4),
        None,
    )
    if chosen is None:
        chosen = max(band_candidates, key=lambda item: item[3])

    short_band, exc_f, tot_e, snr = chosen
    has_exc = exc_f >= 1.0e-4
    clamped_flux = min(max(1.0e-6, round(max(exc_f, 1.0e-6), 6)), 1.0e7)
    out.update(
        {
            "excess_flux_mjy": clamped_flux,
            "has_measured_excess": has_exc,
            "excess_flux_err_mjy": round(tot_e, 6),
            "excess_snr": round(snr, 6),
            "excess_band": short_band,
        }
    )
    return out


def _build_variability_payload(
    candidate: CandidateRecord,
    payloads_by_plugin: Mapping[str, Mapping[str, Any]],
    *,
    calibration_ref: CalibrationReference | None = None,
) -> dict[str, Any] | None:
    """Build optional Plane B ``variability.json`` from NEOWISE, Gaia DR4, and frozen controls."""
    meta = candidate.metadata
    gaia_rec = _first_record(payloads_by_plugin.get("gaia_dr4"))
    neo_rec = _first_record(payloads_by_plugin.get("neowise"))
    lc_stats = _as_dict(neo_rec.get("lightcurve_stats"))

    raw_var: dict[str, Any] = {}

    stetson_j = _finite_float(neo_rec.get("stetson_j_w1_w2"))
    if stetson_j is None:
        stetson_j = _finite_float(lc_stats.get("stetson_j_w1_w2"))
    if stetson_j is not None:
        raw_var["stetson_j_w1_w2"] = round(stetson_j, 6)

    w1_slope = _finite_float(neo_rec.get("w1_slope_mag_yr"))
    if w1_slope is None:
        w1_slope = _finite_float(lc_stats.get("w1_slope_mag_yr"))
    if w1_slope is not None:
        raw_var["w1_slope_mag_yr"] = round(w1_slope, 6)

    w2_slope = _finite_float(neo_rec.get("w2_slope_mag_yr"))
    if w2_slope is None:
        w2_slope = _finite_float(lc_stats.get("w2_slope_mag_yr"))
    if w2_slope is not None:
        raw_var["w2_slope_mag_yr"] = round(w2_slope, 6)

    baseline = _finite_float(lc_stats.get("baseline_years"))
    if baseline is None:
        baseline = _finite_float(neo_rec.get("baseline_years"))
    if baseline is not None and 0.0 <= baseline <= 50.0:
        raw_var["baseline_years"] = round(baseline, 4)

    n_clean = _finite_int(lc_stats.get("n_epochs_clean"))
    if n_clean is None:
        n_clean = _finite_int(neo_rec.get("n_epochs_clean"))
    if n_clean is not None and n_clean >= 0:
        raw_var["n_epochs_clean"] = n_clean

    n_paired = _finite_int(lc_stats.get("n_paired_epochs"))
    if n_paired is None:
        n_paired = _finite_int(neo_rec.get("n_paired_epochs"))
    if n_paired is not None and n_paired >= 0:
        raw_var["n_paired_epochs"] = n_paired

    raw_gflag = gaia_rec.get("gaia_phot_variable_flag") or gaia_rec.get("phot_variable_flag")
    if isinstance(raw_gflag, str) and raw_gflag.strip():
        raw_var["gaia_phot_variable_flag"] = raw_gflag.strip()[:64]

    if "has_vari_eclipsing_binary" in gaia_rec:
        raw_var["gaia_vari_eclipsing_binary"] = bool(gaia_rec["has_vari_eclipsing_binary"])
    elif "gaia_vari_eclipsing_binary" in gaia_rec:
        raw_var["gaia_vari_eclipsing_binary"] = bool(gaia_rec["gaia_vari_eclipsing_binary"])

    if "has_vari_rotation_modulation" in gaia_rec:
        raw_var["gaia_vari_rotation_modulation"] = bool(gaia_rec["has_vari_rotation_modulation"])
    elif "gaia_vari_rotation_modulation" in gaia_rec:
        raw_var["gaia_vari_rotation_modulation"] = bool(gaia_rec["gaia_vari_rotation_modulation"])

    for vw_bool_key in ("varwise_is_eb",):
        if vw_bool_key in neo_rec and neo_rec[vw_bool_key] is not None:
            raw_var[vw_bool_key] = bool(neo_rec[vw_bool_key])
        elif vw_bool_key in meta and meta[vw_bool_key] is not None:
            raw_var[vw_bool_key] = bool(meta[vw_bool_key])

    vw_cls = neo_rec.get("varwise_class") or meta.get("varwise_class")
    if isinstance(vw_cls, str) and vw_cls.strip():
        raw_var["varwise_class"] = vw_cls.strip()[:64]

    if not raw_var and calibration_ref is None:
        return None

    if calibration_ref is not None:
        raw_var["control_ref"] = calibration_ref.variability_control_ref.model_dump(
            mode="json", exclude_none=True
        )

    validated = VariabilityPayload.model_validate(raw_var)
    return validated.model_dump(mode="json", exclude_none=True)


def _build_blend_payload(
    candidate: CandidateRecord,
    payloads_by_plugin: Mapping[str, dict[str, Any]],
    phot_points: Sequence[Mapping[str, Any]],
    astrometry_dict: Mapping[str, Any],
    *,
    verified_deblending_resolution_arcsec: float | None = None,
    calibration_ref: CalibrationReference | None = None,
    staged_band_scales: Mapping[str, float] | None = None,
    cand_in: Path | None = None,
) -> dict[str, Any]:
    """Build Plane B ``blend.json`` mapping Gaia, NEOWISE, Legacy, and Radio diagnostics."""
    meta = candidate.metadata
    gaia_payload = payloads_by_plugin.get("gaia_dr4")
    gaia_rec = _first_record(gaia_payload)
    neo_rec = _first_record(payloads_by_plugin.get("neowise"))
    allwise = _as_dict(neo_rec.get("allwise"))
    rad_rec = _first_record(payloads_by_plugin.get("radio_cutout"))
    vet_rec = _first_record(payloads_by_plugin.get("vetting"))

    n_gaia_neighbors = _finite_int(gaia_rec.get("neighbor_count_3arcsec"))
    if n_gaia_neighbors is None:
        recs = gaia_payload.get("records", []) if isinstance(gaia_payload, Mapping) else []
        n_gaia_neighbors = max(0, len(recs) - 1) if isinstance(recs, list) else 0
    n_gaia_neighbors = max(0, n_gaia_neighbors)

    centroid_offset = _finite_float(meta.get("centroid_offset_arcsec"))
    if centroid_offset is None:
        aw_ra = _finite_float(allwise.get("ra"))
        aw_dec = _finite_float(allwise.get("dec"))
        if aw_ra is not None and aw_dec is not None:
            g_ra = _finite_float(gaia_rec.get("ra")) or candidate.ra_deg
            g_dec = _finite_float(gaia_rec.get("dec")) or candidate.dec_deg
            epoch = _finite_float(astrometry_dict.get("epoch_jyear")) or candidate.epoch_jyear
            pmra = _finite_float(astrometry_dict.get("pmra_mas_yr")) or 0.0
            pmdec = _finite_float(astrometry_dict.get("pmdec_mas_yr")) or 0.0
            prop = propagate_epoch(
                EpochPropagationInput(
                    ra_deg=g_ra % 360.0,
                    dec_deg=max(-90.0, min(90.0, g_dec)),
                    epoch_jyear=epoch,
                    target_epoch_jyear=_ALLWISE_EPOCH_JYEAR,
                    pmra_mas_yr=pmra,
                    pmdec_mas_yr=pmdec,
                )
            )
            sep = _angular_sep_arcsec(prop.ra_deg, prop.dec_deg, aw_ra, aw_dec)
            centroid_offset = round(min(max(0.0, sep), 600.0), 4)
        else:
            centroid_offset = 0.0

    excess_flux_mjy, has_measured_excess = _estimate_excess_flux_mjy(candidate, phot_points)
    blend: dict[str, Any] = {
        "excess_flux_mjy": excess_flux_mjy,
        "has_measured_excess": has_measured_excess,
        "beam_fwhm_arcsec": 12.0,
        "centroid_offset_arcsec": min(max(0.0, centroid_offset), 600.0),
        "astrometric_sigma_arcsec": 1.0,
        "n_gaia_neighbors": n_gaia_neighbors,
    }

    # Sub-arcsec / arcsec PSF Hot DOG deblending resolution gated on finite staged cutout.
    if (
        verified_deblending_resolution_arcsec is not None
        and 0.0 < verified_deblending_resolution_arcsec <= 60.0
    ):
        blend["deblending_resolution_arcsec"] = round(verified_deblending_resolution_arcsec, 4)

    # AllWISE contamination, extension, moon, and 2-arcmin W4 cirrus diagnostics.
    cc_flags = _normalize_wise_cc_flags(
        neo_rec.get("cc_flags") or allwise.get("cc_flags") or meta.get("cc_flags")
    )
    if cc_flags is not None:
        blend["wise_cc_flags"] = cc_flags

    ext_flg = _finite_int(
        neo_rec.get("ext_flg")
        if neo_rec.get("ext_flg") is not None
        else (
            allwise.get("ext_flg") if allwise.get("ext_flg") is not None else meta.get("ext_flag")
        )
    )
    if ext_flg is not None and 0 <= ext_flg <= 5:
        blend["wise_ext_flg"] = ext_flg

    moon_raw = neo_rec.get("moon_lev") or allwise.get("moon_lev")
    if isinstance(moon_raw, str) and len(moon_raw.strip()) == 4:
        blend["wise_moon_lev"] = moon_raw.strip()

    cirrus_var = _finite_float(neo_rec.get("w4_cirrus_2arcmin_variance"))
    if cirrus_var is None:
        cirrus_node = neo_rec.get("w4_cirrus_2arcmin")
        if isinstance(cirrus_node, dict):
            cirrus_var = _finite_float(cirrus_node.get("variance"))
    if cirrus_var is not None and cirrus_var >= 0.0:
        blend["wise_w4_cirrus_var"] = round(cirrus_var, 6)

    # Gaia DR4 RUWE, IPD multi-peak, NSS binary orbit, and 3/10 arcsec neighbor flux ratios.
    ruwe = _finite_float(gaia_rec.get("ruwe"))
    if ruwe is None:
        ruwe = _finite_float(meta.get("ruwe"))
    if ruwe is not None and ruwe >= 0.0:
        blend["gaia_ruwe"] = round(ruwe, 6)

    ipd = _finite_float(gaia_rec.get("ipd_frac_multi_peak"))
    if ipd is None:
        ipd = _finite_float(meta.get("ipd_frac_multi_peak"))
    if ipd is not None and 0.0 <= ipd <= 100.0:
        blend["gaia_ipd_frac_multi_peak"] = round(ipd, 6)

    if "has_nss_two_body_orbit" in gaia_rec:
        blend["gaia_nss_two_body_orbit"] = bool(gaia_rec["has_nss_two_body_orbit"])

    nb3 = _finite_float(gaia_rec.get("neighbor_flux_ratio_3arcsec"))
    if nb3 is not None and nb3 >= 0.0:
        blend["gaia_neighbor_3arcsec_flux_ratio"] = round(nb3, 6)

    nb10 = _finite_float(gaia_rec.get("neighbor_flux_ratio_10arcsec"))
    if nb10 is not None and nb10 >= 0.0:
        blend["gaia_neighbor_10arcsec_flux_ratio"] = round(nb10, 6)

    # Radio 12-arcsec peak SNR and flux density (mJy) for AUTO_MIMIC_RADIO_AGN.
    radio_snr = _finite_float(rad_rec.get("peak_snr"))
    if radio_snr is not None:
        blend["radio_peak_snr"] = round(max(0.0, radio_snr), 4)

    peak_jy = _finite_float(rad_rec.get("peak_flux_jy"))
    if peak_jy is not None:
        blend["radio_flux_mjy"] = round(max(0.0, peak_jy * 1000.0), 6)

    if "radio_detected_5sigma" in rad_rec:
        blend["radio_agn_detected"] = bool(rad_rec["radio_detected_5sigma"])

    if calibration_ref is not None:
        blend["calibrated_veto_mode"] = True
        bp_rp = _resolve_candidate_bp_rp(candidate, payloads_by_plugin)
        blend.update(
            _compute_calibrated_excess_diagnostics(
                candidate,
                phot_points,
                bp_rp=bp_rp,
                color_locus=calibration_ref.color_locus,
            )
        )
        ph_qual = _normalize_wise_ph_qual(
            neo_rec.get("ph_qual") or allwise.get("ph_qual") or meta.get("ph_qual")
        )
        if ph_qual is not None:
            blend["wise_ph_qual"] = ph_qual

        g_mag = _resolve_candidate_g_mag(candidate, payloads_by_plugin)
        if g_mag is not None:
            blend["gaia_g_mag"] = round(g_mag, 6)

        if "gaia_nss_two_body_orbit" not in blend:
            if "gaia_nss_two_body_orbit" in gaia_rec:
                blend["gaia_nss_two_body_orbit"] = bool(gaia_rec["gaia_nss_two_body_orbit"])
            elif gaia_rec:
                blend["gaia_nss_two_body_orbit"] = False

        if "has_nss_acceleration_astro" in gaia_rec:
            blend["gaia_nss_acceleration_astro"] = bool(gaia_rec["has_nss_acceleration_astro"])
        elif "gaia_nss_acceleration_astro" in gaia_rec:
            blend["gaia_nss_acceleration_astro"] = bool(gaia_rec["gaia_nss_acceleration_astro"])
        elif gaia_rec:
            blend["gaia_nss_acceleration_astro"] = False

        if "has_vari_rotation_modulation" in gaia_rec:
            blend["gaia_vari_rotation_modulation"] = bool(gaia_rec["has_vari_rotation_modulation"])
        elif "gaia_vari_rotation_modulation" in gaia_rec:
            blend["gaia_vari_rotation_modulation"] = bool(gaia_rec["gaia_vari_rotation_modulation"])
        elif gaia_rec:
            blend["gaia_vari_rotation_modulation"] = False

        if "has_vari_eclipsing_binary" in gaia_rec:
            blend["gaia_vari_eclipsing_binary"] = bool(gaia_rec["has_vari_eclipsing_binary"])
        elif "gaia_vari_eclipsing_binary" in gaia_rec:
            blend["gaia_vari_eclipsing_binary"] = bool(gaia_rec["gaia_vari_eclipsing_binary"])
        elif gaia_rec:
            blend["gaia_vari_eclipsing_binary"] = False

        simbad_otype = _extract_simbad_otype(vet_rec, meta)
        if simbad_otype is not None:
            blend["simbad_otype"] = simbad_otype

        blend["residual_dipole_g_bins"] = [
            b.model_dump(mode="json") for b in calibration_ref.residual_dipole_g_bins
        ]

        scales = dict(staged_band_scales or {})
        opt_band_scales = {
            b: sc
            for b, sc in scales.items()
            if _is_optical_cutout_band_name(b) and 0.0 < sc <= 30.0
        }
        resid_scales = [sc for b, sc in scales.items() if "resid" in b.lower() and 0.0 < sc <= 30.0]
        if opt_band_scales:
            blend["optical_pixel_scale_arcsec"] = round(min(opt_band_scales.values()), 6)
            distinct_opt_scales = {round(sc, 4) for sc in opt_band_scales.values()}
            if len(distinct_opt_scales) > 1 and cand_in is not None:
                opt_results = []
                for b_name, b_scale in sorted(opt_band_scales.items()):
                    cut_path = cand_in / f"{b_name}{CUTOUT_SUFFIX}"
                    if cut_path.is_file():
                        opt_results.append(
                            detect_optical_secondary_peaks(
                                load_cutout(cut_path),
                                max_radius_arcsec=DEFAULT_OPTICAL_OUTER_RADIUS_ARCSEC,
                                pixel_scale_arcsec=b_scale,
                                min_flux_ratio=DEFAULT_OPTICAL_MIN_FLUX_RATIO,
                            )
                        )
                if opt_results:
                    blend["optical_secondary_peaks_in_6as"] = max(
                        (r.n_peaks for r in opt_results), default=0
                    )
                    blend["optical_secondary_max_flux_ratio"] = round(
                        max((r.max_flux_ratio for r in opt_results), default=0.0), 6
                    )
                    offsets = [
                        r.min_offset_arcsec for r in opt_results if r.min_offset_arcsec is not None
                    ]
                    if offsets:
                        blend["optical_secondary_min_offset_arcsec"] = round(min(offsets), 6)
        if resid_scales:
            blend["residual_pixel_scale_arcsec"] = round(min(resid_scales), 6)

        BlendInput.model_validate({"candidate_id": candidate.candidate_id, **blend})

    return blend


def _crop_2d_around_target(
    image: np.ndarray,
    header: fits.Header | None,
    candidate: CandidateRecord,
    *,
    max_side_px: int = MAX_CUTOUT_SIDE_PX,
) -> np.ndarray:
    ny, nx = image.shape
    if ny <= max_side_px and nx <= max_side_px:
        return image

    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    if header is not None:
        try:
            cel = WCS(header).celestial
            if cel.has_celestial:
                px, py = cel.all_world2pix(candidate.ra_deg, candidate.dec_deg, 0)
                px_f, py_f = float(px), float(py)
                if (
                    math.isfinite(px_f)
                    and math.isfinite(py_f)
                    and 0.0 <= px_f < nx
                    and 0.0 <= py_f < ny
                ):
                    cx, cy = px_f, py_f
        except Exception:
            pass

    side_y = min(ny, max_side_px)
    side_x = min(nx, max_side_px)
    y0 = min(max(0, round(cy) - side_y // 2), ny - side_y)
    x0 = min(max(0, round(cx) - side_x // 2), nx - side_x)
    return image[y0 : y0 + side_y, x0 : x0 + side_x]


def _extract_first_hdu_array(hdul: fits.HDUList) -> tuple[np.ndarray | None, fits.Header | None]:
    for hdu in hdul:
        data = getattr(hdu, "data", None)
        if data is None:
            continue
        arr = np.array(data, dtype=np.float64, copy=True)
        if arr.size == 0:
            continue
        return arr, hdu.header.copy()
    return None, None


def _read_first_fits_array(src_path: Path) -> tuple[np.ndarray | None, fits.Header | None]:
    """Open ``src_path`` with ``memmap=True`` and copy the first image array inside the context."""
    try:
        with fits.open(src_path, memmap=True, decompress_in_memory=False) as hdul:
            return _extract_first_hdu_array(hdul)
    except (ValueError, TypeError):
        try:
            with fits.open(src_path, memmap=False, decompress_in_memory=False) as hdul:
                return _extract_first_hdu_array(hdul)
        except Exception:
            return None, None
    except Exception:
        return None, None


def _stage_cutout_fits_fz(
    src_path: Path,
    dst_path: Path,
    *,
    band: str,
    candidate: CandidateRecord,
) -> float | None:
    """Convert or copy ``src_path`` into a valid 2-D ``<= 256 x 256`` ``.fits.fz`` cutout."""
    if not src_path.is_file() or not has_fits_magic(src_path):
        return None

    inferred_scale = infer_pixel_scale_arcsec(band, src_path)

    # Fast path: pre-staged .fits.fz files that already pass Plane B load_cutout invariants.
    if src_path.name.endswith(CUTOUT_SUFFIX):
        try:
            arr = load_cutout(src_path)
            if np.any(np.isfinite(arr)):
                shutil.copy2(src_path, dst_path)
                return inferred_scale
        except Exception:
            pass

    raw_data, raw_header = _read_first_fits_array(src_path)
    if raw_data is None:
        return None

    plane = raw_data
    while plane.ndim > 2 and plane.shape[0] == 1:
        plane = plane[0]
    while plane.ndim > 3:
        plane = plane[0]
    if plane.ndim == 3:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            plane = np.nanmean(plane, axis=0)
    if plane.ndim != 2 or plane.size == 0 or not np.any(np.isfinite(plane)):
        return None

    cropped = _crop_2d_around_target(plane, raw_header, candidate)
    out_arr = np.ascontiguousarray(cropped, dtype=np.float32)

    hdr = fits.Header()
    hdr["BAND"] = band[:68]
    hdr["CANDID"] = candidate.candidate_id[:68]
    if math.isfinite(inferred_scale) and 0.0 < inferred_scale <= 30.0:
        hdr["PIXSCALE"] = round(inferred_scale, 6)
    comp = fits.CompImageHDU(
        data=out_arr,
        header=hdr,
        compression_type="GZIP_2",
        quantize_level=0.0,
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), comp]).writeto(dst_path, overwrite=True, checksum=False)
    return inferred_scale


def _strip_cutout_stem(name: str, candidate_id: str) -> str:
    base = Path(name).name
    if base.endswith(CUTOUT_SUFFIX):
        stem = base[: -len(CUTOUT_SUFFIX)]
    elif base.lower().endswith(".fits"):
        stem = base[:-5]
    else:
        stem = Path(base).stem
    prefix = f"{candidate_id}_"
    if stem.startswith(prefix) and len(stem) > len(prefix):
        stem = stem[len(prefix) :]
    return stem.strip().lower().replace("-", "_")


def _resolve_band_for_artifact(
    plugin_name: str,
    art_key: str,
    record: Mapping[str, Any],
    candidate_id: str,
) -> str:
    """Map Plane A artifact keys into ``guardrails/cutouts.py`` 3x2 contact-sheet band names."""
    key = art_key.strip().lower()
    if plugin_name == "legacy_dr10":
        if key == "euclid_fits":
            return "euclid_vis"
        if key == "optical_fits":
            opt_tier = str(record.get("optical_tier") or "").strip().lower()
            if opt_tier == "legacy_dr10":
                return "ls_dr10"
            if opt_tier in ("decaps2", "panstarrs1"):
                return opt_tier
            return "optical"
        if key == "residual_fits":
            return "ls_dr10_resid"
        if key == "nir_fits":
            nir_tier = str(record.get("nir_tier") or "").strip().lower()
            if nir_tier in ("vhs", "ukidss"):
                return f"{nir_tier}_nir"
            return "nir"

    if plugin_name == "radio_cutout":
        if key == "radio_fits":
            prim = str(record.get("primary_survey") or "").strip().lower()
            return prim if prim in ("vlass", "racs", "lotss") else "radio"
        for tag in ("vlass", "racs", "lotss"):
            if tag in key:
                return tag

    stem = _strip_cutout_stem(art_key, candidate_id)
    if stem == "legacy_dr10":
        return "ls_dr10"
    if stem == "legacy_dr10_resid":
        return "ls_dr10_resid"
    if stem == "euclid_dr1":
        return "euclid_vis"
    return stem or "optical"


def _stage_candidate_cutouts(
    candidate: CandidateRecord,
    cand_in: Path,
    payloads_by_plugin: Mapping[str, dict[str, Any]],
    artifact_store: ArtifactStore,
    run_id: str,
) -> dict[str, float]:
    """Stage all multi-survey FITS/FITS.FZ cutouts into ``cand_in`` and return ``{band: scale}``."""
    staged_sources: set[str] = set()
    staged_band_scales: dict[str, float] = {}

    for plugin_name in SURVEY_STAGE_ORDER:
        payload = payloads_by_plugin.get(plugin_name)
        if not isinstance(payload, Mapping):
            continue
        rec = _first_record(payload)
        artifacts = payload.get("artifacts")
        if not isinstance(artifacts, Mapping):
            continue

        # Order canonical keys before generic alias keys so primary band names win deduplication.
        ordered_items = sorted(
            artifacts.items(),
            key=lambda kv: (
                0
                if str(kv[0]) in ("euclid_fits", "optical_fits", "residual_fits", "nir_fits")
                or any(t in str(kv[0]).lower() for t in ("vlass", "racs", "lotss"))
                else 1,
                str(kv[0]),
            ),
        )
        for art_key, art_path in ordered_items:
            art_ref = str(art_path).strip()
            if not art_ref:
                continue
            local_src = _uri_to_local_path(art_ref)
            if local_src.is_file():
                resolved_src = local_src.resolve()
                source_key = str(resolved_src)
                if source_key in staged_sources:
                    continue
                band = _resolve_band_for_artifact(
                    plugin_name, str(art_key), rec, candidate.candidate_id
                )
                if band in staged_band_scales:
                    continue
                dst = cand_in / f"{band}{CUTOUT_SUFFIX}"
                pixscale = _stage_cutout_fits_fz(resolved_src, dst, band=band, candidate=candidate)
                if pixscale is not None:
                    staged_sources.add(source_key)
                    staged_band_scales[band] = pixscale
                continue

            if art_ref in staged_sources:
                continue
            try:
                remote_exists = artifact_store.exists(art_ref)
            except Exception:
                remote_exists = False
            if not remote_exists:
                continue
            band = _resolve_band_for_artifact(
                plugin_name, str(art_key), rec, candidate.candidate_id
            )
            if band in staged_band_scales:
                continue
            dst = cand_in / f"{band}{CUTOUT_SUFFIX}"
            tmp_src = cand_in / f".remote_{band}.fits.tmp"
            try:
                tmp_src.write_bytes(artifact_store.read_bytes(art_ref))
                pixscale = _stage_cutout_fits_fz(tmp_src, dst, band=band, candidate=candidate)
                if pixscale is not None:
                    staged_sources.add(art_ref)
                    staged_band_scales[band] = pixscale
            finally:
                tmp_src.unlink(missing_ok=True)

    # Preserve any pre-staged cutouts in runs/<run_id>/<cand>/raw/*.fits(.fz).
    if isinstance(artifact_store, LocalArtifactStore):
        raw_dir = artifact_store.root / run_id / candidate.candidate_id / "raw"
        if raw_dir.is_dir():
            for raw_fits in sorted(raw_dir.glob("*.fits*")):
                if not (
                    raw_fits.name.endswith(CUTOUT_SUFFIX) or raw_fits.name.lower().endswith(".fits")
                ):
                    continue
                resolved_src = raw_fits.resolve()
                source_key = str(resolved_src)
                if source_key in staged_sources:
                    continue
                band = _strip_cutout_stem(raw_fits.name, candidate.candidate_id)
                if not band or band in staged_band_scales:
                    continue
                dst = cand_in / f"{band}{CUTOUT_SUFFIX}"
                pixscale = _stage_cutout_fits_fz(resolved_src, dst, band=band, candidate=candidate)
                if pixscale is not None:
                    staged_sources.add(source_key)
                    staged_band_scales[band] = pixscale
    return staged_band_scales


def evaluate_modality_coverage(
    *,
    candidate: CandidateRecord,
    payloads_by_plugin: Mapping[str, Mapping[str, Any]],
    staged_bands: set[str],
    phot_points: Sequence[Mapping[str, Any]],
    astrometry_dict: Mapping[str, Any],
    verified_deblending_resolution_arcsec: float | None,
) -> dict[str, Any]:
    """Evaluate tri-state modality coverage (``EXECUTED``, ``NOT_RUN``, ``UNVERIFIED``)."""
    modalities: dict[str, str] = {}

    # 1. Astrometry (Gaia DR4).
    gaia_payload = payloads_by_plugin.get("gaia_dr4")
    if gaia_payload is None:
        modalities["astrometry"] = "NOT_RUN"
    else:
        g_status = str(gaia_payload.get("status") or "").strip().upper()
        gaia_rec = _first_record(gaia_payload)
        if g_status in _UNVERIFIED_STATUS_STRINGS or (
            g_status == FetchStatus.EMPTY_VERIFIED.value and not gaia_rec
        ):
            modalities["astrometry"] = "UNVERIFIED"
        elif gaia_rec or astrometry_dict.get("parallax_mas") is not None:
            modalities["astrometry"] = "EXECUTED"
        else:
            modalities["astrometry"] = "UNVERIFIED"

    # 2. Broadband SED Photometry (Gaia + AllWISE/NEOWISE).
    neo_payload = payloads_by_plugin.get("neowise")
    if neo_payload is None:
        modalities["photometry"] = "NOT_RUN"
    else:
        n_status = str(neo_payload.get("status") or "").strip().upper()
        g_status = (
            str(gaia_payload.get("status") or "").strip().upper()
            if gaia_payload is not None
            else ""
        )
        has_wise_band = any(str(pt.get("band", "")).startswith("WISE_") for pt in phot_points)
        if n_status in _UNVERIFIED_STATUS_STRINGS or g_status in _UNVERIFIED_STATUS_STRINGS:
            modalities["photometry"] = "UNVERIFIED"
        elif len(phot_points) >= 3 and has_wise_band:
            modalities["photometry"] = "EXECUTED"
        else:
            modalities["photometry"] = "UNVERIFIED"

    # 3. Optical / Euclid Deblending.
    leg_payload = payloads_by_plugin.get("legacy_dr10")
    has_finite_opt = (
        bool(staged_bands & _OPTICAL_EUCLID_BANDS)
        and verified_deblending_resolution_arcsec is not None
    )
    if leg_payload is None:
        modalities["optical_deblending"] = "EXECUTED" if has_finite_opt else "NOT_RUN"
    else:
        l_status = str(leg_payload.get("status") or "").strip().upper()
        leg_rec = _first_record(leg_payload)
        tiers_attempted = _as_list(leg_rec.get("tiers_attempted"))
        if l_status == FetchStatus.TRUNCATED_ABORT.value:
            modalities["optical_deblending"] = "UNVERIFIED"
        elif has_finite_opt:
            modalities["optical_deblending"] = "EXECUTED"
        elif (
            "tiers_attempted" in leg_rec
            and not tiers_attempted
            and not leg_payload.get("artifacts")
        ):
            modalities["optical_deblending"] = "NOT_RUN"
        else:
            modalities["optical_deblending"] = "UNVERIFIED"

    # 4. Radio AGN Cutout Veto (VLASS / RACS / LoTSS).
    rad_payload = payloads_by_plugin.get("radio_cutout")
    has_finite_radio = bool(staged_bands & _RADIO_BANDS)
    if rad_payload is None:
        modalities["radio"] = "EXECUTED" if has_finite_radio else "NOT_RUN"
    else:
        r_status = str(rad_payload.get("status") or "").strip().upper()
        rad_rec = _first_record(rad_payload)
        per_survey = _as_dict(rad_rec.get("per_survey"))
        any_sub_unverified = any(
            isinstance(info, Mapping)
            and str(info.get("status") or "").strip().upper() in _UNVERIFIED_STATUS_STRINGS
            for info in per_survey.values()
        )
        if r_status in _UNVERIFIED_STATUS_STRINGS:
            modalities["radio"] = "UNVERIFIED"
        elif has_finite_radio:
            modalities["radio"] = "EXECUTED"
        elif rad_payload.get("artifacts") or any_sub_unverified:
            modalities["radio"] = "UNVERIFIED"
        elif (
            "surveys_attempted" in rad_rec and not _as_list(rad_rec.get("surveys_attempted"))
        ) or r_status == FetchStatus.EMPTY_VERIFIED.value:
            modalities["radio"] = "NOT_RUN"
        else:
            modalities["radio"] = "UNVERIFIED"

    # 5. Multi-Archive Vetting (eROSITA, 5XMM, SDSS-V, SIMBAD, VSX, SkyBoT, ADS).
    vet_payload = payloads_by_plugin.get("vetting")
    if vet_payload is None:
        modalities["vetting"] = "NOT_RUN"
    else:
        v_status = str(vet_payload.get("status") or "").strip().upper()
        vet_rec = _first_record(vet_payload)
        sub_statuses = _as_dict(vet_rec.get("sub_statuses"))
        any_sub_unverified = any(
            str(st).strip().upper() in _UNVERIFIED_STATUS_STRINGS for st in sub_statuses.values()
        )
        if v_status in _UNVERIFIED_STATUS_STRINGS or any_sub_unverified:
            modalities["vetting"] = "UNVERIFIED"
        elif vet_rec or v_status in (FetchStatus.OK.value, FetchStatus.EMPTY_VERIFIED.value):
            modalities["vetting"] = "EXECUTED"
        else:
            modalities["vetting"] = "UNVERIFIED"

    return {
        "schema_major": 1,
        "schema_version": "1.0",
        "candidate_id": candidate.candidate_id,
        "modalities": modalities,
        "required_veto_modalities": list(REQUIRED_VETO_MODALITIES),
        "all_required_vetoes_executed": all(
            modalities[m] == "EXECUTED" for m in REQUIRED_VETO_MODALITIES
        ),
        "staged_cutout_bands": sorted(staged_bands),
        "verified_deblending_resolution_arcsec": verified_deblending_resolution_arcsec,
    }


def summarize_sub_source_health(
    payload_items: Mapping[str, Mapping[str, Any]] | Sequence[Any],
) -> dict[str, dict[str, Any]]:
    """Aggregate per-survey and per-sub-archive status counts and failure rates."""
    counts_by_source: dict[str, dict[str, int]] = {}

    def _record_status(source_key: str, raw_status: Any) -> None:
        s_val = raw_status.value if isinstance(raw_status, FetchStatus) else str(raw_status or "")
        s_clean = s_val.strip().upper()
        if s_clean not in _VALID_FETCH_STATUSES:
            return
        bucket = counts_by_source.setdefault(source_key, dict.fromkeys(_ALL_STATUS_KEYS, 0))
        bucket[s_clean] += 1

    def _consume_payload(default_name: str, item: Any) -> None:
        raw_dict = (
            item.model_dump(mode="json")
            if isinstance(item, SurveyPayload)
            else (dict(item) if isinstance(item, Mapping) else None)
        )
        if raw_dict is None:
            return
        plugin_name = str(raw_dict.get("survey_name") or default_name).strip() or default_name
        if "status" in raw_dict:
            _record_status(plugin_name, raw_dict.get("status"))
        rec = _first_record(raw_dict)
        for tier_name, tier_st in _as_dict(rec.get("tier_statuses")).items():
            _record_status(f"{plugin_name}.{tier_name}", tier_st)
        for srv_name, srv_info in _as_dict(rec.get("per_survey")).items():
            if isinstance(srv_info, Mapping):
                _record_status(f"{plugin_name}.{srv_name}", srv_info.get("status"))
        for sub_name, sub_st in _as_dict(rec.get("sub_statuses")).items():
            _record_status(f"{plugin_name}.{sub_name}", sub_st)

    entries: Sequence[Any] = (
        list(payload_items.values()) if isinstance(payload_items, Mapping) else payload_items
    )
    for elem in entries:
        if isinstance(elem, SurveyPayload):
            _consume_payload(elem.survey_name, elem)
        elif (
            isinstance(elem, Mapping)
            and "status" in elem
            and ("survey_name" in elem or "records" in elem)
        ):
            _consume_payload(str(elem.get("survey_name") or "unknown"), elem)
        elif isinstance(elem, Mapping):
            for p_name, p_payload in elem.items():
                _consume_payload(str(p_name), p_payload)

    summary: dict[str, dict[str, Any]] = {}
    for source_key in sorted(counts_by_source):
        bucket = counts_by_source[source_key]
        total = sum(bucket.values())
        failures = sum(bucket[st] for st in _UNVERIFIED_STATUS_STRINGS)
        summary[source_key] = {
            "total": total,
            **{st: bucket[st] for st in _ALL_STATUS_KEYS},
            "failure_count": failures,
            "failure_rate": round(failures / total, 6) if total > 0 else 0.0,
        }
    return summary


_IGNORED_DISABLED_STATUS_STRINGS: frozenset[str] = frozenset(
    {"NOT_RUN", "SKIPPED_GATE", "DISABLED"}
)


class SubSourceHealthReport(BaseModel):
    """Active sub-source health gate result across enabled archives."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    passed: bool
    max_failure_rate: float = Field(ge=0.0, le=1.0)
    enabled_sources: dict[str, float] = Field(default_factory=dict)
    failing_sources: dict[str, float] = Field(default_factory=dict)
    ignored_not_run_sources: list[str] = Field(default_factory=list)
    overall_enabled_requests: int = Field(ge=0)
    overall_enabled_failures: int = Field(ge=0)
    overall_failure_rate: float = Field(ge=0.0, le=1.0)


class SubSourceHealthGateError(RuntimeError):
    """Raised when an enabled sub-source exceeds ``max_failure_rate``."""

    def __init__(self, report: SubSourceHealthReport) -> None:
        details = ", ".join(
            f"{src}={rate:.1%}" for src, rate in sorted(report.failing_sources.items())
        )
        msg = (
            f"Sub-source health gate failed (threshold <= {report.max_failure_rate:.1%}): "
            f"{details or f'overall={report.overall_failure_rate:.1%}'}"
        )
        super().__init__(msg)
        self.report = report


def _is_precomputed_health_summary(payload_items: Any) -> bool:
    if not isinstance(payload_items, Mapping) or not payload_items:
        return False
    return all(
        isinstance(v, Mapping)
        and ("failure_rate" in v or "NOT_RUN" in v or any(st in v for st in _ALL_STATUS_KEYS))
        and "records" not in v
        and "survey_name" not in v
        for v in payload_items.values()
    )


def check_sub_source_health(
    payload_items: Mapping[str, Any] | Sequence[Any],
    *,
    max_failure_rate: float = DEFAULT_MAX_SUB_SOURCE_FAILURE_RATE,
    min_attempts: int = 1,
    raise_on_failure: bool = False,
) -> SubSourceHealthReport:
    """Enforce ``<= max_failure_rate`` across enabled sub-sources, ignoring ``NOT_RUN``."""
    if not (0.0 <= max_failure_rate <= 1.0) or not math.isfinite(max_failure_rate):
        msg = f"max_failure_rate must be in [0, 1], got {max_failure_rate!r}."
        raise ValueError(msg)
    if min_attempts < 1:
        msg = f"min_attempts must be >= 1, got {min_attempts!r}."
        raise ValueError(msg)

    active_totals: dict[str, int] = {}
    failure_counts: dict[str, int] = {}
    not_run_counts: dict[str, int] = {}

    if _is_precomputed_health_summary(payload_items) and isinstance(payload_items, Mapping):
        for source_key, info in payload_items.items():
            if not isinstance(info, Mapping):
                continue
            key = str(source_key)
            nr = _finite_int(info.get("NOT_RUN")) or 0
            if nr > 0:
                not_run_counts[key] = nr
            if any(st in info for st in _ALL_STATUS_KEYS):
                tot = sum(_finite_int(info.get(st)) or 0 for st in _ALL_STATUS_KEYS)
                fails = sum(_finite_int(info.get(st)) or 0 for st in _UNVERIFIED_STATUS_STRINGS)
            else:
                raw_tot = _finite_int(info.get("total")) or 0
                tot = max(0, raw_tot - nr)
                raw_fail = _finite_int(info.get("failure_count"))
                if raw_fail is not None:
                    fails = raw_fail
                else:
                    rate_val = _finite_float(info.get("failure_rate")) or 0.0
                    fails = round(rate_val * tot)
            active_totals[key] = tot
            failure_counts[key] = min(max(0, fails), tot)
    else:

        def _record(source_key: str, raw_status: Any) -> None:
            s_val = (
                raw_status.value if isinstance(raw_status, FetchStatus) else str(raw_status or "")
            )
            s_clean = s_val.strip().upper()
            if s_clean in _IGNORED_DISABLED_STATUS_STRINGS:
                not_run_counts[source_key] = not_run_counts.get(source_key, 0) + 1
                active_totals.setdefault(source_key, 0)
                failure_counts.setdefault(source_key, 0)
                return
            if s_clean not in _VALID_FETCH_STATUSES:
                return
            active_totals[source_key] = active_totals.get(source_key, 0) + 1
            if s_clean in _UNVERIFIED_STATUS_STRINGS:
                failure_counts[source_key] = failure_counts.get(source_key, 0) + 1
            else:
                failure_counts.setdefault(source_key, 0)

        def _consume(default_name: str, item: Any) -> None:
            raw_dict = (
                item.model_dump(mode="json")
                if isinstance(item, SurveyPayload)
                else (dict(item) if isinstance(item, Mapping) else None)
            )
            if raw_dict is None:
                return
            plugin_name = str(raw_dict.get("survey_name") or default_name).strip() or default_name
            if "status" in raw_dict:
                _record(plugin_name, raw_dict.get("status"))
            rec = _first_record(raw_dict)
            for tier_name, tier_st in _as_dict(rec.get("tier_statuses")).items():
                _record(f"{plugin_name}.{tier_name}", tier_st)
            for srv_name, srv_info in _as_dict(rec.get("per_survey")).items():
                if isinstance(srv_info, Mapping):
                    _record(f"{plugin_name}.{srv_name}", srv_info.get("status"))
            for sub_name, sub_st in _as_dict(rec.get("sub_statuses")).items():
                _record(f"{plugin_name}.{sub_name}", sub_st)

        entries: Sequence[Any] = (
            list(payload_items.values()) if isinstance(payload_items, Mapping) else payload_items
        )
        for elem in entries:
            if isinstance(elem, SurveyPayload):
                _consume(elem.survey_name, elem)
            elif (
                isinstance(elem, Mapping)
                and "status" in elem
                and ("survey_name" in elem or "records" in elem)
            ):
                _consume(str(elem.get("survey_name") or "unknown"), elem)
            elif isinstance(elem, Mapping):
                for p_name, p_payload in elem.items():
                    _consume(str(p_name), p_payload)

    enabled_sources: dict[str, float] = {}
    failing_sources: dict[str, float] = {}
    ignored_not_run: list[str] = []
    overall_req = 0
    overall_fail = 0

    for key in sorted(set(active_totals) | set(not_run_counts)):
        tot = active_totals.get(key, 0)
        fails = failure_counts.get(key, 0)
        if tot == 0:
            ignored_not_run.append(key)
            continue
        overall_req += tot
        overall_fail += fails
        if tot < min_attempts:
            continue
        rate = round(fails / tot, 6)
        enabled_sources[key] = rate
        if rate > max_failure_rate:
            failing_sources[key] = rate

    overall_rate = round(overall_fail / overall_req, 6) if overall_req > 0 else 0.0
    passed = (len(failing_sources) == 0) and (overall_rate <= max_failure_rate)
    report = SubSourceHealthReport(
        passed=passed,
        max_failure_rate=max_failure_rate,
        enabled_sources=enabled_sources,
        failing_sources=failing_sources,
        ignored_not_run_sources=ignored_not_run,
        overall_enabled_requests=overall_req,
        overall_enabled_failures=overall_fail,
        overall_failure_rate=overall_rate,
    )
    if not passed and raise_on_failure:
        raise SubSourceHealthGateError(report)
    return report


def _enrich_candidate_metadata(
    candidate: CandidateRecord,
    payloads_by_plugin: Mapping[str, dict[str, Any]],
    *,
    modality_coverage: Mapping[str, str] | None = None,
) -> CandidateRecord:
    """Attach survey statuses, modality coverage, and summaries to ``CandidateRecord``."""
    survey_statuses: dict[str, str] = {}
    existing_statuses = candidate.metadata.get("survey_statuses")
    if isinstance(existing_statuses, Mapping):
        for key, val in existing_statuses.items():
            s_val = val.value if isinstance(val, FetchStatus) else str(val)
            if s_val in _VALID_FETCH_STATUSES:
                survey_statuses[str(key)] = s_val
    for plugin_name, payload in payloads_by_plugin.items():
        raw_status = payload.get("status")
        if isinstance(raw_status, FetchStatus):
            survey_statuses[plugin_name] = raw_status.value
        elif isinstance(raw_status, str) and raw_status in _VALID_FETCH_STATUSES:
            survey_statuses[plugin_name] = raw_status

    neo_rec = _first_record(payloads_by_plugin.get("neowise"))
    vet_rec = _first_record(payloads_by_plugin.get("vetting"))
    leg_rec = _first_record(payloads_by_plugin.get("legacy_dr10"))
    has_euclid_meta = any(
        k in leg_rec
        for k in (
            "euclid_vis_det",
            "euclid_mer_count",
            "euclid_mer_neighbor_within_1p5arcsec",
            "euclid_mosaic_obs_id",
        )
    )
    if (
        not survey_statuses
        and not modality_coverage
        and not neo_rec
        and not vet_rec
        and not has_euclid_meta
    ):
        return candidate

    meta = dict(candidate.metadata)
    if survey_statuses:
        meta["survey_statuses"] = survey_statuses
    if modality_coverage:
        meta["modality_coverage"] = {str(k): str(v) for k, v in modality_coverage.items()}
    if has_euclid_meta:
        meta["euclid_summary"] = {
            "best_tier": leg_rec.get("best_tier"),
            "euclid_vis_det": leg_rec.get("euclid_vis_det"),
            "euclid_mer_count": _finite_int(leg_rec.get("euclid_mer_count")) or 0,
            "euclid_mer_nearest_arcsec": _finite_float(leg_rec.get("euclid_mer_nearest_arcsec")),
            "euclid_mer_neighbor_within_1p5arcsec": bool(
                leg_rec.get("euclid_mer_neighbor_within_1p5arcsec", False)
            ),
            "euclid_mosaic_obs_id": leg_rec.get("euclid_mosaic_obs_id"),
        }

    if neo_rec:
        variability: dict[str, Any] = {}
        for key in (
            "w1_reduced_chi2",
            "w2_reduced_chi2",
            "w1_slope_mag_yr",
            "w2_slope_mag_yr",
            "stetson_j_w1_w2",
        ):
            val = _finite_float(neo_rec.get(key))
            if val is not None:
                variability[key] = round(val, 6)
        if "comotion_gate_passed" in neo_rec:
            variability["comotion_gate_passed"] = bool(neo_rec["comotion_gate_passed"])
        comotion = neo_rec.get("comotion")
        if isinstance(comotion, dict) and comotion.get("comotion_consistent") is not None:
            variability["comotion_consistent"] = bool(comotion["comotion_consistent"])
        if variability:
            meta["neowise_summary"] = variability

    if vet_rec:
        sub_statuses = {
            str(k): str(v)
            for k, v in _as_dict(vet_rec.get("sub_statuses")).items()
            if v is not None
        }
        meta["vetting_summary"] = {
            "xray_detected": bool(vet_rec.get("xray_detected", False)),
            "simbad_main_id": vet_rec.get("simbad_main_id"),
            "simbad_otypes": list(vet_rec.get("simbad_otypes") or []),
            "is_vsx_variable": bool(vet_rec.get("is_vsx_variable", False)),
            "skybot_solar_system_hit": bool(vet_rec.get("skybot_solar_system_hit", False)),
            "ads_bibcodes": list(vet_rec.get("ads_bibcodes") or []),
            "sub_statuses": sub_statuses,
        }

    return candidate.model_copy(update={"metadata": meta})


def stage_plane_b_batch(
    *,
    run_id: str,
    candidates: list[CandidateRecord],
    artifact_store: ArtifactStore,
    input_dir: Path,
    output_dir: Path,
    falsifiers: list[str] | None = None,
    calibration_ref: CalibrationReference | Mapping[str, Any] | str | Path | None = None,
    enforce_health_gate: bool = False,
    max_sub_source_failure_rate: float = DEFAULT_MAX_SUB_SOURCE_FAILURE_RATE,
) -> SandboxBatchRequest:
    """Convert harvested Plane A raw artifacts into the Plane B ``astrav-sandbox`` layout."""
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_cal_ref = (
        load_calibration_reference(calibration_ref) if calibration_ref is not None else None
    )

    staged_candidates: list[CandidateRecord] = []
    payloads_by_candidate: dict[str, dict[str, dict[str, Any]]] = {}
    for cand in candidates:
        cand_in = input_dir / cand.candidate_id
        cand_in.mkdir(parents=True, exist_ok=True)

        payloads_by_plugin: dict[str, dict[str, Any]] = {}
        for plugin in SURVEY_STAGE_ORDER:
            payload = _read_raw_payload(artifact_store, run_id, cand.candidate_id, plugin)
            if payload is not None:
                payloads_by_plugin[plugin] = payload
        payloads_by_candidate[cand.candidate_id] = payloads_by_plugin

        staged_band_scales = _stage_candidate_cutouts(
            cand, cand_in, payloads_by_plugin, artifact_store, run_id
        )
        staged_bands = set(staged_band_scales)
        leg_rec = _first_record(payloads_by_plugin.get("legacy_dr10"))
        verified_deblend_res = _resolve_verified_deblending_resolution(leg_rec, staged_bands)

        phot_points = _extract_photometry_from_surveys(cand, payloads_by_plugin)
        phot_path = cand_in / PHOTOMETRY_FILE
        if not phot_path.exists() and phot_points:
            phot_payload: dict[str, Any] = {
                "compare_mimic_models": len(phot_points) >= 5,
                "photometry": phot_points,
            }
            if resolved_cal_ref is not None:
                phot_payload["calibration_mode"] = True
                phot_payload["color_locus"] = resolved_cal_ref.color_locus.model_dump(mode="json")
                bp_rp = _resolve_candidate_bp_rp(cand, payloads_by_plugin)
                if bp_rp is not None:
                    phot_payload["bp_rp"] = round(bp_rp, 6)
            phot_path.write_text(
                json.dumps(phot_payload, allow_nan=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )

        astrometry_dict = _build_astrometry_payload(cand, payloads_by_plugin)
        astro_path = cand_in / ASTROMETRY_FILE
        if not astro_path.exists():
            astro_path.write_text(
                json.dumps(astrometry_dict, allow_nan=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )

        blend_path = cand_in / BLEND_FILE
        if not blend_path.exists():
            blend_payload = _build_blend_payload(
                cand,
                payloads_by_plugin,
                phot_points,
                astrometry_dict,
                verified_deblending_resolution_arcsec=verified_deblend_res,
                calibration_ref=resolved_cal_ref,
                staged_band_scales=staged_band_scales,
                cand_in=cand_in,
            )
            blend_path.write_text(
                json.dumps(blend_payload, allow_nan=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )

        var_path = cand_in / VARIABILITY_FILE
        if not var_path.exists():
            var_payload = _build_variability_payload(
                cand,
                payloads_by_plugin,
                calibration_ref=resolved_cal_ref,
            )
            if var_payload is not None:
                var_path.write_text(
                    json.dumps(var_payload, allow_nan=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8",
                )

        coverage_doc = evaluate_modality_coverage(
            candidate=cand,
            payloads_by_plugin=payloads_by_plugin,
            staged_bands=staged_bands,
            phot_points=phot_points,
            astrometry_dict=astrometry_dict,
            verified_deblending_resolution_arcsec=verified_deblend_res,
        )
        (cand_in / COVERAGE_FILE).write_text(
            json.dumps(coverage_doc, allow_nan=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        artifact_store.write_json(run_id, f"{cand.candidate_id}/{COVERAGE_FILE}", coverage_doc)

        staged_candidates.append(
            _enrich_candidate_metadata(
                cand,
                payloads_by_plugin,
                modality_coverage=coverage_doc["modalities"],
            )
        )

    if payloads_by_candidate:
        health_doc = summarize_sub_source_health(payloads_by_candidate)
        artifact_store.write_json(run_id, SUB_SOURCE_HEALTH_FILE, health_doc)
        health_gate_report = check_sub_source_health(
            payloads_by_candidate,
            max_failure_rate=max_sub_source_failure_rate,
            raise_on_failure=enforce_health_gate,
        )
        artifact_store.write_json(
            run_id,
            SUB_SOURCE_HEALTH_GATE_FILE,
            health_gate_report.model_dump(mode="json"),
        )

    request = SandboxBatchRequest(
        run_id=run_id,
        candidates=staged_candidates,
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        falsifiers=list(falsifiers or []),
    )
    (input_dir / BATCH_MANIFEST_FILE).write_text(request.to_strict_json() + "\n", encoding="utf-8")
    return request


def execute_plane_b_batch(
    request: SandboxBatchRequest,
    runner: SandboxRunner,
) -> tuple[dict[str, EvidencePacket], str]:
    """Run a Plane B batch via ``SandboxRunner`` and return ``(packet_map, metrics_sha256)``."""
    result = runner.run_batch(request)
    packets = {pkt.candidate.candidate_id: pkt for pkt in result.packets}
    return packets, result.metrics_sha256
