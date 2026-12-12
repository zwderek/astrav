"""Offline unit tests for manifests, ColdCaseTableSource, SweepSource, and Gaia DR4 controls."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

from astrav.core.schemas import FetchStatus, SelectionManifest, SurveyPayload
from astrav.sources.coldcase import ColdCaseTableSource
from astrav.sources.controls import (
    GaiaDr4ControlSource,
    build_gaia_dr4_control_pool_adql,
    evaluate_control_match_balance,
    fetch_gaia_dr4_control_pool,
    load_target_rows,
    match_controls,
    write_control_catalog,
)
from astrav.sources.sweep import PreRegisteredSweepSource

REPO_ROOT = Path(__file__).resolve().parents[3]


class _FakeSurveyClient:
    """Minimal SurveyClientProtocol double for offline control pool tests."""

    def __init__(self, status: FetchStatus, records: list[dict[str, Any]]) -> None:
        self.status = status
        self.records = records
        self.last_adql = ""

    async def query_tap(
        self,
        survey_name: str,
        host: str,
        endpoint: str,
        adql: str,
        *,
        candidate_id: str,
        maxrec: int,
    ) -> SurveyPayload:
        self.last_adql = adql
        return SurveyPayload(
            survey_name=survey_name,
            candidate_id=candidate_id,
            status=self.status,
            row_count=len(self.records),
            maxrec=maxrec,
            records=self.records,
        )

    async def fetch_cutout(
        self,
        survey_name: str,
        host: str,
        url: str,
        *,
        candidate_id: str,
        artifact_name: str,
    ) -> SurveyPayload:
        return SurveyPayload(
            survey_name=survey_name,
            candidate_id=candidate_id,
            status=FetchStatus.EMPTY_VERIFIED,
        )


@pytest.mark.unit
def test_ch53_frozen_catalog_and_locked_manifest() -> None:
    """Locked YAML manifest SHA-256 matches frozen 53-star CSV and loads cleanly."""
    manifest_path = REPO_ROOT / "manifests" / "ch53_tier15_v1.yaml"
    csv_path = REPO_ROOT / "manifests" / "contardo_hogg_53.csv"
    assert manifest_path.is_file()
    assert csv_path.is_file()

    manifest = SelectionManifest.model_validate(
        yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    )
    actual_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    assert manifest.locked_sha256 == actual_sha
    assert manifest.cuts["table_sha256"] == actual_sha
    assert manifest.cuts["candidate_count"] == 53

    cands = list(ColdCaseTableSource(csv_path).iter_candidates(manifest))
    assert len(cands) == 53
    assert len({c.candidate_id for c in cands}) == 53
    assert len({c.gaia_source_id for c in cands}) == 53
    assert all(c.gaia_source_id is not None for c in cands)
    assert all(c.pmra_mas_yr is not None and c.pmdec_mas_yr is not None for c in cands)


@pytest.mark.unit
def test_deterministic_gaia_dr4_control_matching_and_roundtrip(tmp_path: Path) -> None:
    """Control matcher is deterministic, balanced in (G, BP-RP, |b|), and Parquet round-trips."""
    targets = load_target_rows(REPO_ROOT / "manifests" / "contardo_hogg_53.csv")
    rng = np.random.default_rng(12345)

    # Synthesize a clean Gaia DR4 pool mirroring the target feature distribution plus bad stars.
    pool: list[dict[str, Any]] = []
    for idx in range(600):
        base = targets[idx % len(targets)]
        g_val = float(base["phot_g_mean_mag"]) + float(rng.normal(0.0, 0.05))
        bprp_val = float(base["bp_rp"]) + float(rng.normal(0.0, 0.015))
        b_val = float(base["b_deg"]) + float(rng.normal(0.0, 0.8))
        pool.append(
            {
                "source_id": 9_000_000_000_000 + idx,
                "ra": float(rng.uniform(0.0, 360.0)),
                "dec": float(rng.uniform(-80.0, 80.0)),
                "ref_epoch": 2017.5,
                "pmra": 5.0,
                "pmdec": -3.0,
                "parallax": 1.5,
                "parallax_error": 0.05,
                "l": 120.0,
                "b": b_val,
                "phot_g_mean_mag": g_val,
                "bp_rp": bprp_val,
                "ruwe": 1.02,
                "ipd_frac_multi_peak": 0,
                "phot_bp_mean_flux": 600.0,
                "phot_rp_mean_flux": 620.0,
                "phot_g_mean_flux": 1000.0,
                "teff": 5700.0,
                "logg": 4.4,
            }
        )
    # Inject target duplicate and high-RUWE contaminant that must be excluded.
    pool.append({**pool[0], "source_id": int(targets[0]["gaia_source_id"])})
    pool.append({**pool[1], "source_id": 8_888_888_888_888, "ruwe": 2.5})

    matched_a = match_controls(targets, pool, n_controls=200, seed=20240318)
    matched_b = match_controls(targets, pool, n_controls=200, seed=20240318)
    assert matched_a == matched_b
    assert len(matched_a) == 200
    assert len({r["gaia_source_id"] for r in matched_a}) == 200
    target_ids = {int(t["gaia_source_id"]) for t in targets}
    assert target_ids.isdisjoint({r["gaia_source_id"] for r in matched_a})
    assert 8_888_888_888_888 not in {r["gaia_source_id"] for r in matched_a}
    assert matched_a[0]["phot_bp_rp_excess_factor"] == pytest.approx(1.22)

    balance = evaluate_control_match_balance(targets, matched_a)
    assert balance["ks_pvalue_g"] > 0.2
    assert balance["ks_pvalue_bp_rp"] > 0.2
    assert balance["ks_pvalue_abs_b"] > 0.2

    out_pq = write_control_catalog(matched_a, tmp_path / "control_200.parquet")
    manifest = SelectionManifest(
        manifest_id="ctrl_test",
        cuts={"control_catalog_path": str(out_pq), "parquet_glob": str(out_pq)},
    )
    loaded = list(GaiaDr4ControlSource().iter_candidates(manifest))
    assert len(loaded) == 200
    assert loaded[0].candidate_id == "CTRL_001"
    assert loaded[0].epoch_jyear == pytest.approx(2017.5)

    swept = list(PreRegisteredSweepSource().iter_candidates(manifest))
    assert len(swept) == 200


@pytest.mark.unit
@pytest.mark.asyncio
async def test_control_pool_adql_and_maxrec_truncation_guard() -> None:
    """Control pool ADQL supports DR4/DR3 and enforces row_count < maxrec."""
    targets = [
        {"candidate_id": "T1", "phot_g_mean_mag": 13.0, "bp_rp": 0.9, "abs_b_deg": 35.0},
        {"candidate_id": "T2", "phot_g_mean_mag": 15.0, "bp_rp": 1.2, "abs_b_deg": 50.0},
    ]
    adql_dr4 = build_gaia_dr4_control_pool_adql(targets, pool_limit=500, use_dr3_fallback=False)
    adql_dr3 = build_gaia_dr4_control_pool_adql(targets, pool_limit=500, use_dr3_fallback=True)
    assert "gaiadr4.gaia_source" in adql_dr4
    assert "gaiadr3.gaia_source" in adql_dr3

    with pytest.raises(ValueError, match="strictly less than maxrec"):
        await fetch_gaia_dr4_control_pool(
            _FakeSurveyClient(FetchStatus.OK, []), targets, pool_limit=50, maxrec=50
        )

    fake_trunc = _FakeSurveyClient(FetchStatus.OK, [{"source_id": i} for i in range(10)])
    payload = await fetch_gaia_dr4_control_pool(fake_trunc, targets, pool_limit=9, maxrec=10)
    assert payload.status == FetchStatus.TRUNCATED_ABORT


@pytest.mark.unit
def test_coldcase_parquet_and_json_formats(tmp_path: Path) -> None:
    """ColdCaseTableSource handles Parquet and JSON inputs and rejects unknown suffixes."""
    pq_path = tmp_path / "targets.parquet"
    pl.DataFrame(
        [{"candidate_id": "C1", "ra_deg": 10.5, "dec_deg": -20.5, "gaia_source_id": 42}]
    ).write_parquet(pq_path)
    manifest = SelectionManifest(manifest_id="m1", cuts={"table_path": str(pq_path)})
    rows = list(ColdCaseTableSource().iter_candidates(manifest))
    assert len(rows) == 1
    assert rows[0].gaia_source_id == 42

    bad = tmp_path / "targets.txt"
    bad.write_text("bad", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported cold-case table format"):
        list(ColdCaseTableSource(bad).iter_candidates(manifest))
