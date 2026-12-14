"""``astrav-sandbox`` CLI tests: deterministic ``run-batch`` and SHA-256 parity."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from astropy.io import fits

from astrav.core.schemas import (
    ClaimedNumber,
    EvidencePacket,
    ForensicDossier,
    SandboxBatchRequest,
    SandboxBatchResult,
    VerdictCode,
    VerifiedRefereeHandoff,
)
from astrav.guardrails.canonical import canonical_json, parse_sha256sums, sha256_file
from astrav.guardrails.cli import main, run_batch

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def batch_runs(smoke_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    out_a = tmp_path_factory.mktemp("run_a")
    out_b = tmp_path_factory.mktemp("run_b")
    assert main(["run-batch", str(smoke_dir / "batch.json"), str(out_a)]) == 0
    assert (
        main(["run-batch", str(smoke_dir / "batch.json"), str(out_b), "--no-contact-sheets"]) == 0
    )
    return out_a, out_b


def load_metrics(out: Path) -> dict[str, object]:
    return json.loads((out / "metrics.json").read_text(encoding="utf-8"))


def test_fixture_integrity(smoke_dir: Path) -> None:
    expected = parse_sha256sums((smoke_dir / "manifest.sha256").read_text(encoding="utf-8"))
    assert len(expected) == 16
    for rel_path, digest in expected.items():
        assert sha256_file(smoke_dir / rel_path) == digest, rel_path
    request = SandboxBatchRequest.model_validate_json((smoke_dir / "batch.json").read_bytes())
    assert [c.candidate_id for c in request.candidates] == ["star_a", "star_b", "star_c"]


def test_fixture_cutouts_are_32x32_gzip_tiles(smoke_dir: Path) -> None:
    cutouts = sorted(smoke_dir.glob("star_*/*.fits.fz"))
    assert len(cutouts) == 9
    for path in cutouts:
        with fits.open(path, memmap=True, decompress_in_memory=False) as hdul:
            hdu = hdul[1]
            assert isinstance(hdu, fits.CompImageHDU)
            assert hdu.data.shape == (32, 32)
        with fits.open(path, disable_image_compression=True) as raw:
            assert raw[1].header["ZCMPTYPE"] == "GZIP_1"


def test_run_batch_writes_expected_layout(batch_runs: tuple[Path, Path]) -> None:
    out, _ = batch_runs
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert files == [
        "SHA256SUMS",
        "contact_sheets/star_a.png",
        "contact_sheets/star_b.png",
        "contact_sheets/star_c.png",
        "evidence_packets/star_a.json",
        "evidence_packets/star_b.json",
        "evidence_packets/star_c.json",
        "metrics.json",
        "result.json",
    ]


def test_run_batch_is_byte_deterministic(batch_runs: tuple[Path, Path]) -> None:
    out_a, out_b = batch_runs
    sums_a = parse_sha256sums((out_a / "SHA256SUMS").read_text(encoding="utf-8"))
    sums_b = parse_sha256sums((out_b / "SHA256SUMS").read_text(encoding="utf-8"))
    assert (out_a / "metrics.json").read_bytes() == (out_b / "metrics.json").read_bytes()
    assert (out_a / "result.json").read_bytes() == (out_b / "result.json").read_bytes()
    for rel_path, digest in sums_b.items():
        assert sums_a[rel_path] == digest
    for rel_path, digest in sums_a.items():
        assert sha256_file(out_a / rel_path) == digest


def test_metrics_json_is_canonical(batch_runs: tuple[Path, Path]) -> None:
    out, _ = batch_runs
    text = (out / "metrics.json").read_text(encoding="utf-8")
    assert canonical_json(json.loads(text)) == text
    for token in ("NaN", "Infinity"):
        assert token not in text
    assert str(out) not in text


def test_result_json_matches_metrics_sha(batch_runs: tuple[Path, Path]) -> None:
    out, _ = batch_runs
    result = SandboxBatchResult.model_validate_json((out / "result.json").read_bytes())
    digest = hashlib.sha256((out / "metrics.json").read_bytes()).hexdigest()
    assert result.metrics_sha256 == digest
    assert result.run_id == "smoke_3star"
    assert [p.candidate.candidate_id for p in result.packets] == ["star_a", "star_b", "star_c"]
    packet = EvidencePacket.model_validate_json(
        (out / "evidence_packets" / "star_b.json").read_bytes()
    )
    assert packet == result.packets[1]
    assert packet.provenance_numbers == packet.metrics
    assert len(packet.artifact_manifest_sha256) == 64


def test_smoke_verdicts(batch_runs: tuple[Path, Path]) -> None:
    out, _ = batch_runs
    candidates = load_metrics(out)["candidates"]
    assert isinstance(candidates, dict)
    star_a, star_b, star_c = candidates["star_a"], candidates["star_b"], candidates["star_c"]
    assert star_a["passed"]["sed_grid_bic"] is False
    assert "sed_grid_bic:NO_SIGNIFICANT_EXCESS" in star_a["flags"]
    assert star_b["passed"] == {
        "cutout_aperture_metrics": True,
        "hotdog_blend_prior": True,
        "sed_grid_bic": True,
    }
    assert star_b["metrics"]["sed_grid_bic.best_t_dust_k"] == 300.0
    assert star_c["passed"]["sed_grid_bic"] is True
    assert star_c["triggered_mimic"]["hotdog_blend_prior"] is True
    assert "hotdog_blend_prior:SECONDARY_PEAK" in star_c["flags"]
    assert "hotdog_blend_prior:CENTROID_OFFSET" in star_c["flags"]


def test_process_level_sha256_parity(
    batch_runs: tuple[Path, Path], plane_b_subprocess_report: dict[str, Any]
) -> None:
    out_ref, _ = batch_runs
    assert plane_b_subprocess_report["returncode"] == 0
    summary = plane_b_subprocess_report["summary"]
    out = Path(plane_b_subprocess_report["out_dir"])
    assert summary["n_candidates"] == 3
    assert summary["metrics_sha256"] == sha256_file(out_ref / "metrics.json")
    assert (out / "metrics.json").read_bytes() == (out_ref / "metrics.json").read_bytes()
    assert (out / "result.json").read_bytes() == (out_ref / "result.json").read_bytes()


def test_relocated_fixture_gives_identical_metrics(
    smoke_dir: Path, batch_runs: tuple[Path, Path], tmp_path: Path
) -> None:
    out_ref, _ = batch_runs
    moved = tmp_path / "inputs"
    shutil.copytree(smoke_dir, moved)
    outcome = run_batch(moved / "batch.json", tmp_path / "out", contact_sheets=False)
    assert outcome.metrics_sha256 == sha256_file(out_ref / "metrics.json")
    assert not (tmp_path / "out" / "contact_sheets").exists()


def write_request(tmp_path: Path, smoke_dir: Path, **updates: object) -> Path:
    payload = json.loads((smoke_dir / "batch.json").read_text(encoding="utf-8"))
    payload["input_dir"] = str(smoke_dir)
    payload.update(updates)
    path = tmp_path / "batch.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_invalid_inputs_exit_2(
    tmp_path: Path, smoke_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = str(tmp_path / "out")
    assert main(["run-batch", str(tmp_path / "missing.json"), out]) == 2
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    assert main(["run-batch", str(bad_json), out]) == 2
    assert main(["run-batch", str(write_request(tmp_path, smoke_dir, run_id="")), out]) == 2
    unknown = write_request(tmp_path, smoke_dir, falsifiers=["does_not_exist"])
    assert main(["run-batch", str(unknown), out]) == 2
    cand = {"candidate_id": "../escape", "ra_deg": 1.0, "dec_deg": 1.0}
    assert main(["run-batch", str(write_request(tmp_path, smoke_dir, candidates=[cand])), out]) == 2
    assert "error" in capsys.readouterr().err
    with pytest.raises(SystemExit) as info:
        main(["no-such-command"])
    assert info.value.code == 2


def test_empty_falsifier_list_uses_defaults(tmp_path: Path, smoke_dir: Path) -> None:
    request = write_request(tmp_path, smoke_dir, falsifiers=[])
    assert main(["run-batch", str(request), str(tmp_path / "out"), "--no-contact-sheets"]) == 0
    metrics = load_metrics(tmp_path / "out")
    assert metrics["falsifiers"] == [
        "cutout_aperture_metrics",
        "sed_grid_bic",
        "hotdog_blend_prior",
    ]


def test_verify_handoff_command(batch_runs: tuple[Path, Path], tmp_path: Path) -> None:
    out, _ = batch_runs
    packet_path = out / "evidence_packets" / "star_b.json"
    packet = EvidencePacket.model_validate_json(packet_path.read_bytes())
    key = "sed_grid_bic.delta_bic"
    good = ForensicDossier(
        candidate_id="star_b",
        summary=f"Warm excess with delta BIC {packet.metrics[key]:.1f}.",
        claimed_numbers=[ClaimedNumber(metric_key=key, value=round(packet.metrics[key], 2))],
        recommended_verdict=VerdictCode.ESCALATE_TIER4,
    )
    dossier_path = tmp_path / "dossier.json"
    dossier_path.write_text(good.to_strict_json(), encoding="utf-8")
    handoff_path = tmp_path / "handoff.json"
    assert main(["verify-handoff", str(packet_path), str(dossier_path), str(handoff_path)]) == 0
    handoff = VerifiedRefereeHandoff.model_validate_json(handoff_path.read_bytes())
    assert handoff.verified_numbers == {key: packet.metrics[key]}

    bad = good.model_copy(
        update={"claimed_numbers": [ClaimedNumber(metric_key=key, value=12345.6)]}
    )
    dossier_path.write_text(bad.to_strict_json(), encoding="utf-8")
    assert main(["verify-handoff", str(packet_path), str(dossier_path), str(handoff_path)]) == 1


def test_check_ast_and_list_tools(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    safe = tmp_path / "safe.py"
    safe.write_text("import math\nprint(math.pi)\n", encoding="utf-8")
    unsafe = tmp_path / "unsafe.py"
    unsafe.write_text("import random\nprint(random.random())\n", encoding="utf-8")
    assert main(["check-ast", str(safe)]) == 0
    assert main(["check-ast", str(unsafe)]) == 1
    capsys.readouterr()
    assert main(["list-tools"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert "sed_grid_bic" in listing
    assert all(entry["network_required"] is False for entry in listing.values())


def test_run_batch_consumes_astrometry_and_preserves_survey_statuses(
    smoke_dir: Path, tmp_path: Path
) -> None:
    moved = tmp_path / "inputs"
    shutil.copytree(smoke_dir, moved)
    (moved / "star_b" / "astrometry.json").write_text(
        json.dumps(
            {
                "epoch_jyear": 2016.0,
                "target_epoch_jyear": 2024.0,
                "pmra_mas_yr": 50.0,
                "pmdec_mas_yr": -25.0,
                "parallax_mas": 1.2,
                "parallax_error_mas": 0.4,
            }
        ),
        encoding="utf-8",
    )
    raw_batch = json.loads((moved / "batch.json").read_text(encoding="utf-8"))
    for cand in raw_batch["candidates"]:
        if cand["candidate_id"] == "star_b":
            cand["metadata"]["survey_statuses"] = {
                "gaia_dr4": "OK",
                "neowise": "OK",
                "radio_cutout": "EMPTY_VERIFIED",
                "vetting": "TIMEOUT_UNVERIFIED",
            }
    (moved / "batch.json").write_text(json.dumps(raw_batch), encoding="utf-8")

    out_dir = tmp_path / "out"
    run_batch(moved / "batch.json", out_dir, contact_sheets=False)
    pkt = EvidencePacket.model_validate_json(
        (out_dir / "evidence_packets" / "star_b.json").read_bytes()
    )
    assert pkt.metrics["astrometry.parallax_snr"] == pytest.approx(3.0)
    assert pkt.metrics["astrometry.used_bailer_jones_prior"] == 1.0
    assert pkt.metrics["astrometry.distance_pc"] > 0.0
    assert pkt.metrics["astrometry.epoch_separation_arcsec"] > 0.4
    assert "astrometry:LOW_PARALLAX_SNR_BAILER_JONES_PRIOR" in pkt.flags
    assert pkt.survey_statuses == {
        "gaia_dr4": "OK",
        "neowise": "OK",
        "radio_cutout": "EMPTY_VERIFIED",
        "vetting": "TIMEOUT_UNVERIFIED",
    }


def test_smoke_3star_preserves_exact_golden_metrics_sha256(batch_runs: tuple[Path, Path]) -> None:
    out_a, _ = batch_runs
    assert (
        sha256_file(out_a / "metrics.json")
        == "7295c3c09252f96f7d75906a0137607399bf624de87e1df53c2a377813df5811"
    )


def test_run_batch_consumes_optional_variability_json(smoke_dir: Path, tmp_path: Path) -> None:
    moved = tmp_path / "inputs"
    shutil.copytree(smoke_dir, moved)
    (moved / "star_b" / "variability.json").write_text(
        json.dumps(
            {
                "stetson_j_w1_w2": 0.91,
                "w1_slope_mag_yr": -0.025,
                "w2_slope_mag_yr": -0.021,
                "baseline_years": 10.4,
                "n_epochs_clean": 180,
                "stetson_j_pct": 99.6,
                "w1_slope_pct": 97.2,
                "w2_slope_pct": 96.4,
                "gaia_phot_variable_flag": "VARIABLE",
                "gaia_vari_eclipsing_binary": False,
            }
        ),
        encoding="utf-8",
    )
    (moved / "star_c" / "variability.json").write_text("{bad json", encoding="utf-8")

    out_dir = tmp_path / "out"
    run_batch(moved / "batch.json", out_dir, contact_sheets=False)
    pkt_b = EvidencePacket.model_validate_json(
        (out_dir / "evidence_packets" / "star_b.json").read_bytes()
    )
    assert pkt_b.metrics["variability.stetson_j_w1_w2"] == pytest.approx(0.91)
    assert pkt_b.metrics["variability.stetson_j_pct"] == pytest.approx(99.6)
    assert pkt_b.metrics["variability.w1_slope_pct"] == pytest.approx(97.2)
    assert pkt_b.metrics["variability.w2_slope_pct"] == pytest.approx(96.4)
    assert pkt_b.metrics["variability.baseline_years"] == pytest.approx(10.4)
    assert pkt_b.metrics["variability.n_epochs_clean"] == pytest.approx(180.0)
    assert "variability:VAR_STETSON_J_P99" in pkt_b.flags
    assert "variability:VAR_GAIA_YOUTH_ACTIVITY_CORRELATE" in pkt_b.flags
    assert not any("slope_err" in k or "slope_sigma" in k for k in pkt_b.metrics)

    pkt_c = EvidencePacket.model_validate_json(
        (out_dir / "evidence_packets" / "star_c.json").read_bytes()
    )
    assert "variability:INVALID_VARIABILITY" in pkt_c.flags
