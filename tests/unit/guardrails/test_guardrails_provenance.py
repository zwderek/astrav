"""Tier-2.5 ProvenanceNumberLock tests: hallucinated floats never reach the Referee."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from guardrails_testkit import PacketFactory
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from astrav.core.schemas import (
    ClaimedNumber,
    ForensicDossier,
    VerdictCode,
    VerifiedRefereeHandoff,
)
from astrav.guardrails.provenance import (
    ProvenanceLockError,
    ProvenanceLockInput,
    ProvenanceNumberLockFalsifier,
    check_number_lock,
    extract_text_numbers,
    mint_verified_handoff,
    number_matches,
    number_token_matches,
    run_number_lock_tool,
    shortest_sig_digits,
)

pytestmark = pytest.mark.unit

SNR_KEY = "cutout_aperture_metrics.wise_w4.aperture_snr"


def dossier(
    claims: list[tuple[str, float]] | None = None,
    *,
    summary: str = "Warm mid-infrared excess survives Tier-2.5 review.",
    hypotheses: list[str] | None = None,
    script: str | None = None,
    candidate_id: str = "cand_001",
) -> ForensicDossier:
    return ForensicDossier(
        candidate_id=candidate_id,
        summary=summary,
        hypotheses=hypotheses or [],
        claimed_numbers=[ClaimedNumber(metric_key=k, value=v) for k, v in (claims or [])],
        recommended_verdict=VerdictCode.ESCALATE_TIER4,
        analysis_script=script,
    )


def test_exact_claims_mint_a_verified_handoff(make_packet: PacketFactory) -> None:
    packet = make_packet()
    doc = dossier([(SNR_KEY, 12.3456), ("sed_grid_bic.delta_bic", 41.27)])
    handoff = mint_verified_handoff(packet, doc)
    assert isinstance(handoff, VerifiedRefereeHandoff)
    assert handoff.number_lock_passed is True
    assert handoff.ast_check_passed is True
    assert handoff.minted_by == "astrav.guardrails.provenance"
    assert handoff.verified_numbers == {SNR_KEY: 12.3456, "sed_grid_bic.delta_bic": 41.27}
    assert len(handoff.provenance_sha256) == 64


def test_provenance_digest_is_deterministic(make_packet: PacketFactory) -> None:
    packet = make_packet()
    doc = dossier([(SNR_KEY, 12.35)])
    first = mint_verified_handoff(packet, doc)
    second = mint_verified_handoff(packet, doc)
    assert first.provenance_sha256 == second.provenance_sha256
    other = mint_verified_handoff(packet, dossier([(SNR_KEY, 12.3)]))
    assert other.provenance_sha256 != first.provenance_sha256


@pytest.mark.parametrize("claimed", [12.3456, 12.346, 12.35, 12.3, 12.0, 10.0])
def test_correct_roundings_are_accepted(make_packet: PacketFactory, claimed: float) -> None:
    handoff = mint_verified_handoff(make_packet(), dossier([(SNR_KEY, claimed)]))
    assert handoff.verified_numbers[SNR_KEY] == 12.3456


@pytest.mark.parametrize("claimed", [15.2, 12.36, 12.4, 13.0, 1.23456, -12.3456, 0.0])
def test_hallucinated_floats_are_rejected(make_packet: PacketFactory, claimed: float) -> None:
    with pytest.raises(ProvenanceLockError) as info:
        mint_verified_handoff(make_packet(), dossier([(SNR_KEY, claimed)]))
    assert info.value.report.violations[0].startswith("VALUE_MISMATCH")
    assert not info.value.report.passed


def test_unknown_metric_is_rejected(make_packet: PacketFactory) -> None:
    with pytest.raises(ProvenanceLockError) as info:
        mint_verified_handoff(make_packet(), dossier([("sed_grid_bic.made_up_metric", 1.5)]))
    assert info.value.report.violations == [
        "UNKNOWN_METRIC: 'sed_grid_bic.made_up_metric' is not in the packet"
    ]


def test_falsifier_result_metrics_are_reference_numbers(make_packet: PacketFactory) -> None:
    claims = [("sed_grid_bic.excess_luminosity_fraction", 0.00587)]
    handoff = mint_verified_handoff(make_packet(), dossier(claims))
    assert handoff.verified_numbers == {"sed_grid_bic.excess_luminosity_fraction": 0.0058747565}


def test_hallucinated_text_number_is_rejected(make_packet: PacketFactory) -> None:
    doc = dossier(summary="The W4 SNR is 15.73 and delta BIC is 41.27.")
    report = check_number_lock(make_packet(), doc)
    assert not report.passed
    assert report.violations == ["UNVERIFIED_TEXT_NUMBER: '15.73' matches no packet value"]
    assert report.n_text_numbers == 2


def test_verified_text_numbers_pass(make_packet: PacketFactory) -> None:
    doc = dossier(
        summary="Tier-2.5 verified: SNR 12.35, delta BIC 41.3, T_dust 300 K.",
        hypotheses=["Waste heat with a fraction of 0.0059 of L_star."],
    )
    report = check_number_lock(make_packet(), doc)
    assert report.passed, report.violations
    assert report.n_text_numbers == 3


def test_text_number_check_can_be_disabled(make_packet: PacketFactory) -> None:
    doc = dossier(summary="Invented value 99.99 here.")
    assert check_number_lock(make_packet(), doc, check_text_numbers=False).passed
    with pytest.raises(ProvenanceLockError):
        mint_verified_handoff(make_packet(), doc)


def test_unsafe_analysis_script_is_rejected(make_packet: PacketFactory) -> None:
    doc = dossier(script="import numpy as np\nflux = np.random.normal(size=3)\n")
    with pytest.raises(ProvenanceLockError) as info:
        mint_verified_handoff(make_packet(), doc)
    report = info.value.report
    assert report.ast_report is not None
    assert not report.ast_report.passed
    assert report.violations[0].startswith("AST_GUARD: forbidden-module")


def test_safe_analysis_script_is_accepted(make_packet: PacketFactory) -> None:
    doc = dossier(script="import numpy as np\nprint(np.sqrt(2.0))\n")
    assert mint_verified_handoff(make_packet(), doc).ast_check_passed


def test_candidate_mismatch_is_rejected(make_packet: PacketFactory) -> None:
    with pytest.raises(ProvenanceLockError) as info:
        mint_verified_handoff(make_packet(), dossier(candidate_id="someone_else"))
    assert info.value.report.violations[0].startswith("CANDIDATE_MISMATCH")


def test_nan_claims_cannot_be_constructed() -> None:
    with pytest.raises(ValidationError):
        ClaimedNumber(metric_key="x", value=math.nan)
    with pytest.raises(ValidationError):
        ClaimedNumber(metric_key="x", value=math.inf)


def test_tool_handler_reports_without_minting(make_packet: PacketFactory) -> None:
    inp = ProvenanceLockInput(packet=make_packet(), dossier=dossier([(SNR_KEY, 99.0)]))
    report = run_number_lock_tool(inp)
    assert not report.passed
    assert report.n_claims == 1


def test_text_number_extraction_skips_identifiers() -> None:
    text = "Tier-2.5 and DR3.1 are labels; -12.5 and 3.0e-4 and +7.25 are numbers (1.5)."
    assert extract_text_numbers(text) == ["-12.5", "3.0e-4", "+7.25", "1.5"]


def test_falsifier_reads_packet_and_dossier(tmp_path: Path, make_packet: PacketFactory) -> None:
    packet = make_packet()
    plugin = ProvenanceNumberLockFalsifier()
    missing = plugin.run(packet.candidate, tmp_path)
    assert missing.flags == ["NO_DOSSIER"]
    (tmp_path / "evidence_packet.json").write_text(packet.to_strict_json(), encoding="utf-8")
    (tmp_path / "dossier.json").write_text(
        dossier([(SNR_KEY, 15.2)]).to_strict_json(), encoding="utf-8"
    )
    bad = plugin.run(packet.candidate, tmp_path)
    assert not bad.passed
    assert bad.flags == ["VALUE_MISMATCH"]
    assert bad.metrics["n_violations"] == 1.0
    (tmp_path / "dossier.json").write_text(
        dossier([(SNR_KEY, 12.35)]).to_strict_json(), encoding="utf-8"
    )
    good = plugin.run(packet.candidate, tmp_path)
    assert good.passed
    assert json.loads(good.to_strict_json())["metrics"]["n_verified"] == 1.0


magnitudes = st.floats(min_value=1e-6, max_value=1e9, allow_nan=False, allow_infinity=False)


@settings(max_examples=300, deadline=None)
@given(actual=magnitudes, digits=st.integers(min_value=1, max_value=15), negative=st.booleans())
def test_any_correct_rounding_is_accepted(actual: float, digits: int, negative: bool) -> None:
    value = -actual if negative else actual
    claimed = float(f"{value:.{digits}g}")
    assert number_matches(claimed, value)


@settings(max_examples=300, deadline=None)
@given(
    actual=st.floats(min_value=1e-3, max_value=1e6, allow_nan=False, allow_infinity=False),
    factor=st.one_of(
        st.floats(min_value=1.02, max_value=3.0), st.floats(min_value=0.3, max_value=0.98)
    ),
)
def test_hallucinated_values_off_by_two_percent_are_rejected(actual: float, factor: float) -> None:
    claimed = float(f"{actual * factor:.4g}")
    assume(shortest_sig_digits(claimed) >= 3)
    assert not number_matches(claimed, actual)


@settings(max_examples=100, deadline=None)
@given(value=st.floats(allow_nan=False, allow_infinity=False, width=64))
def test_exact_values_always_match(value: float) -> None:
    assert number_matches(value, value)
    assert shortest_sig_digits(value) <= 17


def test_non_finite_values_never_match() -> None:
    assert not number_matches(math.nan, math.nan)
    assert not number_matches(math.inf, math.inf)
    assert not number_matches(1.0, math.nan)


def test_scientific_notation_without_decimal_point_is_checked(
    make_packet: PacketFactory,
) -> None:
    packet = make_packet({"stats.p_value": 3.2e-7, "stats.flux": 12.3456})
    good = dossier(summary="Found p = 3e-7 at SNR 12.35.")
    assert check_number_lock(packet, good).passed
    bad = dossier(summary="Found p = 9e-7 at SNR 12.35.")
    report = check_number_lock(packet, bad)
    assert not report.passed
    assert report.violations == ["UNVERIFIED_TEXT_NUMBER: '9e-7' matches no packet value"]
    assert extract_text_numbers("p = 3e-7 and \u22122e+3") == ["3e-7", "-2e+3"]


def test_unicode_minus_preserves_sign(make_packet: PacketFactory) -> None:
    packet = make_packet({"cutout_aperture_metrics.wise_w4.aperture_snr": 12.3456})
    bad = dossier(summary="Measured SNR is \u221212.35 in W4.")
    report = check_number_lock(packet, bad)
    assert not report.passed
    assert report.violations == ["UNVERIFIED_TEXT_NUMBER: '-12.35' matches no packet value"]
    neg_packet = make_packet({"cutout_aperture_metrics.wise_w4.aperture_snr": -12.3456})
    assert check_number_lock(neg_packet, bad).passed


def test_trailing_zeros_preserve_free_text_precision(make_packet: PacketFactory) -> None:
    packet = make_packet({"cutout_aperture_metrics.wise_w4.aperture_snr": 14.9})
    bad = dossier(summary="Measured SNR = 10.00 in W4.")
    report = check_number_lock(packet, bad)
    assert not report.passed
    assert report.violations == ["UNVERIFIED_TEXT_NUMBER: '10.00' matches no packet value"]
    tight = make_packet({"cutout_aperture_metrics.wise_w4.aperture_snr": 10.004})
    assert check_number_lock(tight, bad).passed
    assert not number_token_matches("10.00", 14.9)
    assert not number_token_matches("3.0e-7", 3.2e-7)
    assert number_token_matches("3e-7", 3.2e-7)
    assert not number_token_matches("1e1000", 1.0)


def test_falsifier_handles_corrupt_json(tmp_path: Path, make_packet: PacketFactory) -> None:
    packet = make_packet()
    plugin = ProvenanceNumberLockFalsifier()
    (tmp_path / "evidence_packet.json").write_text("{corrupt", encoding="utf-8")
    (tmp_path / "dossier.json").write_text("{}", encoding="utf-8")
    out = plugin.run(packet.candidate, tmp_path)
    assert not out.passed
    assert out.flags == ["INVALID_DOSSIER_INPUTS"]
    (tmp_path / "evidence_packet.json").write_text(packet.to_strict_json(), encoding="utf-8")
    (tmp_path / "dossier.json").write_text("{corrupt", encoding="utf-8")
    out2 = plugin.run(packet.candidate, tmp_path)
    assert not out2.passed
    assert out2.flags == ["INVALID_DOSSIER_INPUTS"]
