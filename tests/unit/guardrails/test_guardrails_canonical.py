"""Canonical JSON helpers and trial-correction tool tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from astrav.guardrails.canonical import (
    canonical_json,
    canonical_metrics,
    parse_sha256sums,
    round_sig,
    write_canonical_json,
    write_sha256sums,
)
from astrav.guardrails.stats import TrialCorrectionInput, correct_for_trials

pytestmark = pytest.mark.unit


def test_canonical_json_rejects_nan_and_sorts_keys() -> None:
    assert (
        canonical_json({"b": 1, "a": [1.5, 2]})
        == '{\n  "a": [\n    1.5,\n    2\n  ],\n  "b": 1\n}\n'
    )
    with pytest.raises(ValueError):
        canonical_json({"x": math.nan})
    with pytest.raises(ValueError):
        round_sig(math.inf)


def test_canonical_metrics_round_and_sort() -> None:
    assert canonical_metrics({"z": 1.0 / 3.0, "a": -0.0}) == {"a": 0.0, "z": 0.3333333333}


def test_sha256sums_round_trip(tmp_path: Path) -> None:
    write_canonical_json(tmp_path / "b" / "x.json", {"k": 1})
    (tmp_path / "a.txt").write_bytes(b"hello\n")
    sums = write_sha256sums(tmp_path)
    entries = parse_sha256sums(sums.read_text(encoding="utf-8"))
    assert list(entries) == ["a.txt", "b/x.json"]
    assert entries["a.txt"] == "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"
    with pytest.raises(ValueError):
        parse_sha256sums("deadbeef  file\n")


@settings(max_examples=200, deadline=None)
@given(value=st.floats(allow_nan=False, allow_infinity=False))
def test_round_sig_is_idempotent(value: float) -> None:
    once = round_sig(value)
    assert round_sig(once) == once
    assert json.loads(json.dumps(once)) == once


def test_bonferroni_and_sidak() -> None:
    out = correct_for_trials(TrialCorrectionInput(p_value=0.001, n_effective_trials=100))
    assert out.p_bonferroni == pytest.approx(0.1)
    assert out.p_sidak == pytest.approx(1 - 0.999**100)
    assert not out.significant
    assert (
        correct_for_trials(TrialCorrectionInput(p_value=1.0, n_effective_trials=3)).p_sidak == 1.0
    )


@settings(max_examples=200, deadline=None)
@given(
    p=st.floats(min_value=0.0, max_value=1.0),
    n=st.integers(min_value=1, max_value=10**9),
)
def test_sidak_never_exceeds_bonferroni(p: float, n: int) -> None:
    out = correct_for_trials(TrialCorrectionInput(p_value=p, n_effective_trials=n))
    assert 0.0 <= out.p_sidak <= out.p_bonferroni + 1e-12 <= 1.0 + 1e-12
    assert out.p_bonferroni >= p
