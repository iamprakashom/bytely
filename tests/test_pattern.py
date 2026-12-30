"""Agent-written patterns: matching, and stopping the ones that run away."""

from __future__ import annotations

import time

import pytest

from bytely.query.pattern import PatternError, line_matcher


def test_matches_expressions_literals_and_case() -> None:
    assert line_matcher(r"def \w+\(")("def save(self):")
    assert not line_matcher(r"^save")("def save(self):")
    assert line_matcher("SAVE", ignore_case=True)("def save(self):")
    assert line_matcher("a.b(", fixed=True)("x = a.b(1)")
    assert not line_matcher("a.b", fixed=True)("axb")
    assert line_matcher("A.B", fixed=True, ignore_case=True)("a.b")


def test_an_invalid_pattern_is_explained() -> None:
    with pytest.raises(PatternError, match="Invalid pattern"):
        line_matcher("(")


def test_a_runaway_pattern_is_stopped() -> None:
    matches = line_matcher("(a|aa)+$", line_seconds=0.1)
    started = time.perf_counter()
    with pytest.raises(PatternError, match="too slow"):
        matches("a" * 60 + "!")
    # Generous for a busy CI machine; without a limit this takes hours.
    assert time.perf_counter() - started < 5


def test_many_slow_lines_share_one_limit() -> None:
    matches = line_matcher("a.*", search_seconds=1e-9)
    with pytest.raises(PatternError, match="too slow"):
        all(matches("a") for _ in range(3))
