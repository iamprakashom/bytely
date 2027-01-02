"""Agent-written patterns: matching, and stopping the ones that run away."""

from __future__ import annotations

import itertools
import time
from types import SimpleNamespace

import pytest

from bytely.query import pattern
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


def test_a_runaway_pattern_is_stopped_and_blamed() -> None:
    matches = line_matcher("(a|aa)+$", line_seconds=0.1)
    started = time.perf_counter()
    with pytest.raises(PatternError, match="on a single line") as stopped:
        matches("a" * 60 + "!")
    assert "nested or overlapping repeats" in str(stopped.value)
    # Generous for a busy CI machine; without a limit this takes hours.
    assert time.perf_counter() - started < 5


def test_a_long_search_is_blamed_on_its_size_not_the_pattern() -> None:
    matches = line_matcher("a.*", search_seconds=1e-9)
    with pytest.raises(PatternError, match="too much to search") as stopped:
        all(matches("a") for _ in range(3))
    assert "Narrow it with `in`" in str(stopped.value)
    assert "nested" not in str(stopped.value)


def test_a_line_cut_short_by_the_search_limit_is_not_blamed() -> None:
    # The line alone may take 10 seconds, but the search has 0.1 in all.
    matches = line_matcher("(a|aa)+$", line_seconds=10, search_seconds=0.1)
    with pytest.raises(PatternError, match="too much to search"):
        matches("a" * 60 + "!")


def test_only_a_given_search_limit_stops_a_long_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every reading of the clock is 100 seconds after the last.
    clock = itertools.count(step=100)
    monkeypatch.setattr(
        pattern, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )
    unlimited = line_matcher("a.*")
    assert all(unlimited("a") for _ in range(1000))

    limited = line_matcher("a.*", search_seconds=30)
    with pytest.raises(PatternError, match="stopped after 30 seconds"):
        limited("a")
