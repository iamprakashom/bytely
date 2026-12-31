"""The search benchmark's scoring, and the shape of its question set."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType

BENCH = Path(__file__).resolve().parents[1] / "bench"


@pytest.fixture
def search(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """`bench/search.py`, which is a script rather than a package module."""
    monkeypatch.syspath_prepend(str(BENCH))
    for name in ("search", "fetch"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import search as module

    return module


def test_the_first_accepted_answer_sets_the_position(
    search: ModuleType,
) -> None:
    ranked = ["a.py#f", "a.py#C.g~2", "b.py#h"]
    assert search.position_of(["b.py#h", "a.py#C.g"], ranked) == 2
    assert search.position_of(["a.py"], ranked) is None
    assert search.position_of(["z.py#z"], ["x"] * 10 + ["z.py#z"]) is None


def test_scores_count_missing_answers_as_zero(search: ModuleType) -> None:
    outcomes = [
        search.Outcome("r", "tune", "q", position, 0.002, None)
        for position in (1, 2, 10, None)
    ]
    scores = search.summarize(outcomes)
    assert scores["hit@1"] == pytest.approx(1 / 4)
    assert scores["hit@5"] == pytest.approx(2 / 4)
    assert scores["MRR"] == pytest.approx((1 + 1 / 2 + 1 / 10) / 4)
    assert scores["median ms"] == pytest.approx(2)


def test_the_question_set_is_well_formed(search: ModuleType) -> None:
    questions = search.load_questions()
    assert Counter(q["split"] for q in questions) == {
        "tune": 40,
        "held-out": 20,
        "independent": 60,
    }
    assert len({(q["repository"], q["ask"]) for q in questions}) == 120
    assert {q["repository"] for q in questions} <= set(search.load_corpus())
    assert all("#" in a for q in questions for a in q["answers"])
    assert all(q["also"].strip() for q in questions)
