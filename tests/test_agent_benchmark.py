"""The agent benchmark's grading and bookkeeping, without calling a model."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from types import ModuleType

BENCH = Path(__file__).resolve().parents[1] / "bench"


@pytest.fixture
def agent(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """`bench/agent.py`, which is a script rather than a package module."""
    monkeypatch.syspath_prepend(str(BENCH))
    for name in ("agent", "fetch"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import agent as module

    return module


def test_the_last_answer_line_is_read(agent: ModuleType) -> None:
    text = 'ANSWER: ["x.py#a"]\nNo:\nANSWER: ["./a.py#C.f()",\n "b.py#g"]'
    assert agent.parse_answer(text) == ["a.py#C.f", "b.py#g"]
    assert agent.parse_answer("It is `f` in a.py.") == []
    assert agent.parse_answer("ANSWER: [oops]") == []


def test_grading_is_exact(agent: ModuleType) -> None:
    one = {"kind": "one", "answers": ["a.py#f", "a.py#g"]}
    assert agent.grade(one, ["a.py#g"]) == (True, 1, 0)
    # Naming several to be safe does not count.
    assert agent.grade(one, ["a.py#g", "a.py#h"]) == (False, 1, 1)
    both = {"kind": "all", "answers": ["a.py#f", "a.py#g"]}
    assert agent.grade(both, ["a.py#g", "a.py#f"]) == (True, 2, 0)
    assert agent.grade(both, ["a.py#f"]) == (False, 1, 0)
    assert agent.grade(both, []) == (False, 0, 0)


def test_the_arms_differ_only_in_bytely(
    agent: ModuleType, tmp_path: Path
) -> None:
    plain, helped = (
        agent.command_for(arm, "sonnet", 0.5, tmp_path) for arm in agent.ARMS
    )
    changed = {
        a.partition("=")[0]
        for a, b in zip(plain, helped, strict=True)
        if a != b
    }
    assert changed == {"--allowedTools", "--mcp-config"}
    assert not any("bytely" in part for part in plain)


def test_a_session_is_graded_from_its_events(
    agent: ModuleType, tmp_path: Path
) -> None:
    def tool(name: str, id_: str) -> dict[str, Any]:
        block = {"type": "tool_use", "id": id_, "name": name, "input": {}}
        return {"type": "assistant", "message": {"content": [block]}}

    events = [
        {"type": "system", "subtype": "init"},
        tool("Grep", "1"),
        tool("Grep", "1"),  # the same message, streamed again
        tool("mcp__bytely__bytely_trace_calls", "2"),
        {
            "type": "result",
            "is_error": False,
            "result": 'Found it.\nANSWER: ["a.py#f"]',
            "duration_ms": 2500,
            "total_cost_usd": 0.02,
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": 200,
                "cache_creation_input_tokens": 30,
                "output_tokens": 4,
            },
        },
    ]
    script = tmp_path / "claude.py"
    lines = "\n".join(json.dumps(event) for event in events)
    script.write_text(f"print({lines!r})\n", encoding="utf-8")
    task = {"id": "t", "ask": "?", "kind": "one", "answers": ["a.py#f"]}
    outcome = agent.run_task(
        task, "bytely", 1, tmp_path, [sys.executable, str(script)]
    )
    assert outcome.correct
    assert outcome.error is None
    assert outcome.tokens == 244
    assert outcome.seconds == pytest.approx(2.5)
    assert outcome.tools == {"Grep": 1, "mcp__bytely__bytely_trace_calls": 1}


def test_a_failed_session_is_wrong_and_says_why(
    agent: ModuleType, tmp_path: Path
) -> None:
    script = tmp_path / "claude.py"
    script.write_text("raise SystemExit('not signed in')\n", encoding="utf-8")
    task = {"id": "t", "ask": "?", "kind": "one", "answers": ["a.py#f"]}
    outcome = agent.run_task(
        task, "plain", 1, tmp_path, [sys.executable, str(script)]
    )
    assert not outcome.correct
    assert "not signed in" in outcome.error


def test_the_tasks_are_well_formed(agent: ModuleType) -> None:
    tasks = agent.load_tasks()
    assert len({task["id"] for task in tasks}) == len(tasks) == 20
    assert [len(agent.load_tasks((), name)) for name in agent.SETS] == [10, 10]
    assert {task["kind"] for task in tasks} == {"one", "all"}
    assert {t["repository"] for t in tasks} <= set(agent.load_corpus())
    assert all("#" in answer for t in tasks for answer in t["answers"])
