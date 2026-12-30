"""Does Bytely help a real coding agent? Ask Claude Code with and without it.

Usage:
    python bench/agent.py [TASK ...] [--set known|unseen] [--runs 1]
                          [--model sonnet] [--max-usd 0.50] [--json OUT]

Needs the `claude` command, signed in: it uses your own plan or API account,
and no key is read here. Fetch the repositories first:
`python bench/fetch.py click requests django mcp-sdk`.

Every task in `agent.toml` runs twice, as separate sessions that differ only
in their tools:

- `plain`: Claude Code's Read, Grep, and Glob
- `bytely`: the same three, plus Bytely's MCP server

Your own settings, hooks, and MCP servers are left out of both. The graph is
kept outside the repository, so neither side can grep Bytely's files. Answers
are graded against fixed definitions, not by another model:

- `correct`: tasks answered exactly right
- `tokens`: all input (cached or not) and output tokens, per task
- `cost`: what Claude Code reports for the session at API prices, per task

Agents vary from run to run, so use `--runs 3` before quoting a number.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fetch import BENCH_DIR, load_corpus, tree_path

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

TASKS_FILE = BENCH_DIR / "agent.toml"
ARMS = ("plain", "bytely")
SETS = ("known", "unseen")
FILE_TOOLS = ("Read", "Grep", "Glob")
TIMEOUT_SECONDS = 600
SYSTEM_PROMPT = (
    "You answer questions about the code in the current directory. Work it "
    "out from the code, not from memory, and stop as soon as you are sure. "
    'End with one line: ANSWER: followed by a JSON list of "file#name" '
    "strings, with the path relative to the current directory and the name "
    "qualified by its class, such as "
    '["src/pkg/cart.py#Cart.total"]. Name exactly one definition unless the '
    "question asks for several."
)


@dataclass
class Outcome:
    """How one session went."""

    task: str
    arm: str
    run: int
    correct: bool
    found: int
    wrong: int
    expected: int
    tokens: int
    cost_usd: float
    seconds: float
    tools: dict[str, int] = field(default_factory=dict)
    answer: list[str] = field(default_factory=list)
    error: str | None = None


def load_tasks(
    names: Sequence[str] = (), only_set: str | None = None
) -> list[dict[str, Any]]:
    """The tasks, optionally only some of them."""
    with TASKS_FILE.open("rb") as handle:
        tasks: list[dict[str, Any]] = tomllib.load(handle)["task"]
    unknown = sorted(set(names) - {task["id"] for task in tasks})
    if unknown:
        sys.exit(f"not in agent.toml: {', '.join(unknown)}")
    return [
        task
        for task in tasks
        if (not names or task["id"] in names)
        and only_set in (None, task["set"])
    ]


def parse_answer(text: str) -> list[str]:
    """The definitions on the last `ANSWER:` line, or none."""
    lines = re.findall(r"ANSWER:\s*(\[.*?\])", text, re.DOTALL)
    if not lines:
        return []
    try:
        names = json.loads(lines[-1])
    except json.JSONDecodeError:
        return []
    return [
        name.strip().removeprefix("./").removesuffix("()")
        for name in names
        if isinstance(name, str)
    ]


def grade(task: dict[str, Any], answer: Sequence[str]) -> tuple[bool, int, int]:
    """Whether an answer is right, and how many names it got right and wrong."""
    given = set(answer)
    expected = set(task["answers"])
    found = len(given & expected)
    wrong = len(given - expected)
    if task["kind"] == "one":
        return len(given) == 1 and found == 1, found, wrong
    return given == expected, found, wrong


def read_events(lines: Iterable[str]) -> tuple[dict[str, Any], Counter[str]]:
    """The final result and the tool calls in Claude Code's event stream."""
    result: dict[str, Any] = {}
    tools: Counter[str] = Counter()
    seen = set()
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "result":
            result = event
        elif event.get("type") == "assistant":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "tool_use" and block["id"] not in seen:
                    seen.add(block["id"])
                    tools[block["name"]] += 1
    return result, tools


def command_for(arm: str, model: str, max_usd: float, graph: Path) -> list[str]:
    """The `claude` command line for one arm; the question goes to stdin."""
    allowed = list(FILE_TOOLS)
    servers: dict[str, Any] = {}
    if arm == "bytely":
        allowed.append("mcp__bytely")
        servers["bytely"] = {
            "command": sys.executable,
            "args": ["-m", "bytely", "--dir", str(graph), "mcp", "."],
        }
    return [
        "claude",
        "--print",
        "--verbose",
        "--output-format=stream-json",
        f"--model={model}",
        f"--max-budget-usd={max_usd}",
        f"--system-prompt={SYSTEM_PROMPT}",
        f"--tools={','.join(FILE_TOOLS)}",
        f"--allowedTools={','.join(allowed)}",
        "--strict-mcp-config",
        f"--mcp-config={json.dumps({'mcpServers': servers})}",
        "--setting-sources=",
        "--no-session-persistence",
    ]


def run_task(
    task: dict[str, Any],
    arm: str,
    run: int,
    tree: Path,
    command: list[str],
) -> Outcome:
    """Run one session and grade its answer."""
    outcome = Outcome(
        task["id"], arm, run, False, 0, 0, len(task["answers"]), 0, 0.0, 0.0
    )
    try:
        completed = subprocess.run(
            command,
            cwd=tree,
            input=task["ask"],
            capture_output=True,
            encoding="utf-8",
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        outcome.error = f"no answer in {TIMEOUT_SECONDS} seconds"
        return outcome
    result, tools = read_events(completed.stdout.splitlines())
    outcome.tools = dict(tools)
    if not result:
        outcome.error = completed.stderr.strip()[-300:] or "no result"
        return outcome
    usage = result.get("usage") or {}
    outcome.tokens = sum(
        int(usage.get(kind) or 0)
        for kind in (
            "input_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
            "output_tokens",
        )
    )
    outcome.cost_usd = float(result.get("total_cost_usd") or 0)
    outcome.seconds = float(result.get("duration_ms") or 0) / 1000
    text = str(result.get("result") or "")
    if result.get("is_error"):
        outcome.error = text[:300] or str(result.get("subtype"))
        return outcome
    outcome.answer = parse_answer(text)
    outcome.correct, outcome.found, outcome.wrong = grade(task, outcome.answer)
    return outcome


def print_table(outcomes: Sequence[Outcome]) -> None:
    """One row per arm. Failed sessions count as wrong, and are listed."""
    print("| | Correct | Tokens | Cost | Seconds | Tool calls |")
    print("| --- | --: | --: | --: | --: | --: |")
    for arm in ARMS:
        group = [o for o in outcomes if o.arm == arm]
        if not group:
            continue
        right = sum(o.correct for o in group)
        calls = [sum(o.tools.values()) for o in group]
        print(
            f"| {arm} | {right}/{len(group)} "
            f"| {statistics.mean(o.tokens for o in group):,.0f} "
            f"| ${statistics.mean(o.cost_usd for o in group):.3f} "
            f"| {statistics.mean(o.seconds for o in group):.0f} "
            f"| {statistics.mean(calls):.1f} |"
        )
    unused = sum(
        o.arm == "bytely"
        and not any(name.startswith("mcp__bytely") for name in o.tools)
        for o in outcomes
    )
    if unused:
        print(f"\nThe agent had Bytely but did not use it in {unused} runs.")
    for o in outcomes:
        if o.error:
            print(f"\n{o.task} ({o.arm}, run {o.run}) failed: {o.error}")


def main() -> int:
    """Run the tasks with and without Bytely, and compare."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tasks", nargs="*")
    parser.add_argument("--set", choices=SETS, help="only this set of tasks")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--model", default="sonnet")
    parser.add_argument(
        "--max-usd", type=float, default=0.50, help="limit per session"
    )
    parser.add_argument("--json", type=Path, help="write every outcome here")
    args = parser.parse_args()
    if shutil.which("claude") is None:
        sys.exit("the `claude` command is not installed")

    tasks = load_tasks(args.tasks, args.set)
    corpus = load_corpus()
    outcomes: list[Outcome] = []
    with tempfile.TemporaryDirectory(prefix="bytely-agent-") as work:
        trees: dict[str, Path] = {}
        for name in dict.fromkeys(task["repository"] for task in tasks):
            source = tree_path(name, corpus[name])
            if not source.is_dir():
                sys.exit(f"{name} is not fetched; run bench/fetch.py {name}")
            # A clean copy: an earlier benchmark may have left a graph inside.
            trees[name] = Path(work, name)
            shutil.copytree(
                source,
                trees[name],
                ignore=lambda folder, _names, top=str(source): (
                    {".git", "bytely"} if folder == top else set()
                ),
            )
            subprocess.run(
                [
                    *(sys.executable, "-m", "bytely"),
                    *("--dir", str(Path(work, f"{name}-graph"))),
                    *("build", str(trees[name])),
                ],
                check=True,
                capture_output=True,
            )
        for run in range(1, args.runs + 1):
            for index, task in enumerate(tasks):
                # Take turns going first, so that neither arm always runs on
                # a warm prompt cache.
                order = ARMS if (index + run) % 2 else ARMS[::-1]
                for arm in order:
                    name = task["repository"]
                    command = command_for(
                        arm,
                        args.model,
                        args.max_usd,
                        Path(work, f"{name}-graph"),
                    )
                    outcome = run_task(task, arm, run, trees[name], command)
                    if outcome.error and not outcomes:
                        # Most likely not signed in, so the rest would fail.
                        sys.exit(f"the first session failed: {outcome.error}")
                    outcomes.append(outcome)
                    mark = "right" if outcome.correct else "wrong"
                    print(
                        f"{task['id']} ({arm}): {mark}, "
                        f"{outcome.found}/{outcome.expected} found, "
                        f"{outcome.tokens:,} tokens",
                        file=sys.stderr,
                    )
    print_table(outcomes)
    if args.json:
        report = {"model": args.model, "runs": [asdict(o) for o in outcomes]}
        args.json.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
