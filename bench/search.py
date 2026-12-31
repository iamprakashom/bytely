"""Score `bytely ask` on questions with known answers (`search.toml`).

Usage:
    python bench/search.py [NAME ...] [--misses] [--json OUT]

Fetch the corpus first: `python bench/fetch.py click requests django flask
httpx rich mcp-sdk`.
Each question is ranked against its repository's graph, and scored by the
position of the first accepted answer:

- `hit@1`, `hit@5`: how often it is first, or among the first five (what
  `bytely_find_code` returns by default)
- `MRR`: the mean of 1 / position, counting 0 beyond the tenth
- `median ms`: time to rank one question, on an already loaded graph

Each is asked twice: alone, and with the other words that an agent would add
(`also`), which is how `bytely_find_code` asks for it.

Tuning and held-out questions are reported apart. `--misses` lists only the
tuning ones, because looking at held-out failures turns them into tuning
questions.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fetch import BENCH_DIR, load_corpus, tree_path

from bytely.graph.refresh import refresh_graph
from bytely.query.ask import rank

if TYPE_CHECKING:
    from collections.abc import Sequence

    from bytely.graph.types import GraphV1

QUESTIONS_FILE = BENCH_DIR / "search.toml"
SPLITS = ("tune", "held-out", "independent")
# Positions past this count as not found.
DEPTH = 10


@dataclass(frozen=True)
class Outcome:
    """How one question went; `position` is None when it was not found."""

    repository: str
    split: str
    ask: str
    position: int | None
    seconds: float
    first: str | None
    guided: bool = False


def load_questions(names: Sequence[str] = ()) -> list[dict[str, Any]]:
    """The questions, optionally only those about some repositories."""
    with QUESTIONS_FILE.open("rb") as handle:
        questions: list[dict[str, Any]] = tomllib.load(handle)["question"]
    known = {question["repository"] for question in questions}
    unknown = sorted(set(names) - known)
    if unknown:
        sys.exit(f"no questions about: {', '.join(unknown)}")
    return [q for q in questions if not names or q["repository"] in names]


def base_id(node_id: str) -> str:
    """A node ID without the `~2` that tells same-named siblings apart."""
    path, _, name = node_id.partition("#")
    return f"{path}#{name.partition('~')[0]}" if name else path


def position_of(answers: Sequence[str], ranked: Sequence[str]) -> int | None:
    """Where the first accepted answer is in `ranked`, counting from 1."""
    accepted = set(answers)
    for position, node_id in enumerate(ranked[:DEPTH], start=1):
        if base_id(node_id) in accepted:
            return position
    return None


def summarize(outcomes: Sequence[Outcome]) -> dict[str, float]:
    """The scores of some questions together."""
    count = len(outcomes)
    positions = [o.position for o in outcomes if o.position is not None]
    return {
        "questions": count,
        "hit@1": sum(p == 1 for p in positions) / count,
        "hit@5": sum(p <= 5 for p in positions) / count,
        "MRR": sum(1 / p for p in positions) / count,
        "median ms": statistics.median(o.seconds for o in outcomes) * 1000,
    }


def ask(
    graph: GraphV1, question: dict[str, Any], *, guided: bool = False
) -> Outcome:
    """Rank one question, `guided` by its other words, and find its answer."""
    began = time.perf_counter()
    hits = rank(graph, question["ask"], also=question["also"] if guided else "")
    seconds = time.perf_counter() - began
    ranked = [hit.node.id for hit in hits[:DEPTH]]
    return Outcome(
        question["repository"],
        question["split"],
        question["ask"],
        position_of(question["answers"], ranked),
        seconds,
        ranked[0] if ranked else None,
        guided,
    )


def print_table(outcomes: Sequence[Outcome]) -> None:
    """One row per split, then one per repository."""
    groups = [
        (split, [o for o in outcomes if o.split == split]) for split in SPLITS
    ]
    groups += [
        (name, [o for o in outcomes if o.repository == name])
        for name in dict.fromkeys(o.repository for o in outcomes)
    ]
    print("| | Questions | hit@1 | hit@5 | MRR | Median ms |")
    print("| --- | --: | --: | --: | --: | --: |")
    for label, group in groups:
        if group:
            scores = summarize(group)
            print(
                f"| {label} | {len(group)} | {scores['hit@1']:.0%} "
                f"| {scores['hit@5']:.0%} | {scores['MRR']:.2f} "
                f"| {scores['median ms']:.0f} |"
            )


def main() -> int:
    """Score the questions and print a table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--misses", action="store_true")
    parser.add_argument("--json", type=Path, help="write the scores here")
    args = parser.parse_args()

    corpus = load_corpus()
    outcomes: list[Outcome] = []
    questions = load_questions(args.names)
    for name in dict.fromkeys(q["repository"] for q in questions):
        tree = tree_path(name, corpus[name])
        if not tree.is_dir():
            sys.exit(f"{name} is not fetched; run bench/fetch.py {name}")
        graph = refresh_graph(str(tree)).graph
        outcomes += [
            ask(graph, question, guided=guided)
            for guided in (False, True)
            for question in questions
            if question["repository"] == name
        ]
    for guided, title in ((False, "Question alone"), (True, "With `also`")):
        print(f"\n{title}\n")
        print_table([o for o in outcomes if o.guided is guided])

    if args.misses:
        print("\nTuning questions not answered in the first five:")
        for miss in outcomes:
            if miss.split == "tune" and (miss.position or DEPTH) > 5:
                where = miss.position or f"not in the first {DEPTH}"
                way = " (with `also`)" if miss.guided else ""
                print(f"- {miss.repository}: {miss.ask!r}{way}: {where}")
                print(f"  first: {miss.first}")
    if args.json:
        report = {
            f"{split}, with also" if guided else split: summarize(group)
            for guided in (False, True)
            for split in SPLITS
            if (
                group := [
                    o
                    for o in outcomes
                    if o.split == split and o.guided is guided
                ]
            )
        }
        tuning = [asdict(o) for o in outcomes if o.split == "tune"]
        args.json.write_text(
            json.dumps({"scores": report, "tune": tuning}, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
