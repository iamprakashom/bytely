"""What a plain search would have returned for the same answer.

`tokens saved` compares a reply with this. Nobody can measure the search an
agent did not run, so this counts real lines of the repository that one could
not have done without: the lines `grep -n` prints for the names looked up,
and the definition lines of the files the callers are in, because a match
does not say which function it is inside. A question in plain words counts
the best answer's code and its file's definitions.

It leaves out wrong turns and repeated reads, and never counts a file as read
whole.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from bytely.query.common import SourceReader, span_lines

if TYPE_CHECKING:
    from collections.abc import Iterable

    from bytely.graph.types import GraphV1, NodeV1

# No question of the agent trial in `bench/agent.toml` took more output than
# this (about 6,250 tokens) to answer with grep and reads, so a query that
# covers half the repository does not claim more.
MAX_PLAIN_CHARS = 25_000


@dataclass
class PlainSearch:
    """Collects the lines a plain search shows, each counted once."""

    graph: GraphV1
    reader: SourceReader
    _lines: dict[tuple[str, int], int] = field(default_factory=dict)
    _definitions: dict[str, list[NodeV1]] | None = None

    @property
    def chars(self) -> int:
        """The size of everything collected, up to `MAX_PLAIN_CHARS`."""
        return min(sum(self._lines.values()), MAX_PLAIN_CHARS)

    def match(self, path: str, number: int) -> None:
        """One line as grep prints it: `path:number:text`."""
        lines = self.reader.lines(path)
        if 1 <= number <= len(lines):
            self._add(path, number, f"{path}:{number}:{lines[number - 1]}\n")

    def find(self, name: str, paths: Iterable[str]) -> None:
        """`grep -nw name` in some files."""
        word = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)")
        for path in paths:
            for number, line in enumerate(self.reader.lines(path), start=1):
                if name in line and word.search(line):
                    self.match(path, number)

    def definitions(self, path: str) -> None:
        """`grep -n` in one file for the line each definition is named on."""
        if self._definitions is None:
            self._definitions = {}
            for node in self.graph.nodes:
                if node.kind != "file":
                    self._definitions.setdefault(node.path, []).append(node)
        lines = self.reader.lines(path)
        for node in self._definitions.get(path, []):
            start, end = span_lines(node.span)
            # A span can open with decorators or a comment.
            named = (
                number
                for number in range(start, min(end, len(lines)) + 1)
                if node.name in lines[number - 1]
            )
            number = next(named, start)
            if number <= len(lines):
                self._add(path, number, f"{number}:{lines[number - 1]}\n")

    def read(self, node: NodeV1) -> None:
        """A definition's code, with line numbers."""
        start, _ = span_lines(node.span)
        for number, line in enumerate(self.reader.span(node), start=start):
            self._add(node.path, number, f"{number}\t{line}\n")

    def _add(self, path: str, number: int, shown: str) -> None:
        size = max(len(shown), self._lines.get((path, number), 0))
        self._lines[path, number] = size
