"""`bytely callers`: who uses a symbol, or what it uses, from the graph edges.

Edges are exact (resolved during the build), not a text search. `contains`
and `imports` are structure, not use, so they are skipped. With a depth
above one, the walk continues from each newly reached symbol: the blast
radius of a change (`--direction in`) or everything a symbol depends on
(`--direction out`).

An answer an agent cannot check costs more than it saves: it greps and reads
the same files again. So each call comes with the line that makes it, and a
search for callers ends by saying which other calls to the same name exist
that no edge explains.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from bytely.query.common import (
    STRUCTURAL_RELATIONS,
    Definitions,
    SourceReader,
    describe,
    display_name,
    span_lines,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from bytely.graph.types import EdgeV1, GraphV1, NodeV1
    from bytely.query.plain import PlainSearch

Direction = Literal["in", "out"]
ARROW = {"in": "←", "out": "→"}
MAX_REPORTED = 400
# Call lines shown per edge, and calls listed that no edge explains. More of
# the latter than MAX_UNTIED means a common name (`get`): only counted.
MAX_CALL_LINES = 2
MAX_UNTIED = 8
MAX_LINE_CHARS = 120
_COMMENT = ("#", "//", "/*", "*")
_DEFINES = re.compile(r"\b(?:def|fn|function|class|struct)\s+$")


def render_callers(
    graph: GraphV1,
    seeds: list[NodeV1],
    *,
    direction: Direction = "in",
    depth: int | None = 1,
    limit: int = MAX_REPORTED,
    reader: SourceReader | None = None,
    plain: PlainSearch | None = None,
) -> str:
    """Each seed with the edges reached from it, level by level.

    `depth=None` walks the whole connected closure in that direction. At
    most `limit` edges are listed per seed; a note says when more exist.
    With a `reader`, calls are shown with their source lines (see above).
    `plain` collects what finding the same edges by hand would show.
    """
    nodes = {node.id: node for node in graph.nodes}
    adjacent: dict[str, list[EdgeV1]] = {}
    for edge in graph.edges:
        if edge.relation in STRUCTURAL_RELATIONS or edge.source == edge.target:
            continue
        key = edge.target if direction == "in" else edge.source
        adjacent.setdefault(key, []).append(edge)
    for edges in adjacent.values():
        edges.sort(key=lambda edge: (edge.relation, edge.source, edge.target))

    calls = _Calls(graph, reader) if reader is not None else None
    looked_up: dict[str, NodeV1] = {}
    blocks = []
    for seed in seeds:
        lines = [describe(seed)]
        # A file stands for everything defined in it: callers target the
        # symbols, never the file node, so start from all of them.
        starts = [seed.id] + (
            sorted(
                node.id
                for node in graph.nodes
                if node.path == seed.path and node.kind != "file"
            )
            if seed.kind == "file"
            else []
        )
        seen = set(starts)
        queue: deque[tuple[str, int]] = deque((start, 1) for start in starts)
        reported = 0
        truncated = False
        while queue and not truncated:
            current, level = queue.popleft()
            if depth is not None and level > depth:
                continue
            if current in nodes:
                looked_up[current] = nodes[current]
            for edge in adjacent.get(current, []):
                other = edge.source if direction == "in" else edge.target
                if other in seen:
                    continue
                if reported >= limit:
                    truncated = True
                    break
                seen.add(other)
                indent = "  " * level
                via = (
                    f"  (via {display_name(nodes[current])})"
                    if current != seed.id and current in nodes
                    else ""
                )
                confidence = (
                    "" if edge.confidence == "extracted" else " [inferred]"
                )
                target = nodes.get(other)
                shown = (
                    describe(target)
                    if target is not None
                    else f"{other} (external)"
                )
                lines.append(
                    f"{indent}{edge.relation} {ARROW[direction]} "
                    f"{shown}{confidence}{via}"
                )
                if calls is not None and edge.relation == "calls":
                    lines.extend(
                        f"{indent}  {line}" for line in calls.lines(edge)
                    )
                reported += 1
                if plain is not None and current in nodes:
                    _find_by_hand(plain, nodes[current], target, direction)
                if target is not None:
                    queue.append((other, level + 1))
        if len(lines) == 1:
            lines.append(
                "  (no callers)" if direction == "in" else "  (no calls)"
            )
        elif truncated:
            lines.append(f"  … stopped after {limit} symbols; more exist")
        blocks.append("\n".join(lines))
    if calls is not None and direction == "in":
        note = calls.untied(looked_up.values())
        if note:
            blocks.append(note)
    return "\n\n".join(blocks) + "\n"


def _find_by_hand(
    plain: PlainSearch,
    node: NodeV1,
    other: NodeV1 | None,
    direction: Direction,
) -> None:
    """What it takes to find one edge without the graph."""
    if direction == "out":
        plain.read(node)
    elif other is not None:
        plain.find(node.name, {node.path, other.path})
        plain.definitions(other.path)


@dataclass
class _Calls:
    """The source lines behind `calls` edges."""

    graph: GraphV1
    reader: SourceReader
    definitions: Definitions = field(init=False)
    nodes: dict[str, NodeV1] = field(init=False)

    def __post_init__(self) -> None:
        self.definitions = Definitions(self.graph)
        self.nodes = {node.id: node for node in self.graph.nodes}

    def lines(self, edge: EdgeV1) -> list[str]:
        """`L12: code`, where the edge's source calls its target.

        Empty when the call uses another name (`import x as y`).
        """
        source = self.nodes.get(edge.source)
        target = self.nodes.get(edge.target)
        if source is None or target is None:
            return []
        start, end = span_lines(source.span)
        found = [
            f"L{number}: {_shorten(line)}"
            for number, line in self._calls(target.name, source.path)
            if start <= number <= end
            and self.definitions.at(source.path, number).id == source.id
        ]
        more = len(found) - MAX_CALL_LINES
        return found[:MAX_CALL_LINES] + (
            [f"… +{more} more"] if more > 0 else []
        )

    def untied(self, targets: Iterable[NodeV1]) -> str:
        """The calls that share a target's name but have no edge to explain it.

        They may be calls to it that the graph missed, so they are named
        rather than left for the agent to find, or to miss.
        """
        names = sorted({node.name for node in targets if node.kind != "file"})
        if not names:
            return ""
        explained = {
            (edge.source, self.nodes[edge.target].name)
            for edge in self.graph.edges
            if edge.relation == "calls" and edge.target in self.nodes
        }
        listed: list[str] = []
        counted: list[str] = []
        for name in names:
            found = [
                (path, number, line, source)
                for path in self.definitions.paths
                for number, line in self._calls(name, path)
                if ((source := self.definitions.at(path, number)).id, name)
                not in explained
            ]
            if len(found) > MAX_UNTIED:
                counted.append(f"{len(found)} of `{name}`")
                continue
            listed.extend(
                f"  {path}:{number}: {_shorten(line)}"
                + (
                    f"  (in {display_name(source)})"
                    if source.kind != "file"
                    else ""
                )
                for path, number, line, source in found
            )
        shown = ", ".join(f"`{name}`" for name in names[:3])
        if len(names) > 3:
            shown = f"these {len(names)} names"
        if not listed and not counted:
            return (
                "Every indexed file was searched: no other call to "
                f"{shown} by name."
            )
        head = "Other calls to the same name, target unknown:"
        if counted:
            listed.append(
                f"  too many to list: {', '.join(counted)} "
                "(search for the pattern to see them)"
            )
        return "\n".join([head, *listed])

    def _calls(self, name: str, path: str) -> list[tuple[int, str]]:
        """The lines of a file that call something named `name`."""
        call = re.compile(rf"(?<!\w){re.escape(name)}(?:::<[^()]*>)?\s*\(")
        found = []
        for number, line in enumerate(self.reader.lines(path), start=1):
            if name not in line or line.lstrip().startswith(_COMMENT):
                continue
            match = call.search(line)
            if match is None or _DEFINES.search(line[: match.start()]):
                continue
            # A method defined without a keyword: `save(items) {` in a class.
            node = self.definitions.at(path, number)
            if node.name == name and span_lines(node.span)[0] == number:
                continue
            found.append((number, line))
        return found


def _shorten(line: str) -> str:
    text = line.strip()
    if len(text) <= MAX_LINE_CHARS:
        return text
    return text[: MAX_LINE_CHARS - 1] + "…"
