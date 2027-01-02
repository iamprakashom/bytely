"""Helpers shared by the query commands."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from bytely.util.paths import is_link, real_root, resolves_outside

if TYPE_CHECKING:
    from bytely.graph.types import GraphV1, NodeV1

_WINDOWS = os.name == "nt"

# Relations that describe structure rather than use: a query about who uses
# a symbol skips them.
STRUCTURAL_RELATIONS = frozenset({"contains", "imports"})


def span_lines(span: str) -> tuple[int, int]:
    """`"L12-L40"` → `(12, 40)`."""
    start, _, end = span.partition("-")
    return int(start.lstrip("L")), int((end or start).lstrip("L"))


def location(node: NodeV1) -> str:
    """`path:Lstart-Lend`."""
    return f"{node.path}:{node.span}"


def describe(node: NodeV1) -> str:
    """`name · kind · path:span`."""
    return f"{node.name} · {node.kind} · {location(node)}"


def qualified_name(node: NodeV1) -> str:
    """The node's ID without its path: `Widget.render`, `helper~2`."""
    return node.id.split("#", 1)[1] if "#" in node.id else node.id


def find_symbols(graph: GraphV1, symbol: str) -> list[NodeV1]:
    """Nodes a user-typed symbol names, best matches only.

    Tried in order, and the first tier with any match wins: an exact node ID
    (`src/app.py#main`, or a file path); an exact qualified name
    (`Widget.render`); a qualified-name suffix (`Inner.render` matches
    `Widget.Inner.render`); then a bare name (`render`). `~N` collision
    suffixes are ignored when matching.
    """
    nodes = graph.nodes
    exact = [node for node in nodes if node.id == symbol]
    if exact:
        return exact

    def base(name: str) -> str:
        return name.split("~", 1)[0]

    qualified = [node for node in nodes if base(qualified_name(node)) == symbol]
    if qualified:
        return sorted(qualified, key=lambda node: node.id)
    suffix = [
        node
        for node in nodes
        if node.kind != "file"
        and base(qualified_name(node)).endswith("." + symbol)
    ]
    if suffix:
        return sorted(suffix, key=lambda node: node.id)
    return sorted(
        (node for node in nodes if node.name == symbol),
        key=lambda node: node.id,
    )


def find_file(graph: GraphV1, root: Path, file: str) -> NodeV1 | None:
    """The file node a user-typed path names.

    Accepts a path relative to the repository root, an absolute path (or one
    relative to the current directory that exists), or a unique path suffix
    (`graph/build.py`). A path that leaves the tree (`../x.py`) matches
    nothing.
    """
    files = {node.path: node for node in graph.nodes if node.kind == "file"}
    candidate = file.replace("\\", "/")
    on_disk = Path(file)
    if on_disk.is_absolute() or on_disk.exists():
        try:
            resolved = on_disk.resolve()
        except OSError:
            resolved = None
        if resolved is not None and resolved.is_relative_to(root):
            candidate = resolved.relative_to(root).as_posix()
    # Drop only literal `./` prefixes: `lstrip("./")` would also eat the dot
    # of `.github/…` and turn `../foo.py` into `foo.py`.
    while candidate.startswith("./"):
        candidate = candidate[2:]
    if candidate.startswith("../") or candidate == "..":
        return None
    if candidate in files:
        return files[candidate]
    matches = [path for path in files if path.endswith("/" + candidate)]
    return files[matches[0]] if len(matches) == 1 else None


@dataclass
class SourceReader:
    """Reads source lines relative to a root, caching each file.

    A file that could lead out of the root counts as unreadable: one below
    a linked folder, or one that is itself a link to somewhere outside. The
    walker already skips those, so this only matters if the tree changes
    after the graph was refreshed.
    """

    root: Path
    unreadable: set[str] = field(default_factory=set)
    _cache: dict[str, list[str]] = field(default_factory=dict)
    _real_root: str = field(init=False, repr=False)
    _prefix: str = field(init=False, repr=False)
    _linked_folders: dict[str, bool] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Resolve the root once, not for every file read."""
        self._real_root = real_root(str(self.root))
        self._prefix = str(self.root).rstrip("\\/") + os.sep

    def lines(self, path: str) -> list[str]:
        """All lines of a file, without line endings (empty if unreadable)."""
        if path not in self._cache:
            try:
                if self._may_leave_root(path):
                    raise PermissionError(path)
                with open(self._prefix + path, "rb") as handle:
                    data = handle.read().decode("utf-8")
            except (OSError, UnicodeDecodeError):
                data = ""
                self.unreadable.add(path)
            self._cache[path] = data.splitlines()
        return self._cache[path]

    def _may_leave_root(self, path: str) -> bool:
        """Whether reading `path` could reach a file outside the root.

        Like the walker, a path through a linked folder is refused outright,
        at one `lstat` per folder, cached; resolving every file fully would
        slow a search down by a third on Windows. Only a file that is itself
        a link is resolved, to see where it ends. Plain string operations
        keep the rest cheap, as this runs for every file a search reads.
        """
        if _WINDOWS:
            # A colon is a drive or a hidden stream, never part of a name.
            if ":" in path:
                return True
            path = path.replace("\\", "/")
        if path.startswith("/") or ".." in path.split("/"):
            return True
        if self._through_linked_folder(path.rpartition("/")[0]):
            return True
        source = self._prefix + path
        return is_link(source) and resolves_outside(source, self._real_root)

    def _through_linked_folder(self, folder: str) -> bool:
        """Whether `folder`, relative to the root, is or lies in a link."""
        if not folder:
            return False
        linked = self._linked_folders.get(folder)
        if linked is None:
            linked = self._through_linked_folder(
                folder.rpartition("/")[0]
            ) or is_link(self._prefix + folder)
            self._linked_folders[folder] = linked
        return linked

    def span(self, node: NodeV1, limit: int | None = None) -> list[str]:
        """The node's source lines, optionally only the first `limit`."""
        start, end = span_lines(node.span)
        lines = self.lines(node.path)[start - 1 : end]
        return lines if limit is None else lines[:limit]


def numbered(lines: list[str], first_line: int, indent: str = "  ") -> str:
    """Lines prefixed with their line numbers."""
    width = len(str(first_line + max(len(lines) - 1, 0)))
    return "\n".join(
        f"{indent}{first_line + offset:>{width}}  {line}"
        for offset, line in enumerate(lines)
    )
