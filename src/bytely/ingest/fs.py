"""Walk repository files while respecting ignore rules.

Every query refreshes the graph, and a refresh walks the whole tree, so the
walk works on plain strings: a `Path` object per file costs more than the
directory listing itself.
"""

import os
from collections.abc import Callable
from pathlib import Path

from pathspec import GitIgnoreSpec

from bytely.util.paths import is_link, links_outside

_BUILT_IN_IGNORES = [
    ".git/",
    "node_modules/",
    "__pycache__/",
    ".venv/",
    "venv/",
]

# (directory the rules are relative to, rules), outermost first.
_Rules = list[tuple[str, GitIgnoreSpec]]


def _ignore_spec(directory: str, *, root: bool) -> GitIgnoreSpec | None:
    try:
        with open(
            os.path.join(directory, ".gitignore"), encoding="utf-8"
        ) as handle:
            patterns = handle.read().splitlines()
    except OSError:
        patterns = []
    if root:
        patterns.extend(_BUILT_IN_IGNORES)
    return GitIgnoreSpec.from_lines(patterns) if patterns else None


def _is_ignored(path: str, rules: _Rules, *, is_directory: bool) -> bool:
    ignored = False
    for base, spec in rules:
        relative = path[len(base.rstrip(os.sep)) + 1 :].replace(os.sep, "/")
        if is_directory:
            relative += "/"
        result = spec.check_file(relative)
        if result.index is not None:
            ignored = bool(result.include)
    return ignored


def walk_dir(
    root: str,
    extensions: list[str],
    *,
    include_file: Callable[[Path], bool] | None = None,
) -> list[str]:
    """Return matching absolute POSIX paths below a directory.

    The walk respects nested ``.gitignore`` files and built-in exclusions.
    It never leaves the directory: linked folders (symbolic links, and
    junctions on Windows) are not entered, even ones that point inside, and
    a file that is a link to somewhere outside is skipped. So a repository
    cannot expose other files on the machine, or walk itself in circles.
    """
    root_dir = str(Path(root).resolve())
    ext_set = set(extensions)
    results = []
    rules_by_directory: dict[str, _Rules] = {}

    for current_dir, directory_names, file_names in os.walk(root_dir):
        prefix = current_dir.rstrip(os.sep) + os.sep
        rules = list(rules_by_directory.get(os.path.dirname(current_dir), []))
        local_spec = _ignore_spec(current_dir, root=current_dir == root_dir)
        if local_spec:
            rules.append((current_dir, local_spec))
        rules_by_directory[current_dir] = rules

        # `os.walk` skips symbolic links to folders but enters junctions.
        directory_names[:] = sorted(
            name
            for name in directory_names
            if not _is_ignored(prefix + name, rules, is_directory=True)
            and not is_link(prefix + name)
        )

        for name in sorted(file_names):
            path = prefix + name
            if os.path.splitext(name)[1] not in ext_set and not (
                include_file and include_file(Path(path))
            ):
                continue
            if not _is_ignored(
                path, rules, is_directory=False
            ) and not links_outside(path, root_dir):
                results.append(path.replace(os.sep, "/"))

    return sorted(results)
