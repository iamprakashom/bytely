"""Normalize repository paths and test path prefixes."""

import os
from pathlib import Path, PurePosixPath


def rel_posix(root: str, abs_path: str) -> str:
    """Return the POSIX-style relative path from root to abs_path."""
    try:
        # pathlib.relative_to will fail if abs_path is not under root.
        # But we only use this when we know it is.
        rel = Path(abs_path).relative_to(Path(root))
        return PurePosixPath(rel).as_posix()
    except ValueError:
        return abs_path.replace("\\", "/")


def normalize_path_prefix(prefix: str) -> str:
    """Normalize a directory prefix string for matching.

    '' -> ''
    'foo' -> 'foo/'
    'foo/' -> 'foo/'
    """
    if not prefix:
        return ""
    p = prefix.replace("\\", "/")
    return p if p.endswith("/") else p + "/"


def dir_prefix_match(prefix: str, path: str) -> bool:
    """Check if the path is strictly under the directory prefix."""
    if not prefix:
        return True
    return path.replace("\\", "/").startswith(normalize_path_prefix(prefix))


def links_outside(path: str, root: str) -> bool:
    """Whether `path` is a symbolic link to somewhere outside `root`.

    Only a link costs more than one `lstat`: its target is then resolved
    fully, so a chain of links is judged by where it ends.
    """
    if not os.path.islink(path):
        return False
    target = os.path.normcase(os.path.realpath(path))
    real_root = os.path.normcase(os.path.realpath(root))
    try:
        return os.path.commonpath((target, real_root)) != real_root
    except ValueError:  # another drive (Windows)
        return True
