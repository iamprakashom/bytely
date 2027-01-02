"""Normalize repository paths and test path prefixes."""

import os
import stat
import sys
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


if sys.platform == "win32":

    def _is_junction(info: os.stat_result) -> bool:
        return info.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT

else:

    def _is_junction(info: os.stat_result) -> bool:
        # Junctions exist only on Windows; so does `stat`'s name for them.
        return False


def is_link(path: str) -> bool:
    """Whether `path` is a symbolic link or, on Windows, a directory junction.

    `os.path.islink` misses junctions, which any Windows user can make
    without special rights. One `lstat` answers both.
    """
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISLNK(info.st_mode) or _is_junction(info)


def real_root(root: str) -> str:
    """`root` with every link followed, in the form `resolves_outside` takes."""
    return os.path.normcase(os.path.realpath(root))


def resolves_outside(path: str, resolved_root: str) -> bool:
    """Whether `path` ends outside the root once every link in it is followed.

    Links anywhere along the path count, not only the last part.
    `resolved_root` comes from `real_root`.
    """
    target = os.path.normcase(os.path.realpath(path))
    try:
        return os.path.commonpath((target, resolved_root)) != resolved_root
    except ValueError:  # another drive (Windows)
        return True


def links_outside(path: str, root: str) -> bool:
    """Whether `path` itself is a link to somewhere outside `root`.

    Only a link costs more than one `lstat`: its target is then resolved
    fully, so a chain of links is judged by where it ends. Folders above
    `path` are not checked; the walker never enters linked folders.
    """
    return is_link(path) and resolves_outside(path, real_root(root))
