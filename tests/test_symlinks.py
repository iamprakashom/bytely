"""Links must not lead the graph or a query out of the repository.

Folder links come in two kinds: symbolic links, and on Windows directory
junctions, which any user can make and which `os.path.islink` does not see.
"""

from __future__ import annotations

import importlib
import shutil
import sys
from typing import TYPE_CHECKING

import pytest

from bytely.graph.refresh import refresh_graph
from bytely.query.common import SourceReader
from bytely.query.service import Workspace, grep_text
from bytely.util.paths import (
    is_link,
    links_outside,
    real_root,
    resolves_outside,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

OUTSIDE = "def leaked():\n    return 'outside'\n"


def _link(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError:  # Windows without developer mode
        pytest.skip("symbolic links are not permitted here")


def _junction(link: Path, target: Path) -> None:
    if sys.platform != "win32":
        pytest.skip("directory junctions exist only on Windows")
    importlib.import_module("_winapi").CreateJunction(str(target), str(link))


def _folder_symlink(link: Path, target: Path) -> None:
    _link(link, target, directory=True)


@pytest.fixture(params=["symlink", "junction"])
def link_folder(request: pytest.FixtureRequest) -> Callable[[Path, Path], None]:
    """Makes `link` a link to the folder `target`, of each kind in turn."""
    return _folder_symlink if request.param == "symlink" else _junction


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository next to a file and a folder it must not expose."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text(OUTSIDE, encoding="utf-8")
    root = tmp_path / "repo"
    root.mkdir()
    (root / "app.py").write_text("def run():\n    pass\n", encoding="utf-8")
    return root


def _paths(root: Path) -> set[str]:
    return {node.path for node in refresh_graph(str(root)).graph.nodes}


def test_links_out_of_the_repository_are_not_indexed(repo: Path) -> None:
    outside = repo.parent / "outside"
    _link(repo / "file.py", outside / "secret.py")
    _link(repo / "folder", outside, directory=True)
    _link(repo / "chain.py", repo / "file.py")
    assert _paths(repo) == {"app.py"}


def test_a_link_inside_the_repository_is_still_indexed(repo: Path) -> None:
    _link(repo / "alias.py", repo / "app.py")
    assert _paths(repo) == {"app.py", "alias.py"}


def test_a_file_replaced_by_a_link_out_is_not_read(repo: Path) -> None:
    assert _paths(repo) == {"app.py"}
    (repo / "app.py").unlink()
    _link(repo / "app.py", repo.parent / "outside" / "secret.py")

    reader = SourceReader(repo)
    assert reader.lines("app.py") == []
    assert reader.unreadable == {"app.py"}
    assert _paths(repo) == set()


def test_a_sibling_with_the_same_prefix_is_outside(repo: Path) -> None:
    sibling = repo.parent / "repo-private"
    sibling.mkdir()
    (sibling / "x.py").write_text(OUTSIDE, encoding="utf-8")
    _link(repo / "x.py", sibling / "x.py")
    assert links_outside(str(repo / "x.py"), str(repo))


def test_a_linked_folder_out_of_the_repository_is_not_entered(
    repo: Path, link_folder: Callable[[Path, Path], None]
) -> None:
    link_folder(repo / "folder", repo.parent / "outside")
    assert _paths(repo) == {"app.py"}


def test_a_linked_folder_inside_the_repository_is_not_entered(
    repo: Path, link_folder: Callable[[Path, Path], None]
) -> None:
    # A link back to the root would otherwise be walked round and round.
    (repo / "pkg").mkdir()
    (repo / "pkg" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    link_folder(repo / "loop", repo)
    assert _paths(repo) == {"app.py", "pkg/mod.py"}


def _swap_folder_for_a_link_out(
    repo: Path, link_folder: Callable[[Path, Path], None]
) -> None:
    """Index `pkg/secret.py`, then make `pkg` lead outside."""
    (repo / "pkg").mkdir()
    (repo / "pkg" / "secret.py").write_text("X = 1\n", encoding="utf-8")
    assert "pkg/secret.py" in _paths(repo)
    shutil.rmtree(repo / "pkg")
    link_folder(repo / "pkg", repo.parent / "outside")


def test_a_folder_replaced_by_a_link_out_is_not_read(
    repo: Path, link_folder: Callable[[Path, Path], None]
) -> None:
    _swap_folder_for_a_link_out(repo, link_folder)
    reader = SourceReader(repo)
    assert reader.lines("pkg/secret.py") == []
    assert reader.unreadable == {"pkg/secret.py"}


def test_a_search_never_shows_text_from_outside(
    repo: Path, link_folder: Callable[[Path, Path], None]
) -> None:
    workspace = Workspace(repo)
    assert "0 hits" in grep_text(workspace, "leaked")
    _swap_folder_for_a_link_out(repo, link_folder)
    assert "0 hits" in grep_text(workspace, "leaked")


def test_a_repository_opened_through_a_link_is_read_in_full(
    repo: Path, link_folder: Callable[[Path, Path], None]
) -> None:
    alias = repo.parent / "alias"
    link_folder(alias, repo)
    assert _paths(alias) == {"app.py"}
    assert SourceReader(alias).lines("app.py") == ["def run():", "    pass"]


def test_is_link_sees_both_kinds_of_folder_link(
    repo: Path, link_folder: Callable[[Path, Path], None]
) -> None:
    link_folder(repo / "folder", repo.parent / "outside")
    assert is_link(str(repo / "folder"))
    assert not is_link(str(repo))
    assert not is_link(str(repo / "app.py"))
    assert not is_link(str(repo / "missing"))


def test_resolves_outside_follows_links_anywhere_in_the_path(
    repo: Path, link_folder: Callable[[Path, Path], None]
) -> None:
    link_folder(repo / "folder", repo.parent / "outside")
    root = real_root(str(repo))
    assert resolves_outside(str(repo / "folder" / "secret.py"), root)
    assert not resolves_outside(str(repo / "app.py"), root)
    # A path that is not there yet is judged by where it would be.
    assert not resolves_outside(str(repo / "new" / "file.py"), root)


def test_the_reader_refuses_what_the_walker_never_indexes(
    repo: Path, link_folder: Callable[[Path, Path], None]
) -> None:
    (repo / "pkg").mkdir()
    (repo / "pkg" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    link_folder(repo / "loop", repo)
    reader = SourceReader(repo)
    assert reader.lines("loop/pkg/mod.py") == []
    assert reader.lines("../outside/secret.py") == []
    assert reader.lines(str(repo.parent / "outside" / "secret.py")) == []
    assert reader.lines("pkg/mod.py") == ["X = 1"]


def test_a_file_link_inside_the_repository_is_read(repo: Path) -> None:
    _link(repo / "alias.py", repo / "app.py")
    assert SourceReader(repo).lines("alias.py") == ["def run():", "    pass"]
