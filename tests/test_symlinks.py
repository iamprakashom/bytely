"""Symbolic links must not lead the graph or a query out of the repository."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from bytely.graph.refresh import refresh_graph
from bytely.query.common import SourceReader
from bytely.util.paths import links_outside

if TYPE_CHECKING:
    from pathlib import Path

OUTSIDE = "def leaked():\n    return 'outside'\n"


def _link(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError:  # Windows without developer mode
        pytest.skip("symbolic links are not permitted here")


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
