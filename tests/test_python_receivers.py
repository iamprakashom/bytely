"""Python calls whose receiver is a module, a typed attribute, or a copy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from bytely.graph.refresh import refresh_graph

if TYPE_CHECKING:
    from pathlib import Path

STORE = """
class Store:
    def save(self): ...

class Box:
    def save(self): ...
"""


def _callers(root: Path, files: dict[str, str], target: str) -> set[str]:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    graph = refresh_graph(str(root)).graph
    return {
        edge.source.split("#")[1]
        for edge in graph.edges
        if edge.relation == "calls" and edge.target == target
    }


@pytest.mark.parametrize(
    "statement",
    [
        "from app.net import http",
        "from . import http",
        "from .. import net\nfrom ..net import http",
        "from app.net import http as http",
    ],
)
@pytest.mark.parametrize("package", [True, False])
def test_calls_through_an_imported_submodule(
    tmp_path: Path, statement: str, package: bool
) -> None:
    files = {
        "app/net/http.py": "def parse(body): ...\n",
        "app/net/use.py": f"{statement}\n\ndef run():\n    http.parse(1)\n",
        "app/other.py": "class Uri:\n    def parse(self): ...\n",
    }
    if package:
        files |= {"app/__init__.py": "", "app/net/__init__.py": ""}
    assert _callers(tmp_path, files, "app/net/http.py#parse") == {"run"}


def test_a_name_the_package_defines_is_not_its_submodule(
    tmp_path: Path,
) -> None:
    files = {
        "app/__init__.py": "class http:\n    def parse(self): ...\n",
        "app/http.py": "def parse(body): ...\n",
        "use.py": "from app import http\n\ndef run():\n    http.parse(1)\n",
    }
    assert _callers(tmp_path, files, "app/http.py#parse") == set()


@pytest.mark.parametrize(
    "members",
    [
        # Declared in the class body
        "    store: Store\n",
        "    store: 'Store | None' = None\n",
        "    store: Store[int, list[str | None]]\n",
        "    store: Annotated[Store, 'x']\n",
        "    store: type[Store]\n",
        # Declared or assigned in a method
        "    def __init__(self, s):\n        self.store: Store = s\n",
        "    def __init__(self, s: Store):\n        self.store = s\n",
        "    def __init__(self, s: Store[int]):\n        self.store = s\n",
        "    def __init__(self):\n        self.store = Store()\n",
        (
            "    def __init__(self):\n        self.store = None\n"
            "    def open(self):\n        self.store = Store()\n"
        ),
    ],
)
def test_calls_on_a_typed_attribute(tmp_path: Path, members: str) -> None:
    use = (
        "from store import Store\n\n"
        f"class User:\n{members}"
        "    def direct(self):\n        self.store.save()\n"
        "    def copied(self):\n"
        "        store = self.store\n"
        "        store.save()\n"
        "    def nested(self):\n"
        "        def inner():\n            self.store.save()\n"
        "        inner()\n"
    )
    callers = _callers(
        tmp_path, {"store.py": STORE, "use.py": use}, "store.py#Store.save"
    )
    assert callers == {"User.direct", "User.copied", "User.nested.inner"}


@pytest.mark.parametrize(
    "body",
    [
        # Two types, or one that is not known
        (
            "    def a(self):\n        self.store = Store()\n"
            "    def b(self):\n        self.store = Box()\n"
        ),
        (
            "    def a(self):\n        self.store = Store()\n"
            "    def b(self, x):\n        self.store = x\n"
        ),
        (
            "    def a(self):\n        self.store = Store()\n"
            "    def b(self, x):\n        self.store, y = x\n"
        ),
        "    store: Store | Box\n",
        "    store: list[Store]\n",
        "    store: dict[str, Store]\n",
    ],
)
def test_an_attribute_of_unsure_type_is_not_guessed(
    tmp_path: Path, body: str
) -> None:
    use = (
        "from store import Box, Store\n\n"
        f"class User:\n{body}"
        "    def direct(self):\n        self.store.save()\n"
        "    def copied(self):\n        s = self.store\n        s.save()\n"
    )
    callers = _callers(
        tmp_path, {"store.py": STORE, "use.py": use}, "store.py#Store.save"
    )
    assert callers == set()


def test_attribute_types_stay_in_their_class(tmp_path: Path) -> None:
    use = (
        "from store import Store\n\n"
        "class Outer:\n"
        "    store: Store\n"
        "    class Inner:\n"
        "        def run(self):\n            self.store.save()\n"
        "    def make(self):\n"
        "        class Local:\n"
        "            def run(self):\n                self.store.save()\n"
        "        def free(self):\n            self.store.save()\n"
        "        return Local, free\n\n"
        "class Other:\n"
        "    def run(self):\n        self.store.save()\n"
        "    def copied(self):\n"
        "        store = self.store\n        store.save()\n"
    )
    callers = _callers(
        tmp_path, {"store.py": STORE, "use.py": use}, "store.py#Store.save"
    )
    assert callers == set()


def test_calls_on_a_class_by_name(tmp_path: Path) -> None:
    store = (
        "class Base:\n"
        "    @classmethod\n"
        "    def load(cls): ...\n\n"
        "class Store(Base):\n"
        "    @staticmethod\n"
        "    def check(): ...\n\n"
        "def same_file():\n    Store.load()\n"
    )
    use = (
        "from store import Store as Shop\n\n"
        "def imported():\n    Shop.load()\n    Shop.check()\n\n"
        "def shadowed(Shop):\n    Shop.load()\n"
    )
    # `Store` is not imported here, so nothing says which one it is.
    unknown = "def unknown():\n    Store.load()\n"
    files = {"store.py": store, "use.py": use, "other.py": unknown}
    assert _callers(tmp_path, files, "store.py#Base.load") == {
        "same_file",
        "imported",
    }
    assert _callers(tmp_path, files, "store.py#Store.check") == {"imported"}


@pytest.mark.parametrize("code", ["a: b | 'c'\n", "x" * 300])
def test_temporary_folder_names_work_on_windows(
    tmp_path: Path, code: str
) -> None:
    assert code
    assert set(":|<>\"?*/\\\n'").isdisjoint(tmp_path.name)
    assert len(tmp_path.name) <= 100
