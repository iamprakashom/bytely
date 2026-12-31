"""Python calls found by following types from file to file."""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING

import pytest

from bytely.graph.build import build_graph
from bytely.graph.refresh import refresh_graph
from bytely.graph.write import read_graph

if TYPE_CHECKING:
    from pathlib import Path

LIBRARY = {
    "lib/__init__.py": (
        "from lib.store import Store, open_store\n"
        "from .shapes import *\n"
        "from . import files\n"
        "default = Store()\n"
    ),
    "lib/files.py": "def read(): ...\n",
    "lib/shapes.py": "class Shape:\n    def draw(self): ...\n",
    "lib/item.py": "class Item:\n    def ship(self): ...\n",
    "lib/store.py": (
        "import contextlib\n"
        "from typing import Any, Iterator, Self\n"
        "from lib.item import Item\n\n"
        "class Base:\n"
        "    def __init__(self): ...\n"
        "    def close(self): ...\n"
        "    def __enter__(self) -> Self: ...\n"
        "    def reopen(self):\n"
        "        if self.closed:\n            return self\n"
        "        self.close()\n        return self\n\n"
        "class Store(Base):\n"
        "    items: dict[str, Item]\n"
        "    newest: 'Item | None' = None\n"
        "    def __init__(self):\n        super().__init__()\n"
        "    def save(self): ...\n"
        "    @property\n"
        "    def oldest(self) -> Item: ...\n"
        "    def first(self) -> Item: ...\n"
        "    def last(self):\n        return self.items['z']\n"
        "    async def fetch(self) -> list[Item]: ...\n"
        "    def pair(self) -> tuple[int, Item]: ...\n"
        "    def __iter__(self) -> Iterator[Item]: ...\n\n"
        "def open_store() -> Store: ...\n\n"
        "@contextlib.contextmanager\n"
        "def borrowed() -> Iterator[Store]: ...\n"
    ),
}


def _calls(root: Path, files: dict[str, str]) -> set[tuple[str, str]]:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    graph = refresh_graph(str(root)).graph
    return {
        (edge.source, edge.target)
        for edge in graph.edges
        if edge.relation == "calls"
    }


def _called_by_run(root: Path, body: str, parameters: str = "") -> set[str]:
    """What a function `run` with this body calls in the library."""
    lines = "".join(f"    {line}\n" for line in body.split("\n"))
    use = (
        "import lib\n"
        "import lib.store as st\n"
        "from typing import cast\n"
        "from lib import Shape, Store, default, open_store\n"
        "from lib.store import borrowed\n\n"
        f"async def run({parameters}):\n{lines}"
    )
    return {
        target.split("#")[1]
        for source, target in _calls(root, LIBRARY | {"use.py": use})
        if source == "use.py#run"
    }


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # What a call returns, by annotation or by its `return` statements
        ("s = open_store()\ns.save()", "Store.save"),
        ("open_store().save()", "Store.save"),
        ("open_store().first().ship()", "Item.ship"),
        ("open_store().reopen().save()", "Store.save"),
        ("open_store().last().ship()", "Item.ship"),
        ("(await Store().fetch())[0].ship()", "Item.ship"),
        # Attributes and properties of another class
        ("Store().newest.ship()", "Item.ship"),
        ("open_store().oldest.ship()", "Item.ship"),
        # A method from a base class in another file
        ("open_store().close()", "Base.close"),
        # Names a package passes on, and variables of another module
        ("Store()", "Store"),
        ("lib.Store()", "Store"),
        ("lib.open_store()", "open_store"),
        ("lib.files.read()", "read"),
        ("lib.default.save()", "Store.save"),
        ("default.save()", "Store.save"),
        ("Shape().draw()", "Shape.draw"),
        ("st.Store().save()", "Store.save"),
        # `with`, loops, and unpacking
        ("with Store() as s:\n    s.save()", "Store.save"),
        ("with borrowed() as s:\n    s.save()", "Store.save"),
        ("for i in Store():\n    i.ship()", "Item.ship"),
        ("for i in await Store().fetch():\n    i.ship()", "Item.ship"),
        ("[i.ship() for i in Store()]", "Item.ship"),
        ("for i in Store().items.values():\n    i.ship()", "Item.ship"),
        ("for k, i in Store().items.items():\n    i.ship()", "Item.ship"),
        ("Store().items.get('a').ship()", "Item.ship"),
        ("n, i = Store().pair()\ni.ship()", "Item.ship"),
        # Values that go through an expression first
        ("s = None\ns = Store()\ns.save()", "Store.save"),
        ("s = x or Store()\ns.save()", None),
        ("s = Store() if x else open_store()\ns.save()", "Store.save"),
        ("s = cast('Store', x)\ns.save()", "Store.save"),
        ("save = Store().save\nsave()", "Store.save"),
        ("if (s := open_store()):\n    s.save()", "Store.save"),
        ("s = Store()\ns = s.reopen()\ns.save()", "Store.save"),
        # Not the same thing every time, or not known
        ("s = Store()\ns = Shape()\ns.save()", None),
        ("s = Store()\ns = x\ns.save()", None),
        ("s = Store()\nf = lambda s: s.save()", None),
        ("s = Store()\ndel s\nfor s in x:\n    s.save()", None),
    ],
)
def test_a_receiver_is_followed_to_its_class(
    tmp_path: Path, body: str, expected: str | None
) -> None:
    called = _called_by_run(tmp_path, body)
    if expected is None:
        assert "Store.save" not in called
    else:
        assert expected in called


def test_a_parameter_is_not_a_function_of_the_same_name(
    tmp_path: Path,
) -> None:
    assert _called_by_run(tmp_path, "read()", "read") == set()
    # A default value is an expression, not a name being bound.
    assert _called_by_run(tmp_path, "Store()", "s=Store") == {"Store"}


def test_super_and_self_in_nested_functions(tmp_path: Path) -> None:
    use = (
        "from lib import Store\n\n"
        "class Mixin:\n"
        "    def close(self): ...\n\n"
        "class Mine(Mixin, Store):\n"
        "    def save(self):\n        super().save()\n"
        "    def close(self):\n"
        "        super().close()\n"
        "        def later():\n            self.save()\n"
        "        return later\n"
        "    def chain(self):\n        self.first().ship()\n"
    )
    calls = _calls(tmp_path, LIBRARY | {"use.py": use})
    assert {
        ("use.py#Mine.save", "lib/store.py#Store.save"),
        # The first base that has it, not every one.
        ("use.py#Mine.close", "use.py#Mixin.close"),
        ("use.py#Mine.close.later", "use.py#Mine.save"),
        ("use.py#Mine.chain", "lib/item.py#Item.ship"),
        ("lib/store.py#Store.__init__", "lib/store.py#Base.__init__"),
    } <= calls
    assert ("use.py#Mine.close", "lib/store.py#Base.close") not in calls


def test_chains_of_attributes(tmp_path: Path) -> None:
    use = (
        "from lib import Store\n\n"
        "class Context:\n"
        "    def __init__(self):\n"
        "        from lib.item import Item\n"
        "        self.store = Store()\n"
        "        self.item = Item()\n\n"
        "class View:\n"
        "    context: Context\n"
        "    def run(self):\n"
        "        self.context.store.save()\n"
        "        self.context.item.ship()\n\n"
        "class Page(View):\n"
        "    def show(self):\n        self.context.store.save()\n"
    )
    calls = _calls(tmp_path, LIBRARY | {"use.py": use})
    assert {
        ("use.py#View.run", "lib/store.py#Store.save"),
        ("use.py#View.run", "lib/item.py#Item.ship"),
        ("use.py#Page.show", "lib/store.py#Store.save"),
    } <= calls


def test_definitions_with_several_versions(tmp_path: Path) -> None:
    use = (
        "import sys\n"
        "from typing import overload\n"
        "try:\n    from lib import Store\n"
        "except ImportError:\n    Store = None\n\n"
        "if sys.platform == 'win32':\n    def pause(): ...\n"
        "else:\n    def pause(): ...\n\n"
        "def wrapped():\n"
        "    def step(): ...\n"
        "    step = trace(step)\n"
        "    step()\n"
        "    pause()\n"
        "    Store().save()\n"
    )
    calls = _calls(tmp_path, LIBRARY | {"use.py": use})
    assert {
        ("use.py#wrapped", "use.py#wrapped.step"),
        ("use.py#wrapped", "use.py#pause~2"),
        ("use.py#wrapped", "lib/store.py#Store.save"),
    } <= calls


def test_types_that_refer_to_each_other_do_not_loop(tmp_path: Path) -> None:
    use = (
        "from other import b\n"
        "class A(B): ...\n"
        "class B(A):\n"
        "    def run(self):\n        self.missing()\n"
        "        super().missing()\n"
        "def f(node):\n    return g(node)\n"
        "def g(node):\n    return f(node)\n"
        "def run(node):\n"
        "    while node:\n        node = node.parent\n"
        "    f(1).go()\n    a.go()\n    b.go()\n"
        "    x = y\n    y = x\n    x.go()\n"
        "a = b\n"
    )
    calls = _calls(
        tmp_path, {"use.py": use, "other.py": "from use import a\nb = a\n"}
    )
    assert ("use.py#run", "use.py#f") in calls


def test_the_standard_library_is_not_a_module_of_the_project(
    tmp_path: Path,
) -> None:
    files = {
        "app/json/__init__.py": "def dumps(x): ...\n",
        "app/use.py": "import json\n\ndef run():\n    json.dumps(1)\n",
    }
    assert _calls(tmp_path, files) == set()
    # At the root it does take the standard one's place.
    calls = _calls(tmp_path, files | {"json.py": "def dumps(x): ...\n"})
    assert calls == {("app/use.py#run", "json.py#dumps")}


def test_types_come_from_the_cache_too(tmp_path: Path) -> None:
    use = "from lib import open_store\n\ndef run():\n    open_store().save()\n"
    expected = ("use.py#run", "lib/store.py#Store.save")
    assert expected in _calls(tmp_path, LIBRARY | {"use.py": use})
    # Only this file is read again; what the others say is cached.
    calls = _calls(tmp_path, {"use.py": use + "\n\ndef again(): ...\n"})
    assert expected in calls


def test_a_build_leaves_garbage_collection_as_it_was(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("def f(): ...\n", encoding="utf-8")
    assert gc.isenabled()
    result = build_graph(str(tmp_path))
    assert gc.isenabled()
    assert read_graph(result.context_dir) is not None
