"""Find what a Python call calls, by following types across files.

`bytely.graph.python_scope` writes down what each file says: which expression
a call's target, a variable, an attribute, or a return value is. This module
works those expressions out against the whole repository. Each step has to be
said by the code (an import, a definition, an annotation, a constructor), so
an answer is not a guess. Where the code does not say, there is no answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from bytely.graph.types import NodeV1

# A module's name for what `from x import *` binds.
STAR = "*"
_MAX_DEPTH = 24
_NAME = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
_SUBSCRIPTED = re.compile(r"([\w.]+)\[(.*)\]", re.DOTALL)

# Annotations that stand for (one of) their arguments.
_TRANSPARENT = {
    **dict.fromkeys(
        (
            *("Annotated", "Awaitable", "ClassVar", "Final", "Future"),
            *("NotRequired", "Optional", "ReadOnly", "Required", "Task"),
        ),
        0,
    ),
    "Coroutine": 2,
}
# What iterating gives, by argument; `[]` gives the same except for mappings.
_ITERABLES = frozenset(
    {
        *("AsyncGenerator", "AsyncIterable", "AsyncIterator", "Collection"),
        *("Generator", "Iterable", "Iterator", "KeysView", "Reversible"),
        *("ValuesView",),
    }
)
_SEQUENCES = frozenset(
    {
        *("AbstractSet", "Deque", "FrozenSet", "List", "MutableSequence"),
        *("MutableSet", "Sequence", "Set", "deque", "frozenset", "list", "set"),
    }
)
_MAPPINGS = frozenset(
    {
        *("DefaultDict", "Dict", "Mapping", "MutableMapping", "OrderedDict"),
        *("WeakKeyDictionary", "WeakValueDictionary", "defaultdict", "dict"),
    }
)
_TUPLES = frozenset({"Tuple", "tuple"})
_CONTEXTS = frozenset(
    {
        *("AbstractAsyncContextManager", "AbstractContextManager"),
        *("AsyncContextManager", "ContextManager"),
        *("AsyncGenerator", "AsyncIterator", "Generator", "Iterator"),
    }
)
_CONTAINERS = _ITERABLES | _SEQUENCES | _MAPPINGS | _TUPLES | _CONTEXTS


class _Place(NamedTuple):
    """Where an expression is written: it decides what its names mean."""

    file: str
    # The definition the expression is in; imports and nested definitions
    # are visible from there.
    scope: str
    # The class `self` is an instance of, when known.
    instance_of: str | None = None


class _Value(NamedTuple):
    """What an expression turned out to be."""

    kind: Literal["instance", "class", "super", "function", "module", "generic"]
    # A definition's ID, a module's path, or the name of a generic container.
    name: str
    # For a method: the class it was reached through.
    owner: str | None = None
    # For a container: its type arguments, and where they are written.
    arguments: tuple[str, ...] = ()
    place: _Place | None = None
    # For a method of a container, such as `.values`.
    method: str | None = None


def _split(text: str, separator: str) -> list[str]:
    """`text` split at a separator, except inside square brackets."""
    parts = [""]
    depth = 0
    for character in text:
        depth += (character == "[") - (character == "]")
        if character == separator and depth == 0:
            parts.append("")
        else:
            parts[-1] += character
    return [part for part in parts if part]


@dataclass
class PythonTypes:
    """Works out expressions over the definitions and imports of a graph."""

    nodes: dict[str, NodeV1]
    by_path_name: dict[tuple[str, str], list[NodeV1]]
    methods_of: dict[tuple[str, str], list[NodeV1]]
    parent_of: dict[str, str]
    # Definitions inside a function: visible only from there.
    function_scoped: set[str]
    class_parents: dict[str, list[str]]
    # What the files say, by `<id>()`, `<class id>:<attribute>`, and
    # `<path>:<variable>`.
    facts: dict[str, str]
    # By file and local name: the scope of the import, the module it is from,
    # and the name imported from it (`STAR` for the module itself).
    imports: dict[tuple[str, str], list[tuple[str | None, str, str]]]
    submodule: Callable[[str, str], str | None]
    _memo: dict[tuple[str, _Place], _Value | None] = field(default_factory=dict)
    _active: set[tuple[str, _Place]] = field(default_factory=set)
    _bases: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def callee(self, expressions: str, source_id: str) -> NodeV1 | None:
        """The definition that a call inside `source_id` calls."""
        source = self.nodes.get(source_id)
        if source is None:
            return None
        value = self._agreed(
            expressions,
            _Place(source.path, source_id, self._class_around(source_id)),
        )
        if value is None or value.kind not in ("class", "function"):
            return None
        return self.nodes.get(value.name)

    # -- expressions --------------------------------------------------------

    def _agreed(self, expressions: str | None, place: _Place) -> _Value | None:
        """What all the alternatives are, if they are one thing."""
        if not expressions:
            return None
        found: _Value | None = None
        for expression in expressions.split("\n"):
            value = self._evaluate(expression, place)
            if value is None:
                return None
            if found is not None and (value.kind, value.name) != (
                found.kind,
                found.name,
            ):
                return None
            found = found or value
        return found

    def _evaluate(self, expression: str, place: _Place) -> _Value | None:
        key = (expression, place)
        if key in self._memo:
            return self._memo[key]
        if key in self._active or len(self._active) > _MAX_DEPTH:
            return None
        self._active.add(key)
        try:
            value = self._steps(expression.split(" "), place)
        finally:
            self._active.discard(key)
        # An answer cut short by a cycle further out may differ later.
        if value is not None or not self._active:
            self._memo[key] = value
        return value

    def _steps(self, parts: list[str], place: _Place) -> _Value | None:
        root, *steps = parts
        value: _Value | None
        if root.startswith("@"):
            value = self._annotated(root[1:], place)
        elif root in ("self", "super"):
            around = (
                place.instance_of
                if root == "self"
                else self._class_around(place.scope)
            )
            kind: Literal["instance", "super"] = (
                "instance" if root == "self" else "super"
            )
            value = _Value(kind, around) if around else None
        else:
            value = self._named(root, place)
            # `import a.b` binds `a`, but is recorded as `a.b`.
            dotted = root
            while value is None and steps and steps[0].startswith("."):
                dotted += steps.pop(0)
                value = self._named(dotted, place)
        for step in steps:
            if value is None:
                return None
            value = self._step(value, step)
        return value

    def _step(self, value: _Value, step: str) -> _Value | None:
        if step.startswith("."):
            return self._attribute(value, step[1:])
        if step == "()":
            return self._called(value)
        if step == "%enter":
            if value.kind == "generic":
                return (
                    self._argument(value, 0)
                    if value.name in _CONTEXTS
                    else None
                )
            return self._special(value, "__enter__") or self._special(
                value, "__aenter__"
            )
        if step == "%iter":
            return self._iterated(value)
        if step == "[]":
            if value.kind != "generic":
                return self._special(value, "__getitem__")
            if value.name in _MAPPINGS:
                return self._argument(value, 1)
            return self._iterated(value) if value.name in _SEQUENCES else None
        if value.kind != "generic":
            return None
        if value.name in _TUPLES and value.arguments[-1:] != ("...",):
            return self._argument(value, int(step[1:]))
        return self._iterated(value)

    def _iterated(self, value: _Value) -> _Value | None:
        if value.kind != "generic":
            iterator = self._special(value, "__iter__") or self._special(
                value, "__aiter__"
            )
            if iterator is None or iterator.kind != "generic":
                return None
            value = iterator
        if value.name in _TUPLES and (
            len(value.arguments) != 2 or value.arguments[1] != "..."
        ):
            return None
        return self._argument(value, 0)

    def _argument(self, value: _Value, index: int) -> _Value | None:
        if value.place is None or index >= len(value.arguments):
            return None
        return self._evaluate("@" + value.arguments[index], value.place)

    def _special(self, value: _Value, method: str) -> _Value | None:
        """What an instance's `__enter__` or similar gives."""
        if value.kind != "instance":
            return None
        found = self._attribute(value, method)
        return self._called(found) if found is not None else None

    # -- attributes and calls -----------------------------------------------

    def _attribute(self, value: _Value, name: str) -> _Value | None:
        if value.kind == "module":
            return self._member(value.name, name)
        if value.kind == "generic":
            return _Value(
                "generic",
                value.name,
                arguments=value.arguments,
                place=value.place,
                method=name,
            )
        if value.kind == "function":
            return None
        bases = self._lineage(value.name)
        for class_id in bases[1:] if value.kind == "super" else bases:
            fact = self.facts.get(f"{class_id}:{name}")
            methods = self.methods_of.get((class_id, name))
            if fact is not None:
                known = self._agreed(
                    fact,
                    _Place(self.nodes[class_id].path, class_id, value.name),
                )
                if known is not None or not methods:
                    return known
            if methods:
                # The last one wins, as when `@overload` stubs come first.
                last = max(methods, key=_start_line)
                return _Value("function", last.id, owner=value.name)
            nested = self.nodes.get(f"{class_id}.{name}")
            if nested is not None and nested.kind == "class":
                return _Value("class", nested.id)
        return None

    def _called(self, value: _Value) -> _Value | None:
        if value.kind == "class":
            return _Value("instance", value.name)
        if value.kind == "instance":
            return self._special(value, "__call__")
        if value.kind == "generic" and value.method is not None:
            return self._container_method(value)
        if value.kind != "function":
            return None
        function = self.nodes[value.name]
        return self._agreed(
            self.facts.get(f"{function.id}()"),
            _Place(
                function.path,
                function.id,
                value.owner or self._class_around(function.id),
            ),
        )

    def _container_method(self, value: _Value) -> _Value | None:
        mapping = value.name in _MAPPINGS
        if value.method == "copy":
            return _Value(
                "generic",
                value.name,
                arguments=value.arguments,
                place=value.place,
            )
        if mapping and value.method in ("get", "pop", "setdefault"):
            return self._argument(value, 1)
        if mapping and value.method == "values":
            return _Value(
                "generic",
                "ValuesView",
                arguments=value.arguments[1:],
                place=value.place,
            )
        if mapping and value.method == "items" and len(value.arguments) == 2:
            pair = f"tuple[{','.join(value.arguments)}]"
            return _Value(
                "generic", "Iterable", arguments=(pair,), place=value.place
            )
        if not mapping and value.method in ("pop", "popleft"):
            return self._argument(value, 0)
        return None

    def _lineage(self, class_id: str) -> tuple[str, ...]:
        """A class and its bases, in the order Python searches them."""
        if class_id not in self._bases:
            self._bases[class_id] = (class_id,)  # ends a cycle of bases
            found = [
                base
                for parent in self.class_parents.get(class_id, [])
                for base in self._lineage(parent)
            ]
            # A shared base comes after every class derived from it.
            last = dict.fromkeys(reversed(found))
            self._bases[class_id] = (class_id, *reversed(last))
        return self._bases[class_id]

    def _class_around(self, node_id: str) -> str | None:
        current: str | None = node_id
        while current is not None:
            node = self.nodes.get(current)
            if node is not None and node.kind == "class":
                return current
            current = self.parent_of.get(current)
        return None

    # -- names --------------------------------------------------------------

    def _named(self, name: str, place: _Place) -> _Value | None:
        imported = self.imports.get((place.file, name), [])
        found = {
            value
            for scope, path, member in imported
            if scope is not None
            and self._encloses(scope, place.scope)
            and (value := self._imported(path, member)) is not None
        }
        if found:
            return found.pop() if len(found) == 1 else None
        nested = [
            node
            for node in self.by_path_name.get((place.file, name), [])
            if node.id in self.function_scoped
            and self._encloses(self.parent_of[node.id], place.scope)
        ]
        if nested:
            return _definition(nested)
        value = self._member(place.file, name)
        if value is None and place.scope in self.nodes:
            # An attribute set in a method can name what the method imports.
            found = {
                inner
                for scope, path, member in imported
                if scope is not None
                and self._encloses(place.scope, scope)
                and (inner := self._imported(path, member)) is not None
            }
            value = found.pop() if len(found) == 1 else None
        return value

    def _imported(self, path: str, member: str) -> _Value | None:
        if member == STAR:
            return _Value("module", path)
        return self._member(path, member)

    def _member(
        self, path: str, name: str, seen: frozenset[str] = frozenset()
    ) -> _Value | None:
        """A top-level name of a module, followed through re-exports."""
        if path in seen:
            return None
        defined = [
            node
            for node in self.by_path_name.get((path, name), [])
            if node.id not in self.function_scoped
            and node.kind in ("class", "function")
            and self.parent_of.get(node.id) == path
        ]
        if defined:
            return _definition(defined)
        seen = seen | {path}
        found = {
            value
            for scope, target, member in self.imports.get((path, name), [])
            if scope is None
            and (
                value := _Value("module", target)
                if member == STAR
                else self._member(target, member, seen)
            )
            is not None
        }
        if found:
            return found.pop() if len(found) == 1 else None
        # After the imports: `except ImportError: Store = None` is a fallback.
        fact = self.facts.get(f"{path}:{name}")
        if fact is not None:
            return self._agreed(fact, _Place(path, path))
        submodule = self.submodule(path, name)
        if submodule is not None:
            return _Value("module", submodule)
        for _, target, _ in self.imports.get((path, STAR), []):
            value = self._member(target, name, seen)
            if value is not None:
                return value
        return None

    def _encloses(self, scope_id: str, node_id: str) -> bool:
        current: str | None = node_id
        while current is not None:
            if current == scope_id:
                return True
            current = self.parent_of.get(current)
        return False

    # -- annotations --------------------------------------------------------

    def _annotated(self, text: str, place: _Place) -> _Value | None:
        """What a value with this annotation is."""
        text = text.strip("\"'")
        parts = [part for part in _split(text, "|") if part != "None"]
        subscripted = _SUBSCRIPTED.fullmatch(text)
        if subscripted and subscripted.group(1).endswith("Union"):
            parts = [
                part
                for part in _split(subscripted.group(2), ",")
                if part != "None"
            ]
        if len(parts) != 1:
            return self._agreed("\n".join(f"@{part}" for part in parts), place)
        text = parts[0].strip("\"'")
        subscripted = _SUBSCRIPTED.fullmatch(text)
        arguments: tuple[str, ...] = ()
        if subscripted:
            text = subscripted.group(1)
            arguments = tuple(_split(subscripted.group(2), ","))
        form = text.rsplit(".", 1)[-1]
        if arguments and form in _TRANSPARENT:
            index = _TRANSPARENT[form]
            if index >= len(arguments):
                return None
            return self._evaluate("@" + arguments[index], place)
        if arguments and form in ("Type", "type"):
            value = self._evaluate("@" + arguments[0], place)
            if value is None or value.kind != "instance":
                return None
            return _Value("class", value.name)
        if form == "Self":
            return (
                _Value("instance", place.instance_of)
                if place.instance_of
                else None
            )
        if arguments and form in _CONTAINERS:
            return _Value("generic", form, arguments=arguments, place=place)
        if not _NAME.fullmatch(text):
            return None
        value = self._evaluate(text.replace(".", " ."), place)
        if value is None or value.kind != "class":
            return None
        return _Value("instance", value.name)


def _start_line(node: NodeV1) -> int:
    return int(node.span.split("-", 1)[0].lstrip("L"))


def _definition(nodes: Iterable[NodeV1]) -> _Value | None:
    """The last definition of a name, which is the one Python keeps."""
    last = max(nodes, key=_start_line)
    if last.kind == "class":
        return _Value("class", last.id)
    return _Value("function", last.id) if last.kind == "function" else None
