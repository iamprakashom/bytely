"""What Python code says about the type of an expression, one file at a time.

Extraction sees one file, so it cannot say which class `self.store.load()`
returns. It writes the question down instead, as a short expression that
`bytely.graph.python_types` answers once every file is read. An expression is
a root and the steps from it, separated by spaces:

- root: `self`, `super`, a name visible in the file, or `@` and an annotation;
- step: `.name`, `()`, `[]`, `%enter` (what `with` binds), `%iter` (what a
  loop binds), or `%0`, `%1`, … (one part of an unpacked value).

`x = Store(path).open()` makes `x` the expression `Store () .open ()`, and
`store: Store | None` makes it `@Store|None`. A name with several bindings has
several expressions, which all have to agree in the end. A binding that cannot
be written down makes the name unknown: a missing edge is better than a wrong
one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import tree_sitter

    # The possible values of an expression; empty when it is not known.
    Expressions = tuple[str, ...]

UNKNOWN: Expressions = ()
_NONE = "None"
_MAX_ALTERNATIVES = 4
_MAX_LENGTH = 300
# Opens a reference to a name whose own bindings are being worked out:
# `node = node.parent`.
_CYCLE = "\0"

_FUNCTION = "function_definition"
_SCOPES = frozenset({_FUNCTION, "class_definition", "lambda"})
_BINDING_NODES = frozenset(
    {
        *("as_pattern", "assignment", "augmented_assignment", "case_pattern"),
        *("for_in_clause", "for_statement", "global_statement"),
        *("named_expression", "nonlocal_statement"),
    }
)
_PROPERTIES = frozenset({"property", "cached_property"})
_PATTERNS = frozenset(
    {"pattern_list", "tuple_pattern", "list_pattern", "tuple"}
)


def _text(node: tree_sitter.Node) -> str:
    return (node.text or b"").decode("utf-8")


def _annotation(node: tree_sitter.Node) -> str:
    return "@" + re.sub(r"\s+", "", _text(node))


def _names_in(node: tree_sitter.Node) -> Iterator[str]:
    """Every name a binding pattern could bind."""
    if node.type == "identifier":
        yield _text(node)
    elif node.type not in ("attribute", "subscript", "type"):
        for child in node.named_children:
            yield from _names_in(child)


def _decorators(function: tree_sitter.Node) -> set[str]:
    """The last name of each decorator: `functools.wraps(f)` is `wraps`."""
    parent = function.parent
    if parent is None or parent.type != "decorated_definition":
        return set()
    return {
        re.split(r"[(\s]", _text(child).lstrip("@ "), maxsplit=1)[0].rsplit(
            ".", 1
        )[-1]
        for child in parent.named_children
        if child.type == "decorator"
    }


@dataclass(frozen=True, slots=True)
class _Binding:
    """What a name is bound to: an expression, or nothing that is known."""

    node: tree_sitter.Node | None = None
    text: str | None = None
    # What is done to it first, such as `%iter` for a loop's variable.
    steps: tuple[str, ...] = ()

    def then(self, step: str) -> _Binding:
        return _Binding(self.node, self.text, (*self.steps, step))


class Scope:
    """The names one function, class, or module binds.

    A name's bindings are collected at once, but only worked out when a call
    needs them.
    """

    def __init__(
        self, node: tree_sitter.Node, parent: Scope | None = None
    ) -> None:
        """Collect the bindings of a function, class, or module node."""
        self.node = node
        self.parent = parent
        self._bindings: dict[str, list[_Binding]] = {}
        self._known: dict[str, Expressions] = {}
        self._active: set[str] = set()
        # The values a function returns, for one without an annotation.
        self.returns: list[tree_sitter.Node] = []
        self.is_generator = False
        # Bindings of something other than a name (`self.x = …`), and the
        # functions defined inside this one.
        self.member_bindings: list[tree_sitter.Node] = []
        self.inner: list[tree_sitter.Node] = []
        # What is defined here with `def` or `class`.
        self._defined: set[str] = set()
        if node.type == _FUNCTION:
            self._bind_parameters()
        body = node.child_by_field_name("body") or node
        for child in body.named_children:
            self._scan(child)

    @property
    def names(self) -> list[str]:
        """The names bound here."""
        return list(self._bindings)

    # -- collecting ---------------------------------------------------------

    def _bind(self, name: str, *binding: _Binding) -> None:
        self._bindings.setdefault(name, []).extend(binding)

    def _bind_unknown(self, node: tree_sitter.Node) -> None:
        for name in _names_in(node):
            self._bind(name, _Binding())

    def _bind_target(self, target: tree_sitter.Node, binding: _Binding) -> None:
        """Bind a name, or each name of a flat `a, b` pattern."""
        if target.type == "as_pattern_target" and target.named_children:
            target = target.named_children[0]
        if target.type == "identifier":
            self._bind(_text(target), binding)
        elif target.type in _PATTERNS and not any(
            part.type == "list_splat_pattern" for part in target.named_children
        ):
            for index, part in enumerate(target.named_children):
                self._bind_target(part, binding.then(f"%{index}"))
        else:
            self._bind_unknown(target)

    def _bind_parameters(self) -> None:
        parameters = self.node.child_by_field_name("parameters")
        in_class = (
            self.parent is not None
            and self.parent.node.type == "class_definition"
            and "staticmethod" not in _decorators(self.node)
        )
        for index, parameter in enumerate(
            parameters.named_children if parameters is not None else ()
        ):
            annotation = parameter.child_by_field_name("type")
            name = parameter.child_by_field_name("name") or next(
                iter(parameter.named_children), parameter
            )
            if parameter.type == "identifier" and index == 0 and in_class:
                self._bind(_text(parameter), _Binding(text="self"))
            elif annotation is not None and name.type == "identifier":
                self._bind(_text(name), _Binding(text=_annotation(annotation)))
            else:
                self._bind_parameter_names(parameter)

    def _bind_parameter_names(self, node: tree_sitter.Node) -> None:
        """Bind parameters without a type, but not names in their defaults."""
        if node.type in ("default_parameter", "typed_default_parameter"):
            name = node.child_by_field_name("name")
            if name is not None:
                self._bind_unknown(name)
        elif node.type == "typed_parameter":
            self._bind_unknown(node.named_children[0])
        elif node.type in ("lambda_parameters", "parameters"):
            for child in node.named_children:
                self._bind_parameter_names(child)
        else:
            self._bind_unknown(node)

    def _scan(self, node: tree_sitter.Node) -> None:
        pending = [node]
        while pending:
            node = pending.pop()
            kind = node.type
            if kind in _SCOPES:
                if kind == "lambda":
                    parameters = node.child_by_field_name("parameters")
                    if parameters is not None:
                        self._bind_parameter_names(parameters)
                    continue
                name = node.child_by_field_name("name")
                if name is not None:
                    self._defined.add(_text(name))
                if kind == _FUNCTION:
                    self.inner.append(node)
                continue
            if kind in _BINDING_NODES:
                self._scan_binding(node, kind)
            elif kind == "return_statement":
                self.returns.extend(node.named_children[:1])
            elif kind == "yield":
                self.is_generator = True
            pending.extend(reversed(node.named_children))

    def _scan_binding(self, node: tree_sitter.Node, kind: str) -> None:
        if kind == "as_pattern":
            self._scan_as_pattern(node)
            return
        if kind == "named_expression":
            name = node.child_by_field_name("name")
            value = node.child_by_field_name("value")
            if name is not None and value is not None:
                self._bind_target(name, _Binding(value))
            return
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        if left is not None and left.type != "identifier":
            self.member_bindings.append(node)
        if kind == "assignment" and left is not None:
            annotation = node.child_by_field_name("type")
            if annotation is not None and left.type == "identifier":
                self._bind(_text(left), _Binding(text=_annotation(annotation)))
            elif right is not None:
                self._bind_target(left, _Binding(right))
        elif kind in ("for_statement", "for_in_clause"):
            if left is not None and right is not None:
                self._bind_target(left, _Binding(right, steps=("%iter",)))
        else:
            self._bind_unknown(left if left is not None else node)

    def _scan_as_pattern(self, node: tree_sitter.Node) -> None:
        target = node.child_by_field_name("alias")
        if target is None or not node.named_children:
            return
        value = node.named_children[0]
        self.member_bindings.append(target)
        parent = node.parent
        if parent is not None and parent.type == "with_item":
            step = "%enter"
        elif parent is not None and parent.type == "except_clause":
            step = "()"  # `except Failure as error`: an instance of the class
        else:
            self._bind_unknown(target)
            return
        self._bind_target(target, _Binding(value, steps=(step,)))

    # -- working out --------------------------------------------------------

    def lookup(self, name: str) -> Expressions | None:
        """What a name bound here is, or None if it is not bound here."""
        if name in self._defined:
            # Found by its definition, even if it is wrapped afterwards:
            # `save = in_transaction(save)`.
            return (name,)
        if name in self._known:
            return self._known[name]
        if name not in self._bindings:
            return None
        if name in self._active:
            return (_CYCLE + name,)
        self._active.add(name)
        try:
            found = _merge(
                [self._value(binding) for binding in self._bindings[name]]
            )
        finally:
            self._active.discard(name)
        # `node = node.parent` holds for whatever else `node` is.
        own = _CYCLE + name
        base = [text for text in found if text.split(" ", 1)[0] != own]
        found = _merge(
            [
                tuple(start + text[len(own) :] for start in base)
                if text.split(" ", 1)[0] == own
                else (text,)
                for text in found
            ]
        )
        if not any(text.startswith(_CYCLE) for text in found):
            self._known[name] = found
        return found

    def _value(self, binding: _Binding) -> Expressions:
        if binding.text is not None:
            found: Expressions = (binding.text,)
        elif binding.node is not None:
            found = self.expression(binding.node)
        else:
            return UNKNOWN
        for step in binding.steps:
            found = _step(found, step)
        return found

    def name(self, name: str) -> Expressions:
        """What a name used here is, looking outward as Python does."""
        scope: Scope | None = self
        in_class = False
        while scope is not None:
            # A class's own names are not visible in its methods, and a
            # module's are looked up later, with those of other modules.
            if scope.node.type == _FUNCTION:
                found = scope.lookup(name)
                if found is not None:
                    # `self` of a method around a class is another object.
                    if in_class and any(
                        text.split(" ", 1)[0] in ("self", "super")
                        for text in found
                    ):
                        return UNKNOWN
                    return found
            elif scope.node.type == "class_definition":
                in_class = True
            elif scope is self:
                found = scope.lookup(name)
                if found is not None:
                    return found
            scope = scope.parent
        return (name,)

    def expression(self, node: tree_sitter.Node) -> Expressions:
        """Write an expression down, or `UNKNOWN`."""
        kind = node.type
        if kind == "identifier":
            return self.name(_text(node))
        if kind == "none" or (
            kind in ("tuple", "list", "dictionary") and not node.named_children
        ):
            return (_NONE,)  # `items or ()`: nothing comes out of it either
        if kind == "attribute":
            value = node.child_by_field_name("object")
            name = node.child_by_field_name("attribute")
            if value is None or name is None:
                return UNKNOWN
            return _step(self.expression(value), f".{_text(name)}")
        if kind == "call":
            return self._call(node)
        if kind == "subscript":
            value = node.child_by_field_name("value")
            index = node.child_by_field_name("subscript")
            if value is None or index is None or index.type == "slice":
                return UNKNOWN
            return _step(self.expression(value), "[]")
        if kind in ("await", "parenthesized_expression"):
            inner = node.named_children
            return self.expression(inner[0]) if len(inner) == 1 else UNKNOWN
        if kind == "assignment":
            value = node.child_by_field_name("right")
            return self.expression(value) if value is not None else UNKNOWN
        if kind == "named_expression":
            value = node.child_by_field_name("value")
            return self.expression(value) if value is not None else UNKNOWN
        if kind == "conditional_expression" and len(node.named_children) == 3:
            first, _, last = node.named_children
            return _merge([self.expression(first), self.expression(last)])
        if kind == "boolean_operator":
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            operator = node.child_by_field_name("operator")
            if left is None or right is None or operator is None:
                return UNKNOWN
            if operator.type == "and":
                return self.expression(right)
            return _merge([self.expression(left), self.expression(right)])
        return UNKNOWN

    def _call(self, node: tree_sitter.Node) -> Expressions:
        function = node.child_by_field_name("function")
        arguments = node.child_by_field_name("arguments")
        if function is None or arguments is None:
            return UNKNOWN
        called = _text(function)
        if called == "super" and not arguments.named_children:
            return ("super",)
        if called in ("cast", "typing.cast", "t.cast"):
            named = arguments.named_children
            return (_annotation(named[0]),) if named else UNKNOWN
        return _step(self.expression(function), "()")


def _step(values: Expressions, step: str) -> Expressions:
    found = tuple(f"{text} {step}" for text in values if text != _NONE)
    return UNKNOWN if any(len(text) > _MAX_LENGTH for text in found) else found


def _merge(options: list[Expressions]) -> Expressions:
    """All the values a name can have; unknown if any of them is.

    `None` does not count: nothing is called on it.
    """
    if any(not option for option in options):
        return UNKNOWN
    found = dict.fromkeys(
        text for option in options for text in option if text != _NONE
    )
    if not found:
        return (_NONE,) if options else UNKNOWN
    return tuple(found) if len(found) <= _MAX_ALTERNATIVES else UNKNOWN


def written(values: Expressions) -> str:
    """Expressions as stored in the graph cache: one per line."""
    return "" if values == (_NONE,) else "\n".join(values)


def returned(function: tree_sitter.Node, scope: Scope) -> str:
    """What calling a function gives: its annotation, or what it returns."""
    annotation = function.child_by_field_name("return_type")
    if annotation is not None:
        return _annotation(annotation)
    if scope.is_generator or not scope.returns:
        return ""
    return written(_merge([scope.expression(node) for node in scope.returns]))


def attributes(
    class_node: tree_sitter.Node,
    method_scope: Callable[[tree_sitter.Node], Scope],
) -> dict[str, str]:
    """What each attribute of a class is, as far as the class says.

    An annotation decides (in the class body, or on an assignment to
    `self.x`), and a property is what it returns. Otherwise every assignment
    counts. An attribute that is assigned but not known is listed as "", so
    that a base class does not answer for it.
    """
    declared: dict[str, list[Expressions]] = {}
    assigned: dict[str, list[Expressions]] = {}
    found: dict[str, str] = {}
    body = class_node.child_by_field_name("body")
    for statement in body.named_children if body is not None else ():
        member = statement
        if (
            statement.type == "expression_statement"
            and statement.named_children
        ):
            member = statement.named_children[0]
        elif statement.type == "decorated_definition":
            member = statement.child_by_field_name("definition") or statement
        if member.type == "assignment":
            left = member.child_by_field_name("left")
            right = member.child_by_field_name("right")
            annotation = member.child_by_field_name("type")
            if left is None or left.type != "identifier":
                continue
            if annotation is not None:
                declared.setdefault(_text(left), []).append(
                    (_annotation(annotation),)
                )
            elif right is not None:
                scope = method_scope(class_node)
                assigned.setdefault(_text(left), []).append(
                    scope.expression(right)
                )
        elif member.type == _FUNCTION:
            if _decorators(member) & _PROPERTIES:
                name_node = member.child_by_field_name("name")
                if name_node is not None:
                    found[_text(name_node)] = returned(
                        member, method_scope(member)
                    )
            _assigned_attributes(method_scope(member), declared, assigned)
    for name in declared.keys() | assigned.keys():
        if name not in found:
            found[name] = written(_merge(declared.get(name) or assigned[name]))
    return found


def _self_attributes(target: tree_sitter.Node) -> Iterator[str]:
    """The `self.x` in a binding pattern."""
    if target.type == "attribute":
        value = target.child_by_field_name("object")
        name = target.child_by_field_name("attribute")
        if value is not None and name is not None and _text(value) == "self":
            yield _text(name)
    elif target.type != "subscript":
        for child in target.named_children:
            yield from _self_attributes(child)


def _assigned_attributes(
    scope: Scope,
    declared: dict[str, list[Expressions]],
    assigned: dict[str, list[Expressions]],
    *,
    known: bool = True,
) -> None:
    """Add what a method, and the functions in it, assign to `self`."""
    for node in scope.member_bindings:
        target = node.child_by_field_name("left") or node
        annotation = node.child_by_field_name("type")
        right = node.child_by_field_name("right")
        for name in _self_attributes(target):
            if annotation is not None:
                declared.setdefault(name, []).append((_annotation(annotation),))
            elif (
                known
                and right is not None
                and node.type == "assignment"
                and target.type == "attribute"
            ):
                assigned.setdefault(name, []).append(scope.expression(right))
            else:
                assigned.setdefault(name, []).append(UNKNOWN)
    for function in scope.inner:
        # What it assigns depends on when it is called; only note that it does.
        if b"self." in (function.text or b""):
            _assigned_attributes(
                Scope(function, scope), declared, assigned, known=False
            )


def module_variables(scope: Scope) -> dict[str, str]:
    """What each top-level name of a module is, where it is known."""
    reassigned = {
        name
        for names in re.findall(
            r"^[ \t]+global[ \t]+([\w, \t]+)", _text(scope.node), re.MULTILINE
        )
        for name in re.split(r"[,\s]+", names)
    }
    found = {}
    for name in scope.names:
        value = scope.lookup(name) or UNKNOWN
        if name in reassigned and not all(
            text.startswith("@") for text in value
        ):
            continue
        if value and value != (_NONE,):
            found[name] = written(value)
    return found
