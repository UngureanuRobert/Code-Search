"""Python symbol and import extraction."""

from __future__ import annotations

import ast
import inspect
import warnings
from dataclasses import dataclass

from tree_sitter import Node

from codesearch.domain import Import, Reference, ReferenceKind, Symbol, SymbolKind
from codesearch.text import LineIndex

_DEFINITIONS = ("function_definition", "class_definition")
_MAX_VARIABLE_SIGNATURE = 120


@dataclass(frozen=True, slots=True)
class _Scope:
    """The definition whose body is being walked. Both None at module level."""

    qualname: str | None = None
    kind: SymbolKind | None = None


class PythonExtractor:
    def extract(
        self, root: Node, lines: LineIndex
    ) -> tuple[list[Symbol], list[Import], list[Reference]]:
        walk = _Walk(lines)
        walk.visit(root, _Scope())
        walk.calls(root, None)
        walk.references.sort(key=lambda reference: reference.line)
        return walk.symbols, walk.imports, walk.references


class _Walk:
    def __init__(self, lines: LineIndex) -> None:
        self._lines = lines
        self.symbols: list[Symbol] = []
        self.imports: list[Import] = []
        self.references: list[Reference] = []

    def visit(self, node: Node, scope: _Scope) -> None:
        for child in node.named_children:
            kind = child.type
            if kind == "decorated_definition":
                definition = child.child_by_field_name("definition")
                if definition is not None:
                    self._define(definition, child, scope)
            elif kind in _DEFINITIONS:
                self._define(child, child, scope)
            elif kind == "import_statement":
                self._import(child, scope)
            elif kind == "import_from_statement":
                self._from_import(child, scope)
            elif kind == "expression_statement":
                # Names assigned inside a function are locals, not definitions.
                if scope.kind is None or scope.kind is SymbolKind.CLASS:
                    self._variable(child, scope)
            elif kind in ("block", "ERROR") or kind.endswith(("_statement", "_clause")):
                # Definitions and imports also live under if/try/with/for/match,
                # and under ERROR nodes when the file does not fully parse.
                self.visit(child, scope)

    def _define(self, node: Node, outer: Node, scope: _Scope) -> None:
        """Record a class or function. ``outer`` includes its decorators, if any."""
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        name = _text(name_node)
        is_class = node.type == "class_definition"
        if is_class:
            kind = SymbolKind.CLASS
        elif scope.kind is SymbolKind.CLASS:
            kind = SymbolKind.METHOD
        else:
            kind = SymbolKind.FUNCTION
        qualname = name if scope.qualname is None else f"{scope.qualname}.{name}"
        body = node.child_by_field_name("body")

        self.symbols.append(
            Symbol(
                name=name,
                qualname=qualname,
                kind=kind,
                span=self._lines.span_of_bytes(outer.start_byte, outer.end_byte),
                signature=_signature(node, body),
                docstring=_docstring(body),
                parent=scope.qualname,
                decorators=tuple(
                    _flat(child)[1:].strip()
                    for child in outer.children
                    if child.type == "decorator"
                ),
                bases=_bases(node) if is_class else (),
            )
        )
        line = self._lines.line_of(node.start_byte)
        for child in outer.children:
            if child.type == "decorator":
                self._refer(_decorator_target(child), ReferenceKind.DECORATE, line, qualname)
        superclasses = node.child_by_field_name("superclasses") if is_class else None
        for base in superclasses.named_children if superclasses is not None else ():
            self._refer(_chain(base), ReferenceKind.INHERIT, line, qualname)
        if body is not None:
            self.visit(body, _Scope(qualname, kind))
            self.calls(body, qualname)

    def calls(self, body: Node, scope: str | None) -> None:
        """Record every call written directly in ``body``, not inside a nested definition."""
        stack = list(body.children)
        while stack:
            node = stack.pop()
            if node.type in _DEFINITIONS or node.type == "decorated_definition":
                continue  # a scope of its own, handled when that definition is recorded
            if node.type == "call":
                function = node.child_by_field_name("function")
                name = _chain(function) if function is not None else None
                # A bare `super()` says nothing by itself; `super().method` is
                # recorded when the enclosing call is reached.
                if name != "super":
                    line = self._lines.line_of(node.start_byte)
                    self._refer(name, ReferenceKind.CALL, line, scope)
            stack.extend(node.children)

    def _refer(self, name: str | None, kind: ReferenceKind, line: int, scope: str | None) -> None:
        if name:
            self.references.append(Reference(name, kind, line, scope))

    def _variable(self, statement: Node, scope: _Scope) -> None:
        """Record ``NAME = value`` and ``NAME: type [= value]`` at module or class level."""
        children = statement.named_children
        if not children or children[0].type != "assignment":
            return
        assignment = children[0]
        target = assignment.child_by_field_name("left")
        if target is None or target.type != "identifier":
            return
        name = _text(target)
        first_line = _flat_bytes(_bytes(statement).split(b"\n", 1)[0])
        if len(first_line) > _MAX_VARIABLE_SIGNATURE:
            first_line = first_line[: _MAX_VARIABLE_SIGNATURE - 1] + "…"
        self.symbols.append(
            Symbol(
                name=name,
                qualname=name if scope.qualname is None else f"{scope.qualname}.{name}",
                kind=SymbolKind.VARIABLE,
                span=self._lines.span_of_bytes(statement.start_byte, statement.end_byte),
                signature=first_line,
                parent=scope.qualname,
            )
        )

    def _import(self, node: Node, scope: _Scope) -> None:
        for item in node.children_by_field_name("name"):
            module, alias = _aliased(item)
            self.imports.append(
                Import(
                    module=module,
                    name=None,
                    alias=alias,
                    level=0,
                    line=self._lines.line_of(item.start_byte),
                    scope=scope.qualname,
                )
            )

    def _from_import(self, node: Node, scope: _Scope) -> None:
        module_node = node.child_by_field_name("module_name")
        if module_node is None:
            return
        module, level = "", 0
        if module_node.type == "relative_import":
            for part in module_node.named_children:
                if part.type == "import_prefix":
                    level = _text(part).count(".")
                elif part.type == "dotted_name":
                    module = _dotted(part)
        else:
            module = _dotted(module_node)

        for child in node.named_children:
            if child.type == "wildcard_import":
                line = self._lines.line_of(child.start_byte)
                self.imports.append(Import(module, "*", None, level, line, scope.qualname))
        for item in node.children_by_field_name("name"):
            name, alias = _aliased(item)
            line = self._lines.line_of(item.start_byte)
            self.imports.append(Import(module, name, alias, level, line, scope.qualname))


def _chain(node: Node) -> str | None:
    """``a.b.c`` for a name or attribute access made only of names; None for anything else.

    ``super().method`` is kept as ``super.method``: which class that is can be
    worked out from the enclosing class, unlike the result of an arbitrary call.
    """
    if node.type == "identifier":
        return _text(node)
    if node.type == "attribute":
        owner = node.child_by_field_name("object")
        attribute = node.child_by_field_name("attribute")
        if owner is None or attribute is None:
            return None
        if owner.type == "call":
            function = owner.child_by_field_name("function")
            prefix = "super" if function is not None and _bytes(function) == b"super" else None
        else:
            prefix = _chain(owner)
        return f"{prefix}.{_text(attribute)}" if prefix else None
    return None


def _decorator_target(decorator: Node) -> str | None:
    """The name a decorator refers to: ``app.command`` for ``@app.command("x")``."""
    for child in decorator.named_children:
        if child.type == "call":
            function = child.child_by_field_name("function")
            return _chain(function) if function is not None else None
        return _chain(child)
    return None


def _bytes(node: Node) -> bytes:
    return node.text or b""


def _text(node: Node) -> str:
    return _bytes(node).decode("utf-8", errors="replace")


def _flat_bytes(raw: bytes) -> str:
    return " ".join(raw.decode("utf-8", errors="replace").split())


def _flat(node: Node) -> str:
    """Node text on one line, with every run of whitespace collapsed to a space."""
    return _flat_bytes(_bytes(node))


def _dotted(node: Node) -> str:
    if node.type != "dotted_name":
        return _text(node)
    return ".".join(_text(part) for part in node.named_children if part.type == "identifier")


def _aliased(item: Node) -> tuple[str, str | None]:
    """Split ``a.b as c`` into (``a.b``, ``c``); a bare name has no alias."""
    if item.type != "aliased_import":
        return _dotted(item), None
    target = item.child_by_field_name("name")
    alias = item.child_by_field_name("alias")
    return (_dotted(target) if target else "", _text(alias) if alias else None)


def _signature(node: Node, body: Node | None) -> str:
    """The header of a definition: from ``def``/``class`` up to the colon before the body."""
    raw = _bytes(node)
    if body is None:
        return _flat_bytes(raw.split(b"\n", 1)[0]).removesuffix(":").rstrip()
    end = body.start_byte
    for child in node.children:
        if child.start_byte >= body.start_byte:
            break
        if child.type == ":":
            # Cut at the colon so a trailing `# comment` on the def line is left out.
            end = child.start_byte
    return _flat_bytes(raw[: end - node.start_byte])


def _docstring(body: Node | None) -> str | None:
    if body is None:
        return None
    for statement in body.named_children:
        if statement.type == "comment":
            continue
        children = statement.named_children
        if statement.type != "expression_statement" or len(children) != 1:
            return None
        if children[0].type not in ("string", "concatenated_string"):
            return None
        return _string_value(_text(children[0]))
    return None


def _string_value(literal: str) -> str | None:
    """Evaluate a string literal the way Python would, or None if it is not a plain string.

    Prefixes, escapes and implicit concatenation all have corner cases, so this
    defers to the real parser. f-strings and bytes are rejected: neither is a docstring.
    """
    try:
        with warnings.catch_warnings():
            # Docstrings with a stray backslash (`\d` in a regex example) warn on compile.
            warnings.simplefilter("ignore", SyntaxWarning)
            value = ast.literal_eval(literal)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(value, str):
        return None
    return inspect.cleandoc(value) or None


def _bases(node: Node) -> tuple[str, ...]:
    superclasses = node.child_by_field_name("superclasses")
    if superclasses is None:
        return ()
    return tuple(
        _flat(argument)
        for argument in superclasses.named_children
        # `metaclass=Meta` and friends are keyword arguments, not base classes.
        if argument.type not in ("keyword_argument", "comment")
    )
