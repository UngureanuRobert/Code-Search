"""Python symbol and import extraction."""

from __future__ import annotations

import ast
import inspect
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass

from tree_sitter import Node

from codesearch.domain import Attribute, Import, Reference, ReferenceKind, Symbol, SymbolKind
from codesearch.text import LineIndex

_DEFINITIONS = ("function_definition", "class_definition")
_MAX_VARIABLE_SIGNATURE = 120
_SELF = ("self", "cls")
# `a().b().c()`: what a variable holds is followed through at most this many calls.
_MAX_TYPE_CALLS = 3
# A variable may hold one of several things (`Reader | Writer`); more than this
# many and saying what it holds says nothing.
_MAX_ALTERNATIVES = 6
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DOTTED = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")

# Per name, every description of what binds it; None for a binding that says nothing.
_Bound = dict[str, set[str | None]]
# Marks a description that came from an annotation. An annotation is evaluated
# outside the function, so a name in it is never one of the function's locals.
_OUTSIDE = "@"


@dataclass(frozen=True, slots=True)
class _Scope:
    """The definition whose body is being walked. Both None at module level."""

    qualname: str | None = None
    kind: SymbolKind | None = None


class PythonExtractor:
    def extract(
        self, root: Node, lines: LineIndex
    ) -> tuple[list[Symbol], list[Import], list[Reference], list[Attribute]]:
        walk = _Walk(lines)
        walk.visit(root, _Scope())
        walk.calls(root, None, _local_types(None, root)[0], {})
        walk.references.sort(key=lambda reference: reference.line)
        attributes = [
            Attribute(owner, name, holds)
            for owner, found in walk.attributes.items()
            for name, holds in sorted(found.items())
        ]
        return walk.symbols, walk.imports, walk.references, attributes


class _Walk:
    def __init__(self, lines: LineIndex) -> None:
        self._lines = lines
        self.symbols: list[Symbol] = []
        self.imports: list[Import] = []
        self.references: list[Reference] = []
        # Per class, what its `self.attribute`s hold, where the code says.
        self.attributes: dict[str, dict[str, str]] = {}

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
            if is_class:
                self.attributes[qualname] = _attribute_types(body)
            self.visit(body, _Scope(qualname, kind))
            types = {} if is_class else _local_types(node, body)[0]
            is_method = kind is SymbolKind.METHOD and scope.qualname is not None
            attributes = self.attributes.get(scope.qualname or "", {}) if is_method else {}
            self.calls(body, qualname, types, attributes)

    def calls(
        self,
        body: Node,
        scope: str | None,
        types: Mapping[str, str],
        attributes: Mapping[str, str],
    ) -> None:
        """Record every call written directly in ``body``, not inside a nested definition.

        ``types`` and ``attributes`` say what the local names and the
        ``self.attribute``s of that body hold, where that is known.
        """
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
                if name and name != "super":
                    line = self._lines.line_of(node.start_byte)
                    receiver = _receiver(name, types, attributes)
                    self._refer(name, ReferenceKind.CALL, line, scope, receiver)
            stack.extend(node.children)

    def _refer(
        self,
        name: str | None,
        kind: ReferenceKind,
        line: int,
        scope: str | None,
        receiver: str | None = None,
    ) -> None:
        if name:
            self.references.append(Reference(name, kind, line, scope, receiver))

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


def _receiver(name: str, types: Mapping[str, str], attributes: Mapping[str, str]) -> str | None:
    """What the variable a method is called on holds, if the code around the call says."""
    parts = name.split(".")
    if len(parts) < 2:
        return None
    if parts[0] in _SELF:
        return attributes.get(parts[1]) if len(parts) > 2 else None
    return types.get(parts[0])


def _local_types(function: Node | None, body: Node) -> tuple[dict[str, str], frozenset[str]]:
    """What the local names of a function hold, and all the names it binds.

    A name has a type only if every place that binds it says what it binds:
    a parameter with an annotation, ``name: T``, ``name = Callee(...)``,
    ``with Callee(...) as name``. One assignment that says nothing and the
    name is unknown; the order of statements is not followed, so anything
    less strict would be a guess presented as a fact. Places that say
    different things make alternatives: the name holds one of them.
    """
    bound: _Bound = {}
    parameters = function.child_by_field_name("parameters") if function is not None else None
    for parameter in parameters.named_children if parameters is not None else ():
        _bind_parameter(parameter, bound)
    for node in _statements(body):
        kind = node.type
        if kind == "assignment":
            _bind_assignment(node, bound)
        elif kind in ("augmented_assignment", "for_statement", "for_in_clause"):
            _bind_unknown(node.child_by_field_name("left"), bound)
        elif kind == "as_pattern":
            _bind_alias(node, bound)
        elif kind == "named_expression":
            _bind_unknown(node.child_by_field_name("name"), bound)
        elif kind in ("global_statement", "nonlocal_statement"):
            for child in node.named_children:
                _bind_unknown(child, bound)

    stated = {name: _agreed(found) for name, found in bound.items()}
    types: dict[str, str] = {}
    for name in stated:
        expression = _through_locals(stated[name], stated, frozenset({name}))
        if expression is not None:
            types[name] = expression
    return types, frozenset(bound)


def _declared(annotation: Node) -> str | None:
    """What an annotation on a local name says, marked as coming from outside the function."""
    described = _annotated(annotation)
    return _OUTSIDE + described if described else None


def _attribute_types(class_body: Node) -> dict[str, str]:
    """What the ``self.attribute``s of a class hold, read from all of its methods.

    An annotation is a statement of intent and wins over what is assigned.
    Without one, every assignment to the attribute has to say what it assigns;
    the attribute then holds one of those things.
    """
    declared: _Bound = {}
    assigned: _Bound = {}
    for statement in class_body.named_children:
        definition = statement
        if statement.type == "decorated_definition":
            definition = statement.child_by_field_name("definition") or statement
        if definition.type == "function_definition":
            _bind_attributes(definition, declared, assigned)
        elif statement.type == "expression_statement":
            for child in statement.named_children:
                target = child.child_by_field_name("left") if child.type == "assignment" else None
                annotation = child.child_by_field_name("type")
                if target is not None and target.type == "identifier" and annotation is not None:
                    declared.setdefault(_text(target), set()).add(_annotated(annotation))
    types: dict[str, str] = {}
    for name in declared.keys() | assigned.keys():
        expression = _agreed(declared[name]) if name in declared else _agreed(assigned[name])
        if expression is not None:
            types[name] = expression.replace(_OUTSIDE, "")
    return types


def _bind_attributes(method: Node, declared: _Bound, assigned: _Bound) -> None:
    """Record what one method says about ``self.attribute``s."""
    body = method.child_by_field_name("body")
    parameters = method.child_by_field_name("parameters")
    first = parameters.named_children[:1] if parameters is not None else []
    if body is None or not first or first[0].type != "identifier":
        return
    owner = _text(first[0])
    types, names = _local_types(method, body)
    for node in _statements(body):
        target = node.child_by_field_name("left") if node.type == "assignment" else None
        if target is None or target.type != "attribute":
            continue
        holder = target.child_by_field_name("object")
        attribute = target.child_by_field_name("attribute")
        if holder is None or attribute is None or _bytes(holder) != owner.encode():
            continue
        annotation = node.child_by_field_name("type")
        value = node.child_by_field_name("right")
        if annotation is not None:
            declared.setdefault(_text(attribute), set()).add(_annotated(annotation))
        elif value is not None and value.type == "identifier":
            # `self.stream = stream`: the attribute holds what the local holds.
            assigned.setdefault(_text(attribute), set()).add(types.get(_text(value)))
        else:
            expression = _called(value) if value is not None else None
            expression = _through_locals(expression, types, frozenset(), known=names)
            assigned.setdefault(_text(attribute), set()).add(expression)


def _statements(body: Node) -> list[Node]:
    """Every node of a body that belongs to it, not to a definition nested inside."""
    found = []
    stack = list(body.children)
    while stack:
        node = stack.pop()
        if node.type in _DEFINITIONS or node.type in ("decorated_definition", "lambda"):
            continue
        found.append(node)
        stack.extend(node.children)
    return found


def _agreed(found: set[str | None]) -> str | None:
    """What a name holds going by all its bindings: one thing, or one of a few.

    None if any binding says nothing, or if together they say too much.
    """
    if not found or None in found:
        return None
    alternatives = sorted({alternative for said in found if said for alternative in _split(said)})
    return "|".join(alternatives) if len(alternatives) <= _MAX_ALTERNATIVES else None


def _split(description: str) -> list[str]:
    """The alternatives of a description, each keeping the mark of where it came from."""
    mark = _OUTSIDE if description.startswith(_OUTSIDE) else ""
    return [mark + alternative for alternative in description.removeprefix(_OUTSIDE).split("|")]


def _through_locals(
    expression: str | None,
    stated: Mapping[str, str | None],
    seen: frozenset[str],
    known: frozenset[str] | None = None,
) -> str | None:
    """Rewrite ``client.get()`` in terms of what the local ``client`` holds.

    Leaves alone an expression that starts at a module-level name or at
    ``self``; gives up on one that starts at a local of unknown type.
    """
    if expression is None:
        return None
    rewritten: dict[str, None] = {}
    for alternative in expression.split("|"):
        if alternative.startswith(_OUTSIDE):
            found: list[str] = [alternative.removeprefix(_OUTSIDE)]
        else:
            match = _NAME.match(alternative)
            root = match.group() if match else ""
            local = root in stated if known is None else root in known
            if not local or root in _SELF:
                found = [alternative]
            else:
                rest = alternative[len(root) :]
                if root in seen or not rest.startswith("."):
                    return None  # defined in terms of itself, or a local being called
                base = _through_locals(stated.get(root), stated, seen | {root}, known)
                if base is None:
                    return None
                found = [held + rest for held in base.split("|")]
        if any(held.count("(") > _MAX_TYPE_CALLS for held in found):
            return None
        rewritten.update(dict.fromkeys(found))
    return "|".join(rewritten) if len(rewritten) <= _MAX_ALTERNATIVES else None


def _bind_parameter(parameter: Node, bound: _Bound) -> None:
    if parameter.type == "identifier":
        bound.setdefault(_text(parameter), set()).add(None)
        return
    name = parameter.child_by_field_name("name")
    if name is None and parameter.named_children:
        name = parameter.named_children[0]
    if name is None or name.type != "identifier":
        _bind_unknown(name, bound)  # `*args: T` is a tuple of T, not a T
        return
    annotation = parameter.child_by_field_name("type")
    bound.setdefault(_text(name), set()).add(
        _declared(annotation) if annotation is not None else None
    )


def _bind_assignment(node: Node, bound: _Bound) -> None:
    target = node.child_by_field_name("left")
    if target is None or target.type != "identifier":
        _bind_unknown(target, bound)
        return
    annotation = node.child_by_field_name("type")
    value = node.child_by_field_name("right")
    while value is not None and value.type == "assignment":  # a = b = Callee()
        value = value.child_by_field_name("right")
    if annotation is not None:
        described = _declared(annotation)
    else:
        described = _called(value) if value is not None else None
    bound.setdefault(_text(target), set()).add(described)


def _bind_alias(node: Node, bound: _Bound) -> None:
    """``with Callee(...) as name`` says what ``name`` holds; ``except E as name`` does not."""
    alias = node.child_by_field_name("alias")
    names = alias.named_children if alias is not None else []
    value = node.named_children[0] if node.named_children else None
    in_with = node.parent is not None and node.parent.type == "with_item"
    if in_with and value is not None and len(names) == 1 and names[0].type == "identifier":
        bound.setdefault(_text(names[0]), set()).add(_called(value, "(with)"))
    else:
        _bind_unknown(alias, bound)


def _bind_unknown(target: Node | None, bound: _Bound) -> None:
    """Mark the names a target binds as holding something unknown.

    ``self.x = ...`` and ``d[k] = ...`` bind no name, so they mark nothing.
    """
    if target is None or target.type in ("attribute", "subscript"):
        return
    if target.type == "identifier":
        bound.setdefault(_text(target), set()).add(None)
        return
    for child in target.named_children:
        _bind_unknown(child, bound)


def _called(value: Node, how: str = "()") -> str | None:
    """``callee()`` for a call of a plain dotted name, awaited or not; None for anything else."""
    if value.type == "await" and value.named_children:
        value = value.named_children[0]
    if value.type != "call":
        return None
    function = value.child_by_field_name("function")
    name = _chain(function) if function is not None else None
    return f"{name}{how}" if name and name.partition(".")[0] != "super" else None


def _annotated(annotation: Node) -> str | None:
    """``T()`` for an annotation that means "an instance of T"; None for anything looser.

    ``A | B`` and ``Union[A, B]`` give ``A()|B()``: an instance of one of them.
    ``None`` in a union is left out, since nothing is called on it.
    """
    names = _annotation_names(annotation)
    if not names or len(names) > _MAX_ALTERNATIVES:
        return None
    return "|".join(f"{name}()" for name in dict.fromkeys(names))


def _annotation_names(node: Node) -> list[str] | None:
    """The classes an annotation names; None if any part of it is not simply a class."""
    kind = node.type
    if kind in ("type", "parenthesized_expression"):
        inner = node.named_children
        return _annotation_names(inner[0]) if len(inner) == 1 else None
    if kind == "none":
        return []
    if kind in ("identifier", "attribute"):
        name = _chain(node)
        return [name] if name else None
    if kind == "string":  # a forward reference: "Response", "Response | None"
        text = "".join(_text(part) for part in node.named_children if part.type == "string_content")
        options = [option.strip() for option in text.split("|")]
        named = [option for option in options if option != "None"]
        return named if all(_DOTTED.fullmatch(option) for option in named) else None
    if kind == "binary_operator":  # A | B | None
        operator = node.child_by_field_name("operator")
        if operator is None or _bytes(operator) != b"|":
            return None
        sides = [node.child_by_field_name("left"), node.child_by_field_name("right")]
        parts = [_annotation_names(side) if side is not None else None for side in sides]
    elif kind in ("subscript", "generic_type"):  # typing.Optional[T], Union[A, B]
        if kind == "subscript":
            wrapper = node.child_by_field_name("value")
            arguments = node.children_by_field_name("subscript")
        else:
            children = node.named_children
            wrapper = children[0] if children else None
            arguments = children[1].named_children if len(children) > 1 else []
        wraps = _chain(wrapper) if wrapper is not None else None
        allowed = {"Optional": 1, "Union": _MAX_ALTERNATIVES + 1}
        most = allowed.get(wraps.rpartition(".")[2], 0) if wraps else 0
        if not 1 <= len(arguments) <= most:
            return None  # list[T], dict[K, V], Callable[...]: not an instance of T
        parts = [_annotation_names(argument) for argument in arguments]
    else:
        return None
    if any(part is None for part in parts):
        return None
    return [name for part in parts if part for name in part]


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
