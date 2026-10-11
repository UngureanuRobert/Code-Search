"""Python symbol and import extraction."""

from __future__ import annotations

import ast
import inspect
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace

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

# Marks a description that came from an annotation. An annotation is evaluated
# outside the function, so a name in it is never one of the function's locals.
_OUTSIDE = "@"
# In place of a description: the name is not a local, so it means what it says.
_AS_WRITTEN = "<as written>"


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
        walk.calls(root, None, _Locals(None, root))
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
        self._locals: dict[int, _Locals] = {}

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
                self.attributes[qualname] = self._attributes_of(body)
            self.visit(body, _Scope(qualname, kind))
            local = _Locals(None, None) if is_class else self._locals_of(node, body)
            self.calls(body, qualname, local)

    def _locals_of(self, function: Node, body: Node) -> _Locals:
        if function.id not in self._locals:
            self._locals[function.id] = _Locals(function, body)
        return self._locals[function.id]

    def _attributes_of(self, class_body: Node) -> dict[str, str]:
        """What the ``self.attribute``s of a class hold, read from all of its methods.

        An annotation is a statement of intent and wins over what is assigned.
        Without one, every assignment to the attribute has to say what it
        assigns; the attribute then holds one of those things.
        """
        declared: dict[str, set[str | None]] = {}
        assigned: dict[str, set[str | None]] = {}
        for statement in class_body.named_children:
            definition = statement
            if statement.type == "decorated_definition":
                definition = statement.child_by_field_name("definition") or statement
            body = definition.child_by_field_name("body")
            if definition.type == "function_definition" and body is not None:
                local = self._locals_of(definition, body)
                for key, found in local.bound.items():
                    owner, _, name = key.partition(".")
                    if owner not in _SELF or not name or "." in name:
                        continue
                    for binding in found:
                        if binding.kind == "declared":
                            declared.setdefault(name, set()).add(local.said(binding))
                        elif binding.kind == "assigned":
                            assigned.setdefault(name, set()).add(local.said(binding))
            elif statement.type == "expression_statement":
                for child in statement.named_children:
                    target = (
                        child.child_by_field_name("left") if child.type == "assignment" else None
                    )
                    annotation = child.child_by_field_name("type")
                    if (
                        target is not None
                        and target.type == "identifier"
                        and annotation is not None
                    ):
                        declared.setdefault(_text(target), set()).add(_annotated(annotation))
        types: dict[str, str] = {}
        for name in declared.keys() | assigned.keys():
            expression = _agreed(declared[name] if name in declared else assigned[name])
            if expression is not None:
                types[name] = expression
        return types

    def calls(self, body: Node, scope: str | None, local: _Locals) -> None:
        """Record every call written directly in ``body``, not inside a nested definition.

        ``local`` says what the names of that body hold where a call is made
        on one, as far as the code around the call says.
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
                    receiver = local.receiver(name, node)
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


@dataclass(frozen=True, slots=True, eq=False)
class _Binding:
    """One place in a function that says what a name, or a chain such as ``self.stream``, holds.

    Two places that say the same thing are still two places, hence ``eq=False``.
    """

    start: int
    """Byte offset from which it holds; -1 for a parameter."""
    holds: str | None
    """A description as written at that place; None if the place says nothing."""
    read: Node | None = None
    """Where the names in ``holds`` are read: the value assigned, the test made."""
    block: Node | None = None
    """The statements among which, from ``start`` on, it is certain to have happened."""
    private: bool = False
    """A name of a comprehension or of a lambda: it exists only inside ``block``."""
    kind: str = "assigned"
    """``assigned``, ``declared`` by an annotation, ``narrowed`` by an ``isinstance``
    test, or ``derived``: an attribute of whatever the name before it holds."""


class _Locals:
    """What the names of one function hold, at each place in it.

    A place that binds a name says what it binds or says nothing: a parameter
    with an annotation, ``name: T``, ``name = Callee(...)``, ``with Callee(...)
    as name``, ``a, b = callee()``, ``name = this if test else that``,
    ``assert isinstance(name, T)``. The same goes for a chain of attributes
    such as ``self.stream``.

    The order of statements is followed as far as their layout shows it. A
    binding that is a statement of a block is certain to have happened for
    every later statement of that block, so it hides the ones before it. One
    under an ``if``, a loop or a ``try`` may or may not have happened: it adds
    an alternative. In a loop, what is bound further down comes round again.
    If one of the bindings that may be in force says nothing, the name is
    unknown there: anything less strict would be a guess presented as a fact.
    """

    def __init__(self, function: Node | None, body: Node | None) -> None:
        self.bound: dict[str, list[_Binding]] = {}
        self._body = body
        self._said: dict[_Binding, str | None] = {}
        if body is None:
            return
        parameters = function.child_by_field_name("parameters") if function is not None else None
        for parameter in parameters.named_children if parameters is not None else ():
            name, annotation = _parameter(parameter)
            # `self` is the instance: the graph knows which class that is.
            if name and name not in _SELF:
                holds = _declared(annotation) if annotation is not None else None
                self._bind(name, _Binding(-1, holds, None, body, kind="declared"))
        self._collect(body)

    def receiver(self, name: str, call: Node) -> str | None:
        """What the object a method is called on holds, for the call written as ``name``."""
        parts = name.split(".")
        if len(parts) < 2:
            return None
        described = self.describe(parts[:-1], call, frozenset())
        return None if described in (None, _AS_WRITTEN, *_SELF) else described

    def said(self, binding: _Binding, seen: frozenset[_Binding] = frozenset()) -> str | None:
        """What one binding says, with the locals it mentions replaced by what they hold."""
        if binding not in self._said:
            self._said[binding] = self._expand(binding.holds, binding.read, seen | {binding})
        return self._said[binding]

    def describe(self, parts: Sequence[str], use: Node, seen: frozenset[_Binding]) -> str | None:
        """What the dotted name ``parts`` holds at ``use``; `_AS_WRITTEN` if nothing here says."""
        found = self.bound.get(".".join(parts), [])
        if len(parts) == 1:
            if not found:
                return parts[0] if parts[0] in _SELF else _AS_WRITTEN
            return self._held(found, parts, use, seen)
        if not found:
            return self._derived(parts, use, seen)
        # Something here says what the chain holds. Until it does, and again
        # once the object it is an attribute of is replaced, it holds whatever
        # that object's attribute holds.
        places = [*found, _Binding(-1, None, None, self._body, kind="derived")]
        for end in range(1, len(parts)):
            for binding in self.bound.get(".".join(parts[:end]), ()):
                if binding.kind != "narrowed":
                    places.append(replace(binding, holds=None, read=None, kind="derived"))
        return self._held(places, parts, use, seen)

    def _held(
        self, places: Sequence[_Binding], parts: Sequence[str], use: Node, seen: frozenset[_Binding]
    ) -> str | None:
        """What the bindings that may be in force at ``use`` say together."""
        reaching = self._reaching(places, use)
        if not reaching:
            return None
        alternatives: dict[str, None] = {}
        for binding in reaching:
            if len(parts) > 1 and binding.holds is None:
                found = self._derived(parts, use, seen)
            elif binding in seen:
                return None  # described in terms of itself: round a loop
            else:
                found = self.said(binding, seen)
            if found is None:
                return None
            if found == _AS_WRITTEN:
                if len(reaching) > 1:
                    return None
                return found
            alternatives.update(dict.fromkeys(found.split("|")))
        return "|".join(sorted(alternatives)) if len(alternatives) <= _MAX_ALTERNATIVES else None

    def _derived(self, parts: Sequence[str], use: Node, seen: frozenset[_Binding]) -> str | None:
        """``parts`` as an attribute of what the name before its last dot holds."""
        base = self.describe(parts[:-1], use, seen)
        if base is None or base == _AS_WRITTEN:
            return base
        return "|".join(f"{held}.{parts[-1]}" for held in base.split("|"))

    def _reaching(self, places: Sequence[_Binding], use: Node) -> list[_Binding] | None:
        """The bindings one of which is in force at ``use``; None if the name is another's there."""
        at = use.start_byte
        loops: list[Node] = []
        later = False
        node = use.parent
        while node is not None and node != self._body:
            if node.type in ("for_statement", "while_statement"):
                loops.append(node)
            later = later or node.type in ("lambda", "generator_expression")
            node = node.parent

        visible: list[tuple[_Binding, bool]] = []
        for binding in places:
            block = binding.block
            inside = block is not None and block.start_byte <= at < block.end_byte
            if binding.private:
                if inside:
                    return None  # the comprehension's or the lambda's own name
                continue
            visible.append((binding, inside))
        if later:
            # Runs when it is called, by which time any of them may be in force.
            return [binding for binding, _ in visible]
        certain = [binding for binding, inside in visible if inside and binding.start <= at]
        last = max(certain, key=lambda binding: binding.start, default=None)
        floor = last.start if last is not None else -2
        # A loop the last certain binding is outside of: what it binds comes round again.
        # A binding holds from the end of its statement, which may be the end of the loop.
        around = [
            loop
            for loop in loops
            if last is None or not loop.start_byte <= last.start <= loop.end_byte
        ]
        return [
            binding
            for binding, _ in visible
            if binding is last
            or floor < binding.start <= at
            or any(loop.start_byte <= binding.start <= loop.end_byte for loop in around)
        ]

    def _expand(
        self, description: str | None, site: Node | None, seen: frozenset[_Binding]
    ) -> str | None:
        """Rewrite ``client.get()`` in terms of what the local ``client`` holds where it is read.

        Leaves alone what starts at a module-level name; gives up on what
        starts at a local of unknown type.
        """
        if description is None:
            return None
        rewritten: dict[str, None] = {}
        for alternative in description.split("|"):
            match = _DOTTED.match(alternative)
            if alternative.startswith(_OUTSIDE) or site is None or match is None:
                found = [alternative.removeprefix(_OUTSIDE)]
            else:
                names = match.group().split(".")
                rest = alternative[match.end() :]
                # In `client.get()` the object is `client`; in `request.url` it is all of it.
                called = rest.startswith("(")
                owner = names[:-1] if called else names
                method = f".{names[-1]}" if called and owner else ""
                base = self.describe(owner or names, site, seen)
                if base == _AS_WRITTEN:
                    found = [alternative]
                elif base is None:
                    return None
                elif called and not owner and ("(" in base or "[" in base):
                    return None  # a local holding the result of a call, itself called
                else:
                    found = [f"{held}{method}{rest}" for held in base.split("|")]
            if any(held.count("(") > _MAX_TYPE_CALLS for held in found):
                return None
            rewritten.update(dict.fromkeys(found))
        return "|".join(rewritten) if len(rewritten) <= _MAX_ALTERNATIVES else None

    def _bind(self, key: str, binding: _Binding) -> None:
        self.bound.setdefault(key, []).append(binding)

    def _unknown(
        self, target: Node | None, start: int, block: Node | None = None, private: bool = False
    ) -> None:
        """Mark what a target binds as holding something nothing here describes."""
        for name in _names(target):
            self._bind(name, _Binding(start, None, None, block, private))
        chain = _chain(target) if target is not None and target.type == "attribute" else None
        if chain:
            self._bind(chain, _Binding(start, None))

    def _collect(self, body: Node) -> None:
        # An explicit stack: an expression of a few thousand terms is that many levels deep.
        stack = [body]
        while stack:
            node = stack.pop()
            for child in node.children:
                kind = child.type
                if kind in _DEFINITIONS or kind == "decorated_definition":
                    continue  # a scope of its own
                if kind == "assignment":
                    self._assignment(child)
                elif kind == "augmented_assignment":
                    self._unknown(child.child_by_field_name("left"), child.end_byte)
                elif kind == "for_statement":
                    self._unknown(child.child_by_field_name("left"), child.start_byte)
                elif kind == "for_in_clause":
                    # `node` is the comprehension, the only place its names exist.
                    self._unknown(child.child_by_field_name("left"), node.start_byte, node, True)
                elif kind == "lambda":
                    parameters = child.child_by_field_name("parameters")
                    for parameter in parameters.named_children if parameters is not None else ():
                        name, _ = _parameter(parameter)
                        if name:
                            self._bind(name, _Binding(child.start_byte, None, None, child, True))
                elif kind == "as_pattern":
                    self._alias(child)
                elif kind == "named_expression":
                    name_node = child.child_by_field_name("name")
                    value = child.child_by_field_name("value")
                    if name_node is not None and value is not None:
                        holds = _described(value)
                        self._bind(_text(name_node), _Binding(child.end_byte, holds, value))
                elif kind == "assert_statement" and child.named_children:
                    self._narrow(child.named_children[0], child.end_byte, _block_of(child))
                elif kind in ("if_statement", "elif_clause"):
                    self._test(child)
                stack.append(child)

    def _assignment(self, node: Node) -> None:
        target = node.child_by_field_name("left")
        annotation = node.child_by_field_name("type")
        value = node.child_by_field_name("right")
        while value is not None and value.type == "assignment":  # a = b = Callee()
            value = value.child_by_field_name("right")
        if target is None:
            return
        end, block = node.end_byte, _block_of(node)
        key = _chain(target) if target.type in ("identifier", "attribute") else None
        if key and key.partition(".")[0] != "super":
            if annotation is not None:
                declared = _Binding(end, _declared(annotation), None, block, kind="declared")
                self._bind(key, declared)
            else:
                holds = _described(value) if value is not None else None
                self._bind(key, _Binding(end, holds, value, block))
            return
        names = target.named_children if target.type in ("pattern_list", "tuple_pattern") else []
        if value is None or not names or any(name.type != "identifier" for name in names):
            self._unknown(target, end)
            return
        if value.type in ("expression_list", "tuple") and len(value.named_children) == len(names):
            given = [(_described(item), item) for item in value.named_children]  # a, b = x, y
        else:
            called = _called(value)  # a, b = callee(): the items of what it returns
            given = [
                (f"{called}[{position}]" if called else None, value)
                for position in range(len(names))
            ]
        for name, (holds, read) in zip(names, given, strict=True):
            self._bind(_text(name), _Binding(end, holds, read, block))

    def _alias(self, node: Node) -> None:
        """``with Callee(...) as name`` says what ``name`` holds; ``except E as name`` does not."""
        alias = node.child_by_field_name("alias")
        names = alias.named_children if alias is not None else []
        value = node.named_children[0] if node.named_children else None
        item = node.parent
        in_with = item is not None and item.type == "with_item"
        if in_with and value is not None and len(names) == 1 and names[0].type == "identifier":
            clause = item.parent if item is not None else None
            statement = clause.parent if clause is not None else None
            block = _block_of(statement) if statement is not None else None
            holds = _called(value, "(with)")
            self._bind(_text(names[0]), _Binding(node.end_byte, holds, value, block))
        else:
            self._unknown(alias, node.end_byte)

    def _test(self, node: Node) -> None:
        """What an ``if`` says about a name: inside it, or after it when it leaves otherwise."""
        test = node.child_by_field_name("condition")
        then = node.child_by_field_name("consequence")
        if test is None or then is None:
            return
        self._narrow(test, then.start_byte, then)
        alone = node.type == "if_statement" and not node.children_by_field_name("alternative")
        if alone and test.type == "not_operator" and _leaves(then):
            # if not isinstance(x, T): raise ...   from here on, x is a T
            argument = test.child_by_field_name("argument")
            if argument is not None:
                self._narrow(argument, node.end_byte, _block_of(node))

    def _narrow(self, test: Node, start: int, block: Node | None) -> None:
        found = _narrowed(test)
        if found is not None:
            self._bind(found[0], _Binding(start, found[1], test, block, kind="narrowed"))


def _declared(annotation: Node) -> str | None:
    """What an annotation on a local name says, marked as coming from outside the function."""
    described = _annotated(annotation)
    return "|".join(_OUTSIDE + name for name in described.split("|")) if described else None


def _agreed(found: set[str | None]) -> str | None:
    """What an attribute holds going by everything said of it: one thing, or one of a few.

    None if one of them says nothing, or if together they say too much.
    """
    if not found or None in found:
        return None
    alternatives = sorted(
        {alternative for said in found if said for alternative in said.split("|")}
    )
    return "|".join(alternatives) if len(alternatives) <= _MAX_ALTERNATIVES else None


def _block_of(node: Node) -> Node | None:
    """The statements a statement is one of; None if it is part of an expression."""
    parent = node.parent
    while parent is not None and parent.type == "assignment":
        parent = parent.parent
    if parent is not None and parent.type == "expression_statement":
        parent = parent.parent
    return parent if parent is not None and parent.type in ("block", "module") else None


def _leaves(block: Node) -> bool:
    """Whether a block always ends by leaving: nothing after the ``if`` it belongs to runs."""
    statements = [child for child in block.named_children if child.type != "comment"]
    leaving = ("raise_statement", "return_statement", "continue_statement", "break_statement")
    return bool(statements) and statements[-1].type in leaving


def _names(target: Node | None) -> list[str]:
    """The plain names a target binds. ``self.x = ...`` and ``d[k] = ...`` bind none."""
    found = []
    stack = [target] if target is not None else []
    while stack:
        node = stack.pop()
        if node.type == "identifier":
            found.append(_text(node))
        elif node.type not in ("attribute", "subscript"):
            stack.extend(reversed(node.named_children))
    return found


def _parameter(parameter: Node) -> tuple[str | None, Node | None]:
    """The name a parameter binds and its annotation, if that says what the name holds."""
    if parameter.type == "identifier":
        return _text(parameter), None
    name = parameter.child_by_field_name("name")
    if name is None and parameter.named_children:
        name = parameter.named_children[0]
    if name is None or name.type != "identifier":
        inner = _names(name)  # `*args: T` is a tuple of T, not a T
        return (inner[0] if inner else None), None
    return _text(name), parameter.child_by_field_name("type")


def _narrowed(test: Node) -> tuple[str, str] | None:
    """The name and what it holds, for the test ``isinstance(name, Class)``; None for any other."""
    while test.type == "parenthesized_expression" and len(test.named_children) == 1:
        test = test.named_children[0]
    if test.type != "call":
        return None
    function = test.child_by_field_name("function")
    arguments = test.child_by_field_name("arguments")
    if function is None or arguments is None or _bytes(function) != b"isinstance":
        return None
    given = arguments.named_children
    if len(given) != 2:
        return None
    key = _chain(given[0])
    classes = given[1].named_children if given[1].type == "tuple" else [given[1]]
    names = [_chain(item) for item in classes]
    if not key or key.partition(".")[0] == "super" or not names or not all(names):
        return None
    if len(names) > _MAX_ALTERNATIVES:
        return None
    return key, "|".join(f"{name}()" for name in dict.fromkeys(names))


def _described(value: Node, depth: int = 0) -> str | None:
    """What an expression gives, where its shape says: a call of a dotted name or such a name.

    ``this if test else that`` gives one of the two. Anything else says nothing.
    """
    while value.type in ("await", "parenthesized_expression") and len(value.named_children) == 1:
        value = value.named_children[0]
    if value.type == "conditional_expression":
        sides = value.named_children
        if len(sides) != 3 or depth == _MAX_ALTERNATIVES:
            return None
        first, second = _described(sides[0], depth + 1), _described(sides[2], depth + 1)
        return f"{first}|{second}" if first and second else None
    if value.type == "call":
        return _called(value)
    name = _chain(value)
    return name if name and name.partition(".")[0] != "super" else None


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
