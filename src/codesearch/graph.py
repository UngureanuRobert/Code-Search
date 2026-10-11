"""The reference graph of a snapshot: which definition uses which.

File analysis records names as written (``self.send``, ``httpx.get``). This
module decides what each name refers to, which needs every file of the
snapshot at once: an import in one file points at a definition in another.

Python is dynamic, so resolution is honest about how sure it is. Every edge
carries a confidence:

- ``local``      a definition in the same file: at its top level, or inside the
                 function the name is used in or one around it
- ``import``     reached through the file's imports, following re-exports
- ``self``       ``self.method`` where the enclosing class defines ``method``
- ``inherited``  found on a base class of the enclosing class
- ``typed``      a method of the class a variable or attribute holds, where an
                 annotation or the call that created it says which class that is.
                 Where it may hold one of several classes, the call counts only
                 if all of those that have the method lead to the same one
- ``name``       a guess: the only definition in the repository with that name

Anything else is left unresolved rather than guessed.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from codesearch.domain import (
    Attribute,
    Import,
    Reference,
    ReferenceKind,
    Symbol,
    SymbolKind,
)
from codesearch.languages import is_test_path

_MAX_HOPS = 6  # re-export chains and class hierarchies longer than this are not followed
# The steps of a receiver after its first name: `()`, `(with)` or `.attribute`.
_STEP = re.compile(r"\((with)?\)|\.([A-Za-z_][A-Za-z0-9_]*)")
_DOTTED = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")
_GENERIC = re.compile(r"(?:[A-Za-z_][A-Za-z0-9_.]*\.)?([A-Za-z_][A-Za-z0-9_]*)\[(.+)\]")
# Return annotations of functions used in a `with`: the value bound is the one inside.
_YIELDING = frozenset(
    {
        "Iterator",
        "AsyncIterator",
        "Generator",
        "AsyncGenerator",
        "ContextManager",
        "AsyncContextManager",
        "AbstractContextManager",
        "AbstractAsyncContextManager",
    }
)
MODULE_SCOPE = "<module>"

Node = tuple[str, str]  # (path, qualname)


@dataclass(frozen=True, slots=True)
class FileFacts:
    """What one file contributes to the graph."""

    path: str
    symbols: Sequence[Symbol]
    imports: Sequence[Import]
    references: Sequence[Reference]
    attributes: Sequence[Attribute] = ()


@dataclass(frozen=True, slots=True)
class Edge:
    source: Node
    target: Node
    kind: str
    confidence: str
    line: int


@dataclass(frozen=True, slots=True)
class Dependent:
    node: Node
    depth: int
    confidence: str
    """The weakest confidence on the path that leads here."""
    via: Node
    line: int = 0
    """The line, in this dependent's file, of the use that makes it a dependent."""


def module_of(path: str) -> str:
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


@dataclass(slots=True)
class _Index:
    modules: dict[str, str] = field(default_factory=dict)  # module name -> path
    symbols: dict[str, dict[str, Symbol]] = field(
        default_factory=dict
    )  # path -> qualname -> symbol
    imports: dict[str, Sequence[Import]] = field(default_factory=dict)
    by_name: dict[str, list[Node]] = field(default_factory=lambda: defaultdict(list))
    # class -> attribute name -> what it holds, written like a receiver
    attributes: dict[Node, dict[str, str]] = field(default_factory=dict)

    def has(self, path: str, qualname: str) -> bool:
        return qualname in self.symbols.get(path, {})


def resolve(files: Iterable[FileFacts]) -> list[Edge]:
    """Turn every reference of a snapshot into an edge, where its target can be determined."""
    edges = []
    for path, reference, found in resolve_references(files):
        if found is not None:
            target, confidence = found
            source = (path, reference.scope or MODULE_SCOPE)
            if target != source:
                edges.append(Edge(source, target, reference.kind.value, confidence, reference.line))
    return edges


def resolve_references(
    files: Iterable[FileFacts],
) -> list[tuple[str, Reference, tuple[Node, str] | None]]:
    """Every reference of a snapshot with what it resolves to: (target, confidence) or None."""
    files = list(files)
    index = _Index()
    for facts in files:
        index.modules[module_of(facts.path)] = facts.path
        table: dict[str, Symbol] = {}
        for symbol in facts.symbols:
            table.setdefault(symbol.qualname, symbol)
            if symbol.kind is not SymbolKind.VARIABLE and not is_test_path(facts.path):
                index.by_name[symbol.name].append((facts.path, symbol.qualname))
        index.symbols[facts.path] = table
        index.imports[facts.path] = facts.imports
        for attribute in facts.attributes:
            held = index.attributes.setdefault((facts.path, attribute.owner), {})
            held[attribute.name] = attribute.holds

    return [
        (facts.path, reference, _resolve_reference(index, facts.path, reference))
        for facts in files
        for reference in facts.references
    ]


def _resolve_reference(index: _Index, path: str, reference: Reference) -> tuple[Node, str] | None:
    parts = reference.name.split(".")
    root, rest = parts[0], parts[1:]

    if reference.receiver is not None:
        # A local variable hides whatever else has its name, so this comes first.
        typed = _resolve_typed(index, path, reference, parts)
        if typed is not None:
            return typed, "typed"

    if root in ("self", "cls", "super") and rest:
        owner = _enclosing_class(index, path, reference.scope)
        if owner is not None and len(rest) == 1:
            include_own = root != "super"
            found = _find_member(index, (path, owner), rest[0], include_own, _MAX_HOPS)
            if found is not None:
                return found
        if owner is not None and len(rest) > 1 and root != "super":
            # `self.cookies.extract(...)`: what the class, or a base of it,
            # says its `cookies` holds, as a property or by assigning it.
            through = _through_attributes(index, [(path, owner)], rest)
            if through is not None:
                return through, "typed"
        return _guess_by_name(index, rest[-1])

    # A name is looked up in the enclosing functions before the module, as Python does.
    inner = _defined_around(index, path, root, reference.scope)
    if inner is not None:
        qualname = ".".join([inner, *rest])
        while not index.has(path, qualname):
            qualname = qualname.rpartition(".")[0]
        return (path, qualname), "local"

    bound = _binding(index, path, root, reference.scope)
    if bound is not None:
        target = _follow(index, bound, rest)
        return (target, "import") if target is not None else None

    if index.has(path, root):
        qualname = ".".join(parts)
        # `Config.load().x` names nothing; fall back to `Config.load`, then `Config`.
        while not index.has(path, qualname):
            qualname = qualname.rpartition(".")[0]
        return (path, qualname), "local"

    starred = _star_binding(index, path, root, _MAX_HOPS)
    if starred is not None:
        target = _follow(index, starred, rest)
        return (target, "import") if target is not None else None

    # An attribute of something unknown (`response.read()`): only a unique name is worth a guess.
    return _guess_by_name(index, rest[-1]) if rest else None


def _resolve_typed(index: _Index, path: str, reference: Reference, parts: list[str]) -> Node | None:
    """The method a call lands on, given what the variable it is called on holds."""
    names = parts[2:] if parts[0] in ("self", "cls") else parts[1:]
    owners = _instances(index, path, reference.scope, reference.receiver or "")
    return _through_attributes(index, owners, names) if owners and names else None


def _through_attributes(index: _Index, owners: Sequence[Node], names: Sequence[str]) -> Node | None:
    """The method ``names`` ends in, starting from an instance of one of ``owners``."""
    owners = list(owners)
    for name in names[:-1]:
        # `response.headers.get`: what does the `headers` of each class hold?
        owners = list(dict.fromkeys(held for owner in owners for held in _held(index, owner, name)))
        if not owners:
            return None
    # The variable holds one of `owners`. Those without the method cannot be
    # what it holds at this call; the others have to agree on where it leads.
    found = [_find_member(index, owner, names[-1], True, _MAX_HOPS) for owner in owners]
    targets = {member[0] for member in found if member is not None}
    return targets.pop() if len(targets) == 1 else None


def _held(index: _Index, owner: Node, name: str) -> list[Node]:
    """The classes an attribute of a class holds: a property's return type, or what is assigned."""
    member = _find_member(index, owner, name, True, _MAX_HOPS)
    if member is not None:
        declared = _declared_class(index, member[0], False)
        return [declared] if declared is not None else []
    for holder in _lineage(index, owner, _MAX_HOPS):
        holds = index.attributes.get(holder, {}).get(name)
        if holds is not None:
            # Names in it are those of the class's own file; `self` is the class.
            return _instances(index, holder[0], holder[1], holds)
    return []


def _instances(index: _Index, path: str, scope: str | None, receiver: str) -> list[Node]:
    """The classes a receiver such as ``Reader()|Writer()`` may be an instance of.

    An alternative that names nothing in the repository, a builtin or a class
    of a dependency, is left out: no call on it can land here. One that names
    something here which is not a class, an alias or a type variable, could
    mean anything, and then nothing is claimed at all.
    """
    classes: dict[Node, None] = {}
    for alternative in receiver.split("|"):
        head = alternative.partition("(")[0]
        named = _resolve_reference(index, path, Reference(head, ReferenceKind.CALL, 0, scope))
        if named is None:
            continue
        found = _instance(index, path, scope, alternative)
        if found is None:
            return []
        classes[found] = None
    return list(classes)


def _instance(index: _Index, path: str, scope: str | None, receiver: str) -> Node | None:
    """The class that a receiver such as ``httpx.Client().get()`` is an instance of."""
    head, bracket, rest = receiver.partition("(")
    steps = _STEP.findall(bracket + rest)
    if not bracket or "".join(_spelled(step) for step in steps) != bracket + rest:
        return None
    target = _exactly(index, path, scope, head)
    holds: Node | None = None  # the class, once something has been called
    for in_with, attribute in steps:
        if target is None:
            return None
        if attribute:
            member = _find_member(index, holds, attribute, True, _MAX_HOPS) if holds else None
            target, holds = (member[0] if member is not None else None), None
        elif holds is None:
            holds = _result(index, target, bool(in_with))
            if holds is None:
                return None
        else:
            return None  # the result of a call, called again
    return holds


def _spelled(step: tuple[str, str]) -> str:
    in_with, attribute = step
    return f".{attribute}" if attribute else f"({in_with})"


def _exactly(index: _Index, path: str, scope: str | None, name: str) -> Node | None:
    """What ``name`` refers to, only if that is certain and is the whole of the name.

    Ordinary resolution settles for ``Config`` when asked for ``Config.load``
    and nothing is called ``load``, and guesses by name. Either would turn one
    uncertain step into a confident-looking chain.
    """
    found = _resolve_reference(index, path, Reference(name, ReferenceKind.CALL, 0, scope))
    if found is None or found[1] == "name":
        return None
    target = found[0]
    # A single name is found whole or not at all; an alias may rename it.
    whole = "." not in name or target[1].rpartition(".")[2] == name.rpartition(".")[2]
    return target if whole else None


def _result(index: _Index, target: Node, in_with: bool) -> Node | None:
    """The class of what calling ``target`` gives: the class itself, or what a function declares."""
    symbol = index.symbols.get(target[0], {}).get(target[1])
    if symbol is None or symbol.kind is SymbolKind.VARIABLE:
        return None
    if symbol.kind is not SymbolKind.CLASS:
        return _declared_class(index, target, in_with)
    if in_with:
        # `with Thing() as x` binds what `__enter__` returns: by convention the
        # object itself, unless the method declares another class.
        for name in ("__enter__", "__aenter__"):
            enter = _find_member(index, target, name, True, _MAX_HOPS)
            declared = _declared_class(index, enter[0], False) if enter is not None else None
            if declared is not None:
                return declared
    return target


def _declared_class(index: _Index, function: Node, in_with: bool) -> Node | None:
    """The class a function's return annotation names, if it names exactly one."""
    symbol = index.symbols.get(function[0], {}).get(function[1])
    if symbol is None or symbol.kind in (SymbolKind.CLASS, SymbolKind.VARIABLE):
        return None
    _, arrow, annotation = symbol.signature.rpartition("->")
    name = _plain_type(annotation, in_with) if arrow else None
    target = _exactly(index, function[0], function[1], name) if name else None
    if target is None:
        return None
    found = index.symbols.get(target[0], {}).get(target[1])
    return target if found is not None and found.kind is SymbolKind.CLASS else None


def _plain_type(annotation: str, in_with: bool) -> str | None:
    """The one class name in an annotation, or None if it does not name exactly one.

    ``Response``, ``"Response"``, ``Optional[Response]`` and ``Response | None``
    all name ``Response``. For a function used in a ``with``, so does
    ``Iterator[Response]``: that is how a generator-based context manager
    says what it yields.
    """
    text = annotation.strip().strip("\"'").strip()
    sides = [side.strip() for side in text.split("|")]
    if len(sides) == 2 and "None" in sides:
        text = sides[0] if sides[1] == "None" else sides[1]
    generic = _GENERIC.fullmatch(text)
    if generic is not None:
        wrapper, inside = generic.groups()
        if wrapper == "Optional":
            return _plain_type(inside, in_with)
        if in_with and wrapper in _YIELDING:
            return _plain_type(_first_argument(inside), False)
        return None
    return text if _DOTTED.fullmatch(text) else None


def _first_argument(arguments: str) -> str:
    """``Response`` out of ``Response, None, None``, minding nested brackets."""
    depth = 0
    for position, character in enumerate(arguments):
        depth += character == "["
        depth -= character == "]"
        if character == "," and depth == 0:
            return arguments[:position]
    return arguments


def _defined_around(index: _Index, path: str, name: str, scope: str | None) -> str | None:
    """Qualname of a function or class called ``name`` defined where ``scope`` can see it.

    That is inside ``scope`` itself or inside a function around it. A class on
    the way out is skipped: the body of a method does not see the names of its
    class. The top level of the file is not looked at here.
    """
    symbols = index.symbols.get(path, {})
    current, innermost = scope, True
    while current:
        owner = symbols.get(current)
        through_class = owner is not None and owner.kind is SymbolKind.CLASS and not innermost
        found = symbols.get(f"{current}.{name}")
        if not through_class and found is not None and found.kind is not SymbolKind.VARIABLE:
            return f"{current}.{name}"
        current, innermost = current.rpartition(".")[0], False
    return None


def _guess_by_name(index: _Index, name: str) -> tuple[Node, str] | None:
    candidates = index.by_name.get(name, [])
    return (candidates[0], "name") if len(candidates) == 1 else None


def _enclosing_class(index: _Index, path: str, scope: str | None) -> str | None:
    while scope:
        symbol = index.symbols[path].get(scope)
        if symbol is not None and symbol.kind is SymbolKind.CLASS:
            return scope
        scope = scope.rpartition(".")[0]
    return None


def _find_member(
    index: _Index, owner: Node, name: str, include_own: bool, hops: int
) -> tuple[Node, str] | None:
    """``name`` on a class or, failing that, on its bases."""
    path, qualname = owner
    if include_own and index.has(path, f"{qualname}.{name}"):
        return (path, f"{qualname}.{name}"), "self"
    if hops == 0:
        return None
    for base in _base_classes(index, owner):
        found = _find_member(index, base, name, True, hops - 1)
        if found is not None:
            return found[0], "inherited"
    return None


def _base_classes(index: _Index, owner: Node) -> list[Node]:
    """The base classes of a class that are defined in the repository."""
    path, qualname = owner
    symbol = index.symbols.get(path, {}).get(qualname)
    bases = []
    for base in symbol.bases if symbol is not None else ():
        resolved = _resolve_reference(
            index,
            path,
            Reference(
                base.split("[")[0], ReferenceKind.INHERIT, 0, qualname.rpartition(".")[0] or None
            ),
        )
        if resolved is None:
            continue
        found = index.symbols.get(resolved[0][0], {}).get(resolved[0][1])
        if found is not None and found.kind is SymbolKind.CLASS:
            bases.append(resolved[0])
    return bases


def _lineage(index: _Index, owner: Node, hops: int) -> list[Node]:
    """A class and, after it, its bases and theirs: where an attribute is looked for, in order."""
    found = [owner]
    for base in _base_classes(index, owner) if hops else ():
        found += [node for node in _lineage(index, base, hops - 1) if node not in found]
    return found


def _binding(
    index: _Index, path: str, name: str, scope: str | None
) -> tuple[str, str | None] | None:
    """What ``name`` was imported as in ``path``: a module, or a name inside a module.

    An import inside a function only binds the name in that function, so the
    innermost import visible from ``scope`` wins.
    """
    best: Import | None = None
    for item in index.imports.get(path, ()):
        if item.bound_name != name:
            continue
        visible = item.scope is None or (
            scope is not None and (scope == item.scope or scope.startswith(item.scope + "."))
        )
        if visible and (best is None or len(item.scope or "") >= len(best.scope or "")):
            best = item
    if best is None:
        return None
    module = _absolute_module(path, best)
    if best.name is None:
        # `import a.b` binds `a`; `import a.b as c` binds `c` to `a.b`.
        return (module if best.alias else module.partition(".")[0]), None
    return module, best.name


def _absolute_module(path: str, item: Import) -> str:
    if item.level == 0:
        return item.module
    package = module_of(path).split(".")
    if not path.endswith("__init__.py"):
        package = package[:-1]
    package = package[: len(package) - (item.level - 1)]
    return ".".join([*package, *([item.module] if item.module else [])])


def _follow(index: _Index, bound: tuple[str, str | None], rest: Sequence[str]) -> Node | None:
    """Walk ``rest`` from an imported module or name down to a definition."""
    module, name = bound
    names = [*([name] if name else []), *rest]
    hops = _MAX_HOPS
    while names and hops:
        hops -= 1
        submodule = f"{module}.{names[0]}"
        if submodule in index.modules:
            module, names = submodule, names[1:]
            continue
        path = index.modules.get(module)
        if path is None:
            return None  # outside the repository: the standard library or a dependency
        qualname = ".".join(names)
        while qualname and not index.has(path, qualname):
            qualname = qualname.rpartition(".")[0]
        if qualname:
            return path, qualname
        # Not defined there; it may be re-exported from somewhere else.
        again = _binding(index, path, names[0], None) or _star_binding(
            index, path, names[0], _MAX_HOPS
        )
        if again is None:
            return None
        module, names = again[0], [*([again[1]] if again[1] else []), *names[1:]]
    return None


def _star_binding(index: _Index, path: str, name: str, hops: int) -> tuple[str, str | None] | None:
    """Where ``name`` comes from if ``path`` got it through ``from module import *``.

    Packages often build their public interface this way (``httpx/__init__.py``
    does), so without it nothing written as ``package.name`` would resolve.
    """
    if hops == 0:
        return None
    for item in index.imports.get(path, ()):
        if not item.is_star or item.scope is not None:
            continue
        module = _absolute_module(path, item)
        source = index.modules.get(module)
        if source is None:
            continue
        if index.has(source, name):
            return module, name
        found = _binding(index, source, name, None) or _star_binding(index, source, name, hops - 1)
        if found is not None:
            return found
    return None


# One call on a chain: who makes it, and on which line of its file.
Step = tuple[Node, int]


def call_chains(
    calls: Mapping[Node, Sequence[tuple[Node, int]]], start: Node, end: Node, longest: int
) -> list[list[Step]]:
    """Every shortest chain of calls that leads from ``start`` to ``end``.

    ``calls`` maps a definition to what it calls and where. A chain is the
    list of its steps, ``start`` first; ``end`` itself is not a step, since it
    makes no call on the chain. Chains of more than ``longest`` calls are not
    looked for: past a few steps nearly everything reaches nearly everything.
    """
    if start == end:
        return []
    # Breadth first, remembering every way into a definition at its first depth.
    reached: dict[Node, list[Step]] = {start: []}
    frontier = [start]
    for _ in range(longest):
        entered: dict[Node, list[Step]] = {}
        for caller in frontier:
            for callee, line in calls.get(caller, ()):
                if callee not in reached:
                    entered.setdefault(callee, []).append((caller, line))
        if not entered:
            return []
        reached.update(entered)
        if end in entered:
            break
        frontier = sorted(entered)
    else:
        return []

    def chains_to(node: Node) -> list[list[Step]]:
        if node == start:
            return [[]]
        return [[*chain, step] for step in reached[node] for chain in chains_to(step[0])]

    return sorted(chains_to(end))


def dependents(edges: Iterable[Edge], targets: Iterable[Node], depth: int = 3) -> list[Dependent]:
    """Everything that would be affected by a change to ``targets``, nearest first.

    Follows edges backwards: who uses the targets, who uses those, and so on.
    """
    incoming: Mapping[Node, list[Edge]] = defaultdict(list)
    for edge in edges:
        incoming[edge.target].append(edge)

    strength = {name: rank for rank, name in enumerate(_CONFIDENCE_ORDER)}
    start = set(targets)
    seen: dict[Node, Dependent] = {}
    queue: deque[tuple[Node, int, str]] = deque((node, 0, _CONFIDENCE_ORDER[0]) for node in start)
    while queue:
        node, distance, confidence = queue.popleft()
        if distance == depth:
            continue
        for edge in incoming.get(node, ()):
            weakest = max(confidence, edge.confidence, key=lambda name: strength[name])
            if edge.source in start or edge.source in seen:
                continue
            seen[edge.source] = Dependent(edge.source, distance + 1, weakest, node, edge.line)
            queue.append((edge.source, distance + 1, weakest))
    return sorted(
        seen.values(), key=lambda item: (item.depth, strength[item.confidence], item.node)
    )


_CONFIDENCE_ORDER = ("local", "import", "self", "inherited", "typed", "name")
