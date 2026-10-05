"""The reference graph of a snapshot: which definition uses which.

File analysis records names as written (``self.send``, ``httpx.get``). This
module decides what each name refers to, which needs every file of the
snapshot at once: an import in one file points at a definition in another.

Python is dynamic, so resolution is honest about how sure it is. Every edge
carries a confidence:

- ``local``      a definition at the top level of the same file
- ``import``     reached through the file's imports, following re-exports
- ``self``       ``self.method`` where the enclosing class defines ``method``
- ``inherited``  found on a base class of the enclosing class
- ``name``       a guess: the only definition in the repository with that name

Anything else is left unresolved rather than guessed.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from codesearch.domain import Import, Reference, ReferenceKind, Symbol, SymbolKind
from codesearch.languages import is_test_path

_MAX_HOPS = 6  # re-export chains and class hierarchies longer than this are not followed
MODULE_SCOPE = "<module>"

Node = tuple[str, str]  # (path, qualname)


@dataclass(frozen=True, slots=True)
class FileFacts:
    """What one file contributes to the graph."""

    path: str
    symbols: Sequence[Symbol]
    imports: Sequence[Import]
    references: Sequence[Reference]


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

    return [
        (facts.path, reference, _resolve_reference(index, facts.path, reference))
        for facts in files
        for reference in facts.references
    ]


def _resolve_reference(index: _Index, path: str, reference: Reference) -> tuple[Node, str] | None:
    parts = reference.name.split(".")
    root, rest = parts[0], parts[1:]

    if root in ("self", "cls", "super") and rest:
        owner = _enclosing_class(index, path, reference.scope)
        if owner is not None and len(rest) == 1:
            include_own = root != "super"
            found = _find_member(index, (path, owner), rest[0], include_own, _MAX_HOPS)
            if found is not None:
                return found
        return _guess_by_name(index, rest[-1])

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
    for base in index.symbols[path][qualname].bases:
        resolved = _resolve_reference(
            index,
            path,
            Reference(
                base.split("[")[0], ReferenceKind.INHERIT, 0, qualname.rpartition(".")[0] or None
            ),
        )
        if resolved is None:
            continue
        base_node = resolved[0]
        symbol = index.symbols.get(base_node[0], {}).get(base_node[1])
        if symbol is None or symbol.kind is not SymbolKind.CLASS:
            continue
        found = _find_member(index, base_node, name, True, hops - 1)
        if found is not None:
            return found[0], "inherited"
    return None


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


_CONFIDENCE_ORDER = ("local", "import", "self", "inherited", "name")
