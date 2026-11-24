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
                 annotation, the call that created it or an ``isinstance`` test
                 says which class that is. Where it may hold one of several
                 classes, the call counts only if all of those that have the
                 method lead to the same one
- ``name``       a guess: the only definition in the repository with that name

Anything else is left unresolved rather than guessed.

A module is imported by a name that need not be its path: ``src/pkg/core.py`` is
``pkg.core``. And a name may only stand for another definition
(``call = _maker.call``): a use of it is a use of what it stands for.
"""

from __future__ import annotations

import io
import re
from collections import defaultdict, deque
from collections.abc import Collection, Iterable, Mapping, Sequence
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
# Directories that hold what is imported, by the packaging conventions of Python.
_SOURCE_DIRECTORIES = ("src", "lib")
# What lies under these is not what the rest of the repository imports, even under a `src`.
_APART = frozenset({"docs", "doc", "example", "examples", "vendor", "vendored", "third_party"})
# `name = some.definition`, as the first line of a variable records it.
_ALIAS = re.compile(r"[A-Za-z_]\w*\s*(?::[^=]+)?=\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*(?:#.*)?")
# `name = Something(...)`: an instance, if `Something` turns out to be a class.
_MADE = re.compile(r"[A-Za-z_]\w*\s*(?::[^=]+)?=\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\(")
_NOT_NAMES = frozenset({"None", "True", "False"})
# `items.append(x)` on something unknown is nearly always the list method, even if the
# repository happens to define one `append`. Such a name is no basis for a guess.
_CONTAINERS = (str, bytes, bytearray, list, tuple, dict, set, frozenset, int, float, memoryview)
_BUILTIN_METHODS = frozenset(
    name for kind in _CONTAINERS for name in dir(kind) if not name.startswith("__")
) | (
    # `close` and `flush` are also what plenty of a project's own classes define.
    frozenset(name for name in dir(io.IOBase) if not name.startswith("_")) - {"close", "flush"}
)
# The steps of a receiver after its first name: `()`, `(with)`, `.attribute` or `[2]`.
_STEP = re.compile(r"\((with)?\)|\.([A-Za-z_][A-Za-z0-9_]*)|\[(\d+)\]")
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


def import_root(path: str, packages: Collection[str]) -> tuple[str, bool] | None:
    """The directory ``path`` is imported from, if that is not the top of the repository.

    Returns it with whether the whole repository can import from it. A
    directory called ``src`` or ``lib`` that is not itself a package is there to
    be imported from, as the tests of a project next to it do. Any other is the
    parent of a top-level package: only the code under it is known to have it
    on its path, or an example called ``flask`` would stand for the real one.
    """
    folders = [str(folder) for folder in reversed(PurePosixPath(path).parents)][1:]
    for name in _SOURCE_DIRECTORIES:
        named = [folder for folder in folders if _last(folder) == name and folder not in packages]
        if named:
            root = named[-1] if name == "src" else named[0]
            apart = is_test_path(f"{root}/module.py") or not _APART.isdisjoint(root.split("/"))
            return root, not apart
    if not folders or folders[-1] not in packages:
        return None
    position = len(folders) - 1
    while position >= 0 and folders[position] in packages:
        position -= 1
    return (folders[position], False) if position >= 0 else None


def _last(folder: str) -> str:
    return folder.rpartition("/")[2]


def _preferred(current: str | None, other: str) -> str:
    """Of two files for one module, the one Python runs: a package, then a module, not a stub."""
    if current is None:
        return other

    def rank(path: str) -> tuple[bool, bool, str]:
        return not path.endswith(".pyi"), path.endswith(("/__init__.py", "/__init__.pyi")), path

    return max(current, other, key=rank)


@dataclass(slots=True)
class _Index:
    modules: dict[str, str] = field(default_factory=dict)  # module name -> path
    # module name, as imported from a directory other than the top -> that directory ->
    # whether the whole repository can import from it, and the path
    imported: dict[str, dict[str, tuple[bool, str]]] = field(default_factory=dict)
    symbols: dict[str, dict[str, Symbol]] = field(
        default_factory=dict
    )  # path -> qualname -> symbol
    imports: dict[str, Sequence[Import]] = field(default_factory=dict)
    by_name: dict[str, list[Node]] = field(default_factory=lambda: defaultdict(list))
    # class -> attribute name -> what it holds, written like a receiver
    attributes: dict[Node, dict[str, str]] = field(default_factory=dict)
    # (class, attribute) -> the classes it holds: worked out, being worked out,
    # and those among the latter that turned out to be said in terms of themselves
    held: dict[tuple[Node, str], list[Node] | None] = field(default_factory=dict)
    holding: dict[tuple[Node, str], list[Node]] = field(default_factory=dict)
    circular: set[tuple[Node, str]] = field(default_factory=set)

    def has(self, path: str, qualname: str) -> bool:
        return qualname in self.symbols.get(path, {})

    def module(self, name: str, importer: str) -> str | None:
        """The file that ``import name`` reaches from ``importer``; None if none, or unclear.

        What is next to the importer comes first, then the top of the
        repository, then a source directory, if only one has that module.
        """
        roots = self.imported.get(name, {})
        around = [root for root in roots if importer.startswith(f"{root}/")]
        if around:
            return roots[max(around, key=len)][1]
        if name in self.modules:
            return self.modules[name]
        shared = {path for everywhere, path in roots.values() if everywhere}
        return shared.pop() if len(shared) == 1 else None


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
    packages = {
        str(PurePosixPath(facts.path).parent)
        for facts in files
        if PurePosixPath(facts.path).name in ("__init__.py", "__init__.pyi")
    }
    for facts in files:
        name = module_of(facts.path)
        index.modules[name] = _preferred(index.modules.get(name), facts.path)
        found_root = import_root(facts.path, packages)
        if found_root is not None:
            root, everywhere = found_root
            short = module_of(facts.path[len(root) + 1 :])
            roots = index.imported.setdefault(short, {})
            current = roots[root][1] if root in roots else None
            roots[root] = (everywhere, _preferred(current, facts.path))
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
    """What a name refers to, and how sure that is; for an alias, what it stands for."""
    found = _resolve_name(index, path, reference)
    return (_unaliased(index, found[0]), found[1]) if found is not None else None


def _unaliased(index: _Index, target: Node) -> Node:
    """The definition a variable only stands for; anything else as it is."""
    current = target
    seen = {target}
    for _ in range(_MAX_HOPS):
        symbol = index.symbols.get(current[0], {}).get(current[1])
        if symbol is None:
            return target
        if symbol.kind is not SymbolKind.VARIABLE:
            return current
        following = _alias_of(index, current, symbol)
        if following is None or following in seen:
            return target
        seen.add(following)
        current = following
    return target


def _alias_of(index: _Index, node: Node, symbol: Symbol) -> Node | None:
    """The next definition a variable assigned from a name stands for, if it can be told."""
    match = _ALIAS.fullmatch(symbol.signature)
    if match is None or match.group(1) in _NOT_NAMES:
        return None
    value = match.group(1)
    path = node[0]
    scope = node[1].rpartition(".")[0] or None
    head, _, member = value.rpartition(".")
    if head:
        # `call = _maker.call`, where `_maker = Maker()`: the method of that class.
        holder = _resolve_name(index, path, Reference(head, ReferenceKind.CALL, 0, scope))
        held = index.symbols.get(holder[0][0], {}).get(holder[0][1]) if holder else None
        if holder is not None and held is not None and held.kind is SymbolKind.VARIABLE:
            made = _MADE.match(held.signature)
            if made is None:
                return None
            creator = Reference(made.group(1), ReferenceKind.CALL, 0, None)
            maker = _resolve_name(index, holder[0][0], creator)
            built = index.symbols.get(maker[0][0], {}).get(maker[0][1]) if maker else None
            if maker is None or built is None or built.kind is not SymbolKind.CLASS:
                return None
            found_member = _find_member(index, maker[0], member, True, _MAX_HOPS)
            return found_member[0] if found_member is not None else None
    found = _resolve_name(index, path, Reference(value, ReferenceKind.CALL, 0, scope))
    if found is None or found[1] == "name" or found[0] == node:
        return None
    # `Config.load` with no `load` falls back to `Config`, which is not what it stands for.
    return found[0] if found[0][1].rpartition(".")[2] == value.rpartition(".")[2] else None


def _resolve_name(index: _Index, path: str, reference: Reference) -> tuple[Node, str] | None:
    parts = reference.name.split(".")
    root, rest = parts[0], parts[1:]

    if reference.receiver is not None:
        # A local variable hides whatever else has its name, so this comes first.
        typed = _resolve_typed(index, path, reference)
        if typed is not None:
            return typed, "typed"

    if root in ("self", "cls", "super") and rest:
        owner = _enclosing_class(index, path, reference.scope)
        if owner is not None and len(rest) == 1:
            include_own = root != "super"
            found = _find_member(index, (path, owner), rest[0], include_own, _MAX_HOPS)
            if found is not None:
                return found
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
        target = _follow(index, bound, rest, path)
        return (target, "import") if target is not None else None

    if index.has(path, root):
        # `Config.load().x` names nothing; fall back to `Config.load`, then `Config`.
        return _deepest(index, path, parts), "local"

    starred = _star_binding(index, path, root, _MAX_HOPS)
    if starred is not None:
        target = _follow(index, starred, rest, path)
        return (target, "import") if target is not None else None

    # An attribute of something unknown (`response.read()`): only a unique name is worth a guess.
    return _guess_by_name(index, rest[-1]) if rest else None


def _resolve_typed(index: _Index, path: str, reference: Reference) -> Node | None:
    """The method a call lands on, given what the object it is called on holds."""
    owners = _instances(index, path, reference.scope, reference.receiver or "")
    return _member(index, owners, reference.name.rpartition(".")[2]) if owners else None


def _member(index: _Index, owners: Sequence[Node], name: str) -> Node | None:
    """The method called ``name`` of an instance of one of ``owners``.

    Those without the method cannot be what the object is at this call; the
    others have to agree on where it leads.
    """
    found = [_find_member(index, owner, name, True, _MAX_HOPS) for owner in owners]
    targets = {member[0] for member in found if member is not None}
    return targets.pop() if len(targets) == 1 else None


def _instances(index: _Index, path: str, scope: str | None, receiver: str) -> list[Node]:
    """The classes a receiver such as ``Reader()|Writer()`` may be an instance of.

    An alternative that names nothing in the repository, a builtin or a class
    of a dependency, is left out: no call on it can land here. One that cannot
    be worked out could be anything, and then nothing is claimed at all.
    """
    classes: dict[Node, None] = {}
    for alternative in receiver.split("|"):
        found = _alternative(index, path, scope, alternative)
        if found is None:
            return []
        classes.update(dict.fromkeys(found))
    return list(classes)


def _alternative(index: _Index, path: str, scope: str | None, text: str) -> list[Node] | None:
    """The classes that ``httpx.Client().get()`` or ``self.pool`` is an instance of.

    None if that cannot be worked out; nothing if it is known not to be an
    instance of anything defined in the repository.
    """
    head = _DOTTED.match(text)
    steps = _STEP.findall(text[head.end() :]) if head is not None else []
    if head is None or "".join(_spelled(step) for step in steps) != text[head.end() :]:
        return None
    names = head.group().split(".")
    held: list[Node] | None = None  # the classes it is an instance of, once something is
    target: Node | None = None  # what is about to be called
    if names[0] in ("self", "cls"):
        owner = _enclosing_class(index, path, scope)
        if owner is None:
            return None
        held = [(path, owner)]
        if names == ["cls"] and steps[:1] == [("", "", "")]:
            steps = steps[1:]  # cls(...): an instance of the class
        steps = [("", name, "") for name in names[1:]] + steps
    else:
        reference = Reference(head.group(), ReferenceKind.CALL, 0, scope)
        if _resolve_reference(index, path, reference) is None:
            return []
        target = _exactly(index, path, scope, head.group())
        if target is None:
            return None

    attribute = ""  # read off `held`, and neither called nor read further yet
    position = 0
    while position < len(steps):
        if held is not None and not held:
            return []
        in_with, name, item = steps[position]
        position += 1
        if name:
            if held is None:
                return None  # an attribute of something that was not called
            if attribute:
                held = _read(index, held, attribute)
            attribute = name
        elif item:
            return None  # an item of something other than what a call returns
        elif attribute == "__class__" and held is not None:
            attribute = ""  # x.__class__(...): another instance of the same class
        else:
            wanted: int | None = None
            if position < len(steps) and steps[position][2]:
                wanted = int(steps[position][2])
                position += 1
            if attribute and held is not None:
                target, attribute = _member(index, held, attribute), ""
            if target is None:
                return None  # no such method, or the result of a call called again
            held, target = _results(index, target, bool(in_with), wanted), None
        if held is None and target is None:
            return None
    if target is not None:
        return None  # named but not called: a class or a function, not an instance
    return _read(index, held, attribute) if attribute and held else held


def _spelled(step: tuple[str, str, str]) -> str:
    in_with, attribute, item = step
    if attribute:
        return f".{attribute}"
    return f"[{item}]" if item else f"({in_with})"


def _read(index: _Index, owners: Sequence[Node], name: str) -> list[Node] | None:
    """The classes the attribute ``name`` of an instance of one of ``owners`` holds."""
    found: dict[Node, None] = {}
    for owner in owners:
        held = _held(index, owner, name)
        if held is None:
            return None
        found.update(dict.fromkeys(held))
    return list(found)


def _held(index: _Index, owner: Node, name: str) -> list[Node] | None:
    """The classes an attribute of a class holds; None if the class does not say.

    A class may say what an attribute holds in terms of the attribute itself
    (``self.url = self.url.copy_with(...)``). So the answer is built up: what
    the other assignments say first, then what follows from that, until
    nothing is added.
    """
    key = (owner, name)
    if key in index.held:
        return index.held[key]
    if key in index.holding:
        index.circular.add(key)
        return index.holding[key]  # asked for while being worked out: what is known so far
    outermost = not index.holding
    index.holding[key] = []
    try:
        found = _held_now(index, owner, name)
        for _ in range(_MAX_HOPS):
            settled = key not in index.circular or set(found or ()) == set(index.holding[key])
            if found is None or settled:
                break
            index.holding[key] = found
            found = _held_now(index, owner, name)
        else:
            found = None  # still growing: not something to state as a fact
    finally:
        del index.holding[key]
        index.circular.discard(key)
    if outermost:
        index.held[key] = found
    return found


def _held_now(index: _Index, owner: Node, name: str) -> list[Node] | None:
    member = _find_member(index, owner, name, True, _MAX_HOPS)
    symbol = index.symbols[member[0][0]][member[0][1]] if member is not None else None
    if symbol is not None and any(
        decorator.partition("(")[0].endswith("property") for decorator in symbol.decorators
    ):
        return _annotation_classes(index, member[0], False, None) if member is not None else None
    for holder in _lineage(index, owner, _MAX_HOPS):
        holds = index.attributes.get(holder, {}).get(name)
        if holds is None:
            continue
        found: dict[Node, None] = {}
        for alternative in holds.split("|"):
            # Names in it are those of the class's own file; `self` is the class.
            classes = _alternative(index, holder[0], holder[1], alternative)
            if classes is None:
                return None
            found.update(dict.fromkeys(classes))
        return list(found)
    return None


def _exactly(index: _Index, path: str, scope: str | None, name: str) -> Node | None:
    """What ``name`` refers to, only if that is certain and is the whole of the name.

    Ordinary resolution settles for ``Config`` when asked for ``Config.load``
    and nothing is called ``load``, and guesses by name. Either would turn one
    uncertain step into a confident-looking chain.
    """
    found = _resolve_name(index, path, Reference(name, ReferenceKind.CALL, 0, scope))
    if found is None or found[1] == "name":
        return None
    target = found[0]
    # A single name is found whole or not at all; an alias may rename it.
    whole = "." not in name or target[1].rpartition(".")[2] == name.rpartition(".")[2]
    return _unaliased(index, target) if whole else None


def _results(index: _Index, target: Node, in_with: bool, item: int | None) -> list[Node] | None:
    """The classes of what calling ``target`` gives: the class itself, or what a function declares.

    With ``item``, the classes of that item of the tuple it returns.
    """
    symbol = index.symbols.get(target[0], {}).get(target[1])
    if symbol is None or symbol.kind is SymbolKind.VARIABLE:
        return None
    if symbol.kind is not SymbolKind.CLASS:
        return _annotation_classes(index, target, in_with, item)
    if item is not None:
        return None
    if in_with:
        # `with Thing() as x` binds what `__enter__` returns: by convention the
        # object itself, unless the method declares another class.
        for name in ("__enter__", "__aenter__"):
            enter = _find_member(index, target, name, True, _MAX_HOPS)
            declared = _annotation_classes(index, enter[0], False, None) if enter else None
            if declared:
                return declared
    return [target]


def _annotation_classes(
    index: _Index, function: Node, in_with: bool, item: int | None
) -> list[Node] | None:
    """The classes a function's return annotation names; None if it does not name classes.

    A class that is not defined in the repository is left out: nothing called
    on an instance of it can land here.
    """
    symbol = index.symbols.get(function[0], {}).get(function[1])
    if symbol is None or symbol.kind in (SymbolKind.CLASS, SymbolKind.VARIABLE):
        return None
    _, arrow, annotation = symbol.signature.rpartition("->")
    names = _type_names(annotation, in_with, item) if arrow else None
    if names is None:
        return None
    found: dict[Node, None] = {}
    for name in names:
        reference = Reference(name, ReferenceKind.CALL, 0, function[1])
        if _resolve_reference(index, function[0], reference) is None:
            continue
        target = _exactly(index, function[0], function[1], name)
        named = index.symbols.get(target[0], {}).get(target[1]) if target is not None else None
        if target is None or named is None or named.kind is not SymbolKind.CLASS:
            return None  # an alias or a type variable: it could mean anything
        found[target] = None
    return list(found)


def _type_names(annotation: str, in_with: bool, item: int | None) -> list[str] | None:
    """The classes an annotation says a value is an instance of; None if it says anything else.

    ``Response``, ``"Response"``, ``Optional[Response]`` and ``Response | None``
    name ``Response``; ``A | B`` and ``Union[A, B]`` name both. For a function
    used in a ``with``, so does ``Iterator[Response]``: that is how a
    generator-based context manager says what it yields. With ``item``, the
    annotation has to be a tuple, and that item of it is what is read.
    """
    text = annotation.strip().strip("\"'").strip()
    names: list[str] = []
    for side in _split(text, "|"):
        if side == "None":
            continue
        generic = _GENERIC.fullmatch(side)
        if generic is None:
            if item is not None or not _DOTTED.fullmatch(side):
                return None
            names.append(side)
            continue
        wrapper, inside = generic.groups()
        arguments = _split(inside, ",")
        inner: list[tuple[str, bool]]
        if item is not None:
            if wrapper not in ("tuple", "Tuple"):
                return None
            if len(arguments) == 2 and arguments[1] == "...":
                arguments = [arguments[0]] * (item + 1)  # tuple[T, ...]: every item is a T
            if item >= len(arguments):
                return None
            inner = [(arguments[item], False)]
        elif wrapper in ("Optional", "Union"):
            inner = [(argument, in_with) for argument in arguments]
        elif in_with and wrapper in _YIELDING:
            inner = [(arguments[0], False)]
        else:
            return None  # list[T], dict[K, V], Callable[...]: not an instance of T
        for argument, yielded in inner:
            found = _type_names(argument, yielded, None)
            if found is None:
                return None
            names += found
    return names


def _split(text: str, separator: str) -> list[str]:
    """``text`` cut at each ``separator`` that is not inside brackets."""
    parts, depth, start = [], 0, 0
    for position, character in enumerate(text):
        depth += character in "[("
        depth -= character in "])"
        if character == separator and depth == 0:
            parts.append(text[start:position].strip())
            start = position + 1
    return [*parts, text[start:].strip()]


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


def _deepest(index: _Index, path: str, names: Sequence[str]) -> Node:
    """The longest run of ``names`` defined in ``path``, whose first name is defined there.

    Where it stops at a class, the next name may be a method the class inherits.
    """
    length = len(names)
    while not index.has(path, ".".join(names[:length])):
        length -= 1
    qualname = ".".join(names[:length])
    symbol = index.symbols[path][qualname]
    if length < len(names) and symbol.kind is SymbolKind.CLASS:
        inherited = _find_member(index, (path, qualname), names[length], False, _MAX_HOPS)
        if inherited is not None:
            return inherited[0]
    return path, qualname


def _guess_by_name(index: _Index, name: str) -> tuple[Node, str] | None:
    if name in _BUILTIN_METHODS:
        return None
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


def _follow(
    index: _Index, bound: tuple[str, str | None], rest: Sequence[str], importer: str
) -> Node | None:
    """Walk ``rest`` from a module or name imported in ``importer`` down to a definition."""
    module, name = bound
    names = [*([name] if name else []), *rest]
    hops = _MAX_HOPS
    while names and hops:
        hops -= 1
        submodule = f"{module}.{names[0]}"
        if index.module(submodule, importer) is not None:
            module, names = submodule, names[1:]
            continue
        path = index.module(module, importer)
        if path is None:
            return None  # outside the repository: the standard library or a dependency
        if index.has(path, names[0]):
            return _deepest(index, path, names)
        # Not defined there; it may be re-exported from somewhere else.
        again = _binding(index, path, names[0], None) or _star_binding(
            index, path, names[0], _MAX_HOPS
        )
        if again is None:
            return None
        module, names = again[0], [*([again[1]] if again[1] else []), *names[1:]]
        importer = path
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
        source = index.module(module, path)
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
