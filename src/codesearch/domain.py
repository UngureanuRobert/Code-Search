"""Core value objects.

Pure data: no I/O and no third-party imports, so every other layer can depend
on this module without pulling anything in.

Everything here describes a single file and is independent of where that file
lives in a repository. Qualified names are file-local (``Class.method``), and
relative imports are kept as written. That is what lets a file's analysis be
cached by the hash of its content and reused when the file is moved.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True, slots=True, order=True)
class Span:
    """A contiguous region of a source file.

    Bytes are 0-based and half-open ``[start_byte, end_byte)``.
    Lines are 1-based and inclusive, which is how editors and citations count.
    """

    start_byte: int
    end_byte: int
    start_line: int
    end_line: int

    @property
    def line_count(self) -> int:
        return self.end_line - self.start_line + 1

    def contains(self, other: Span) -> bool:
        return self.start_byte <= other.start_byte and other.end_byte <= self.end_byte


class SymbolKind(StrEnum):
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    VARIABLE = "variable"


@dataclass(frozen=True, slots=True)
class Symbol:
    """A named definition.

    ``qualname`` is not guaranteed unique within a file: ``@overload`` variants,
    property setters and conditional redefinitions legitimately share one. The
    pair ``(qualname, span)`` is unique.
    """

    name: str
    qualname: str
    kind: SymbolKind
    span: Span
    signature: str
    docstring: str | None = None
    parent: str | None = None
    decorators: tuple[str, ...] = ()
    bases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Import:
    """One name brought into scope by an import statement.

    ========================  ========  =====  =====  =====
    source                    module    name   alias  level
    ========================  ========  =====  =====  =====
    ``import a.b``            ``a.b``   None   None   0
    ``import a.b as c``       ``a.b``   None   ``c``  0
    ``from a.b import c``     ``a.b``   ``c``  None   0
    ``from . import x``       ``""``    ``x``  None   1
    ``from ..p import *``     ``p``     ``*``  None   2
    ========================  ========  =====  =====  =====

    ``scope`` is the qualname of the enclosing definition, or None at module
    level. Function-level imports are common (lazy imports, cycle breaking) and
    bind the name only inside that function.
    """

    module: str
    name: str | None
    alias: str | None
    level: int
    line: int
    scope: str | None = None

    @property
    def is_star(self) -> bool:
        return self.name == "*"

    @property
    def bound_name(self) -> str | None:
        """The identifier this import binds, or None for a star import."""
        if self.is_star:
            return None
        if self.alias is not None:
            return self.alias
        if self.name is not None:
            return self.name
        # `import a.b.c` binds only the top-level package `a`.
        return self.module.partition(".")[0]


class ReferenceKind(StrEnum):
    CALL = "call"
    INHERIT = "inherit"
    DECORATE = "decorate"


@dataclass(frozen=True, slots=True)
class Reference:
    """A use of a name, exactly as written: ``self.send``, ``httpx.get``, ``Base``.

    Nothing is resolved here. What the name refers to depends on other files,
    so that is worked out later, for a whole snapshot (see ``codesearch.graph``).
    ``scope`` is the qualname of the definition the use appears in, or None
    at module level.

    ``receiver`` is set for a method call where the code around it says what
    the object it is called on holds, and describes that object, again as
    written. For ``x.method()`` at a given place in a function:

    - ``Request()``             ``x`` is a parameter or variable annotated ``Request``,
                                or the call comes after ``assert isinstance(x, Request)``
    - ``httpx.Client()``        ``x = httpx.Client(...)``
    - ``httpx.Client(with)``    ``with httpx.Client(...) as x:``
    - ``httpx.Client().get()``  ``x = client.get(...)``, with ``client`` as above
    - ``encode()[1]``           ``headers, x = encode(...)``
    - ``Reader()|Writer()``     annotated ``Reader | Writer``, or assigned one of the
                                two on different branches

    For ``request.url.join()`` it is ``Request().url``, and for
    ``self.stream.close()`` it is ``self.stream``: an attribute of what comes
    before it, unless something nearer the call says what the attribute holds.
    """

    name: str
    kind: ReferenceKind
    line: int
    scope: str | None = None
    receiver: str | None = None


class ChunkKind(StrEnum):
    DEFINITION = "definition"
    """Exactly one complete class or function, plus any comment directly above it."""

    PART = "part"
    """A slice of a definition that was too large to keep in one chunk."""

    MODULE = "module"
    """Top-level code outside any definition: imports, constants, script bodies."""

    TEXT = "text"
    """Produced by the line-based fallback for files without a grammar."""

    SECTION = "section"
    """A section of a document, from one heading to the next."""


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrieval unit: a run of whole lines.

    ``symbol`` is the qualname of the definition this chunk is (DEFINITION) or
    belongs to (PART). For a SECTION it is the trail of headings leading to
    it (``Advanced > Timeouts``). It is None for MODULE and TEXT chunks.
    """

    span: Span
    kind: ChunkKind
    text: str
    symbol: str | None = None


@dataclass(frozen=True, slots=True)
class Attribute:
    """What an attribute of a class holds, as far as the class itself says.

    ``holds`` is written like the receiver of a reference: ``Headers()`` for
    ``self.headers = Headers(...)`` or ``headers: Headers``, ``self.pool`` for
    ``self.same = self.pool``. When the methods of the class assign different
    things, all of them are listed, separated by ``|``. Like a reference it is
    only a description; which classes it names is worked out for a whole
    snapshot.
    """

    owner: str
    """Qualname of the class."""
    name: str
    holds: str


@dataclass(frozen=True, slots=True)
class FileAnalysis:
    """Everything derived from one file's bytes."""

    language: str
    symbols: tuple[Symbol, ...]
    imports: tuple[Import, ...]
    chunks: tuple[Chunk, ...]
    has_syntax_errors: bool = False
    references: tuple[Reference, ...] = ()
    attributes: tuple[Attribute, ...] = ()
