"""Splitting a file into retrieval units.

Two strategies live here. ``chunk_tree`` cuts along the syntax tree so that a
chunk is a whole function or class wherever possible. ``chunk_lines`` fills
fixed-size windows and ignores structure; it handles files without a grammar
and is the baseline the tree-based strategy is measured against.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import ceil

from tree_sitter import Node

from codesearch.domain import Chunk, ChunkKind, Symbol, SymbolKind
from codesearch.text import LineIndex

# Byte range of a definition node; identifies it without holding on to the tree.
_Key = tuple[int, int]

# Long chains such as `a + b + c + ...` nest one level per operator. Past this
# depth the remaining text is cut by lines instead of risking the recursion limit.
_MAX_DEPTH = 150


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    max_weight: int = 1500
    """Upper bound on a chunk's non-whitespace bytes (see ``LineIndex.weight``).

    Only a single line heavier than this can exceed it, because chunks are
    never cut in the middle of a line.
    """


DEFAULT_CHUNKING = ChunkingConfig()


def chunk_tree(
    root: Node,
    lines: LineIndex,
    symbols: Iterable[Symbol],
    comment_types: frozenset[str],
    config: ChunkingConfig = DEFAULT_CHUNKING,
) -> list[Chunk]:
    """Chunk a parsed file along its syntax tree.

    The rules:

    1. A class or function that fits the budget is one chunk on its own,
       unless a definition enclosing it also fits, in which case the outer one
       wins. It is never merged with a neighbour, so its embedding describes
       one thing.
    2. A definition that does not fit is split at the boundaries of its
       children, recursively. Its parts are packed into chunks of similar
       size and never mixed with code outside the definition.
    3. Everything else (imports, constants, script code) is packed with the
       code next to it.
    4. Comment lines directly above a definition travel with it.

    Chunks are whole lines, in file order, and never overlap. Every non-blank
    line of the file ends up in exactly one chunk.
    """
    return _TreeChunker(lines, symbols, comment_types, config).run(root)


def chunk_lines(lines: LineIndex, config: ChunkingConfig = DEFAULT_CHUNKING) -> list[Chunk]:
    """Chunk by filling fixed-size windows of lines, ignoring structure."""
    return [
        _chunk(lines, start, end, ChunkKind.TEXT, None)
        for start, end in _windows(lines, 1, lines.line_count, config.max_weight)
    ]


_HEADING = re.compile(r"^(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^[ \t]{0,3}(```|~~~)")


def chunk_markdown(lines: LineIndex, config: ChunkingConfig = DEFAULT_CHUNKING) -> list[Chunk]:
    """Chunk a Markdown document at its headings.

    A chunk is one section: a heading and the text under it, up to the next
    heading of any level. Its ``symbol`` is the trail of headings above it,
    which tells a reader (and the search index) what the section is about even
    when its own heading is as terse as "Usage".

    A heading with nothing under it joins the section that follows, so a page
    title does not end up alone. A section over the budget is cut by lines.
    """
    sections: list[tuple[int, str | None]] = []
    trail: list[tuple[int, str]] = []
    in_fence = False
    for number in range(1, lines.line_count + 1):
        line = lines.text(number, number).rstrip("\r\n")
        if _FENCE.match(line):
            in_fence = not in_fence  # a `# comment` inside a code block is not a heading
        match = None if in_fence else _HEADING.match(line)
        if match is None:
            if not sections and line.strip():
                sections.append((number, None))  # text before the first heading
            continue
        level = len(match.group(1))
        while trail and trail[-1][0] >= level:
            trail.pop()
        trail.append((level, match.group(2)))
        sections.append((number, " > ".join(title for _, title in trail)))

    chunks: list[Chunk] = []
    carried: int | None = None
    for position, (start, title) in enumerate(sections):
        is_last = position + 1 == len(sections)
        end = lines.line_count if is_last else sections[position + 1][0] - 1
        begin = start if carried is None else carried
        bare_heading = title is not None and (end == start or lines.weight(start + 1, end) == 0)
        if bare_heading and not is_last:
            carried = begin
            continue
        carried = None
        chunks.extend(
            _chunk(lines, first, last, ChunkKind.SECTION, title)
            for first, last in _windows(lines, begin, end, config.max_weight)
        )
    return chunks


def _windows(lines: LineIndex, first: int, last: int, max_weight: int) -> Iterator[tuple[int, int]]:
    """Cut ``first..last`` into consecutive line ranges of at most ``max_weight``.

    Ranges start and end on non-blank lines. A single line heavier than the
    budget becomes a range by itself.
    """
    start: int | None = None
    end = first
    for line in range(first, last + 1):
        if lines.weight(line, line) == 0:
            continue
        if start is not None and lines.weight(start, line) > max_weight:
            yield start, end
            start = None
        if start is None:
            start = line
        end = line
    if start is not None:
        yield start, end


def _chunk(lines: LineIndex, start: int, end: int, kind: ChunkKind, symbol: str | None) -> Chunk:
    return Chunk(span=lines.span(start, end), kind=kind, text=lines.text(start, end), symbol=symbol)


@dataclass(slots=True)
class _Piece:
    """A run of whole lines that is still being assembled into a chunk."""

    start_line: int
    end_line: int
    owner: _Key | None = None
    """The definition these lines are, or are part of."""
    whole: bool = False
    """True when the lines are exactly the ``owner`` definition."""
    sealed: bool = False
    """True once the piece must not be merged with its neighbours."""
    comment_only: bool = False

    def absorb(self, other: _Piece) -> None:
        """Take in a piece that shares a line with this one; a line cannot be cut in two."""
        self.end_line = max(self.end_line, other.end_line)
        self.sealed = self.sealed or other.sealed
        self.comment_only = self.comment_only and other.comment_only
        if other.whole and not self.whole:
            self.owner, self.whole = other.owner, True


class _TreeChunker:
    def __init__(
        self,
        lines: LineIndex,
        symbols: Iterable[Symbol],
        comment_types: frozenset[str],
        config: ChunkingConfig,
    ) -> None:
        self._lines = lines
        self._max = config.max_weight
        self._comment_types = comment_types
        self._definitions: dict[_Key, Symbol] = {
            (symbol.span.start_byte, symbol.span.end_byte): symbol
            for symbol in symbols
            if symbol.kind is not SymbolKind.VARIABLE
        }
        self._definition_starts = sorted(start for start, _ in self._definitions)

    def run(self, root: Node) -> list[Chunk]:
        if self._lines.line_count == 0:
            return []
        pieces = self._split_children(root, 1, self._lines.line_count, owner=None, depth=0)
        return [self._to_chunk(piece) for piece in self._pack(pieces)]

    def _split(
        self,
        node: Node,
        first: int,
        last: int,
        owner: _Key | None,
        depth: int,
        leading: list[_Piece],
    ) -> list[_Piece]:
        """Split one node, whose content is on lines ``first..last``, into pieces.

        ``owner`` is the enclosing definition that is being split, if any.
        ``leading`` holds the comment lines directly above ``node`` when it is
        a definition, and is empty otherwise.
        """
        key = (node.start_byte, node.end_byte)
        # A wrapper node can span exactly the same bytes as the definition
        # inside it (a block holding a single function). `key != owner` makes
        # sure the definition is recognised once, at the outermost such node.
        is_definition = key in self._definitions and key != owner
        weight = self._lines.weight(first, last)

        if weight <= self._max:
            if is_definition:
                whole = _Piece(first, last, owner=key, whole=True, sealed=True)
                if leading and self._lines.weight(leading[0].start_line, last) <= self._max:
                    whole.start_line = leading[0].start_line
                    return [whole]
                return [*leading, whole]
            if not self._contains_definition(node) and (owner is None or weight <= self._max // 2):
                comment = node.type in self._comment_types
                return [_Piece(first, last, owner=owner, comment_only=comment)]
            # Otherwise keep going down even though the node fits:
            # - it holds definitions, and each of those gets its own chunk;
            # - or it is more than half of a definition that is being split.
            #   Kept whole, a function body that just fits would leave the
            #   `def` line stranded in a chunk of its own.

        inner = key if is_definition else owner
        if depth >= _MAX_DEPTH:
            pieces = self._fill(first, last, inner)
        else:
            pieces = self._split_children(node, first, last, inner, depth + 1)
        if is_definition:
            for comment_piece in leading:
                comment_piece.owner = key
            # Pack the parts of this definition now, then seal them so the
            # caller cannot mix them with code outside it.
            pieces = self._pack([*leading, *pieces])
            for piece in pieces:
                piece.sealed = True
        return pieces

    def _split_children(
        self, node: Node, first: int, last: int, owner: _Key | None, depth: int
    ) -> list[_Piece]:
        pieces: list[_Piece] = []
        cursor = first  # the first line not yet covered by a piece
        for child in node.children:
            if child.end_byte == child.start_byte:
                continue  # zero-width nodes come from error recovery and hold no text
            child_first = self._lines.line_of(child.start_byte)
            child_last = self._lines.line_of(child.end_byte - 1)
            # Some nodes hold text that belongs to none of their children, such
            # as the body of a string between two escape sequences. Without
            # this, those lines would silently drop out of the index.
            pieces.extend(self._fill(cursor, child_first - 1, owner))
            cursor = max(cursor, child_last + 1)

            # A node may begin or end with blank lines, most often an ERROR
            # node in a file that does not parse. Chunks never do.
            while child_first <= child_last and self._is_blank(child_first):
                child_first += 1
            while child_last >= child_first and self._is_blank(child_last):
                child_last -= 1
            if child_first > child_last:
                continue

            leading: list[_Piece] = []
            if (child.start_byte, child.end_byte) in self._definitions:
                leading = self._take_leading_comments(pieces, child_first)
            for piece in self._split(child, child_first, child_last, owner, depth, leading):
                self._append(pieces, piece)
        pieces.extend(self._fill(cursor, last, owner))
        return pieces

    def _append(self, pieces: list[_Piece], piece: _Piece) -> None:
        """Add ``piece`` after the pieces before it, the last of which may share a line with it.

        Two nodes can sit on one line, and a line cannot be cut in two, so
        such pieces are joined. When joining them would break the budget, the
        shared line stays with the earlier piece and the later one keeps the
        lines after it. Without that, a row of pieces each sharing a line with
        the next would chain into one chunk of any size.
        """
        if not pieces or piece.start_line > pieces[-1].end_line:
            pieces.append(piece)
            return
        previous = pieces[-1]
        joined_end = max(previous.end_line, piece.end_line)
        fits = self._lines.weight(previous.start_line, joined_end) <= self._max
        if fits or joined_end == previous.end_line:
            previous.absorb(piece)
            return
        start = previous.end_line + 1
        while start < piece.end_line and self._is_blank(start):
            start += 1
        # What is left is no longer the whole of a definition, only its tail.
        piece.start_line, piece.whole = start, False
        pieces.append(piece)

    def _is_blank(self, line: int) -> bool:
        return self._lines.weight(line, line) == 0

    def _contains_definition(self, node: Node) -> bool:
        # Tree nodes either nest or are disjoint, so a definition that starts
        # inside this node also ends inside it.
        index = bisect_left(self._definition_starts, node.start_byte)
        return (
            index < len(self._definition_starts) and self._definition_starts[index] < node.end_byte
        )

    def _fill(self, first: int, last: int, owner: _Key | None) -> list[_Piece]:
        """Cover ``first..last`` by lines alone, when there is no tree structure to follow."""
        return [
            _Piece(start, end, owner=owner)
            for start, end in _windows(self._lines, first, last, self._max)
        ]

    @staticmethod
    def _take_leading_comments(pieces: list[_Piece], line: int) -> list[_Piece]:
        """Remove and return the comment block that ends on the line just above ``line``."""
        taken: list[_Piece] = []
        expected_end = line - 1
        while pieces:
            candidate = pieces[-1]
            if not candidate.comment_only or candidate.sealed:
                break
            if candidate.end_line != expected_end:
                break  # a blank line separates the comment from the definition
            taken.append(pieces.pop())
            expected_end = candidate.start_line - 1
        taken.reverse()
        return taken

    def _pack(self, pieces: list[_Piece]) -> list[_Piece]:
        """Join each run of adjacent unsealed pieces into chunks; sealed pieces pass through."""
        packed: list[_Piece] = []
        run: list[_Piece] = []
        for piece in pieces:
            if piece.sealed:
                packed.extend(self._pack_run(run))
                run = []
                packed.append(piece)
            else:
                run.append(piece)
        packed.extend(self._pack_run(run))
        return packed

    def _pack_run(self, run: list[_Piece]) -> list[_Piece]:
        """Pack pieces into as few chunks as the budget allows, of similar size.

        Filling each chunk to the limit would be simpler, but it leaves
        whatever remains at the end as a tiny chunk: a function 5% over budget
        would become one full chunk and one `return` statement. Instead the run
        is divided evenly. With ``n`` the fewest chunks that can hold it, each
        chunk aims for ``1/n`` of the weight, and a piece joins the current
        chunk when that brings it closer to the aim.
        """
        if not run:
            return []
        remaining = self._lines.weight(run[0].start_line, run[-1].end_line)
        target = self._target(remaining)
        packed = [run[0]]
        for piece in run[1:]:
            current = packed[-1]
            before = self._lines.weight(current.start_line, current.end_line)
            after = self._lines.weight(current.start_line, piece.end_line)
            if after <= self._max and abs(after - target) <= abs(before - target):
                current.end_line = piece.end_line
            else:
                remaining -= before
                target = self._target(remaining)
                packed.append(piece)
        return packed

    def _target(self, weight: int) -> float:
        return weight / max(1, ceil(weight / self._max))

    def _to_chunk(self, piece: _Piece) -> Chunk:
        if piece.whole:
            kind = ChunkKind.DEFINITION
        elif piece.owner is not None:
            kind = ChunkKind.PART
        else:
            kind = ChunkKind.MODULE
        symbol = self._definitions[piece.owner].qualname if piece.owner is not None else None
        return _chunk(self._lines, piece.start_line, piece.end_line, kind, symbol)
