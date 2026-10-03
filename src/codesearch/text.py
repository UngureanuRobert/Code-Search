"""Line arithmetic over raw source bytes."""

from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate, pairwise

from codesearch.domain import Span

_WHITESPACE = b" \t\r\n\x0b\x0c"


class LineIndex:
    """Maps between byte offsets and line numbers, and measures line ranges.

    Parsers report positions in bytes; people and citations use lines. Both
    views are derived here from one table of line boundaries so they can
    never disagree.

    Lines are split on ``\\n`` only. A ``\\r`` before it stays part of the line,
    which keeps byte offsets exact for files committed with CRLF endings.
    """

    __slots__ = ("_bounds", "_source", "_weights")

    def __init__(self, source: bytes) -> None:
        self._source = source
        # _bounds[n - 1] is where line n starts and _bounds[n] is where it ends.
        bounds = [0]
        position = source.find(b"\n")
        while position != -1:
            bounds.append(position + 1)
            position = source.find(b"\n", position + 1)
        if bounds[-1] != len(source):
            bounds.append(len(source))  # the last line has no trailing newline
        self._bounds = bounds

        per_line = (
            len(source[start:end].translate(None, _WHITESPACE)) for start, end in pairwise(bounds)
        )
        # _weights[n] is the total weight of lines 1..n, so a range is one subtraction.
        self._weights = [0, *accumulate(per_line)]

    @property
    def line_count(self) -> int:
        return len(self._bounds) - 1

    def line_of(self, byte_offset: int) -> int:
        """1-based line containing ``byte_offset``. A newline belongs to the line it ends."""
        if not 0 <= byte_offset < len(self._source):
            raise ValueError(f"byte offset {byte_offset} is outside the file")
        return bisect_right(self._bounds, byte_offset)

    def line_start(self, line: int) -> int:
        self._check(line)
        return self._bounds[line - 1]

    def line_end(self, line: int) -> int:
        """Exclusive end offset of ``line``, including its newline if it has one."""
        self._check(line)
        return self._bounds[line]

    def span(self, start_line: int, end_line: int) -> Span:
        """The span covering whole lines ``start_line..end_line``."""
        if end_line < start_line:
            raise ValueError(f"empty line range {start_line}..{end_line}")
        return Span(self.line_start(start_line), self.line_end(end_line), start_line, end_line)

    def span_of_bytes(self, start_byte: int, end_byte: int) -> Span:
        """The exact span of a non-empty byte range, with its lines filled in."""
        if end_byte <= start_byte:
            raise ValueError(f"empty byte range {start_byte}..{end_byte}")
        return Span(start_byte, end_byte, self.line_of(start_byte), self.line_of(end_byte - 1))

    def weight(self, start_line: int, end_line: int) -> int:
        """Non-whitespace bytes in the line range.

        This is the size measure for chunking. Unlike a line count it is not
        fooled by blank lines or deep indentation, and unlike a token count it
        does not tie the chunker to one embedding model's tokenizer.
        """
        self._check(start_line)
        self._check(end_line)
        return self._weights[end_line] - self._weights[start_line - 1]

    def text(self, start_line: int, end_line: int) -> str:
        span = self.span(start_line, end_line)
        return self._source[span.start_byte : span.end_byte].decode("utf-8", errors="replace")

    def _check(self, line: int) -> None:
        if not 1 <= line <= self.line_count:
            raise ValueError(f"line {line} is outside 1..{self.line_count}")
