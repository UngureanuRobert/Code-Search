"""Properties every chunking of every file must satisfy."""

from __future__ import annotations

from collections.abc import Sequence

from codesearch.domain import Chunk, ChunkKind, Symbol
from codesearch.text import LineIndex


def assert_chunk_invariants(
    source: bytes,
    chunks: Sequence[Chunk],
    max_weight: int,
    symbols: Sequence[Symbol] = (),
) -> None:
    lines = LineIndex(source)
    qualnames = {symbol.qualname for symbol in symbols}
    covered: set[int] = set()
    previous_end = 0

    for chunk in chunks:
        span = chunk.span
        assert span.start_line > previous_end, f"{span} overlaps or precedes the chunk before it"
        previous_end = span.end_line

        # Chunks are whole lines, and their text is exactly those lines.
        assert span == lines.span(span.start_line, span.end_line)
        assert chunk.text == source[span.start_byte : span.end_byte].decode("utf-8", "replace")

        # No padding: a chunk begins and ends on a line with content.
        assert lines.weight(span.start_line, span.start_line) > 0
        assert lines.weight(span.end_line, span.end_line) > 0

        # The budget holds, except for one line that is too heavy on its own.
        weight = lines.weight(span.start_line, span.end_line)
        assert weight <= max_weight or span.line_count == 1, f"{span} weighs {weight}"

        if chunk.kind in (ChunkKind.DEFINITION, ChunkKind.PART):
            assert chunk.symbol in qualnames
        elif chunk.kind is not ChunkKind.SECTION:  # a section's symbol is its heading trail
            assert chunk.symbol is None

        covered.update(range(span.start_line, span.end_line + 1))

    # Nothing is lost: every line with content is in some chunk.
    for line in range(1, lines.line_count + 1):
        if lines.weight(line, line) > 0:
            assert line in covered, f"line {line} is in no chunk"
