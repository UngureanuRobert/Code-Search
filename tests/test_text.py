from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from codesearch.domain import Span
from codesearch.text import LineIndex


def test_empty_file_has_no_lines() -> None:
    lines = LineIndex(b"")
    assert lines.line_count == 0
    with pytest.raises(ValueError, match="outside"):
        lines.line_of(0)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (b"a", 1),
        (b"a\n", 1),
        (b"a\nb", 2),
        (b"a\nb\n", 2),
        (b"\n", 1),
        (b"\n\n", 2),
    ],
)
def test_line_count_ignores_the_final_newline(source: bytes, expected: int) -> None:
    assert LineIndex(source).line_count == expected


def test_a_newline_belongs_to_the_line_it_ends() -> None:
    lines = LineIndex(b"ab\ncd\n")
    assert [lines.line_of(offset) for offset in range(6)] == [1, 1, 1, 2, 2, 2]


def test_span_covers_whole_lines_including_newlines() -> None:
    lines = LineIndex(b"one\ntwo\nthree")
    assert lines.span(2, 3) == Span(start_byte=4, end_byte=13, start_line=2, end_line=3)
    assert lines.text(2, 2) == "two\n"
    assert lines.text(3, 3) == "three"


def test_span_of_bytes_reports_the_lines_it_touches() -> None:
    lines = LineIndex(b"def f():\n    return 1\n")
    assert lines.span_of_bytes(4, 21) == Span(4, 21, 1, 2)
    with pytest.raises(ValueError, match="empty byte range"):
        lines.span_of_bytes(3, 3)


def test_weight_counts_only_non_whitespace_bytes() -> None:
    lines = LineIndex(b"  a b\t\r\n\n\x0cxyz\n")
    assert lines.weight(1, 1) == 2
    assert lines.weight(2, 2) == 0
    assert lines.weight(3, 3) == 3
    assert lines.weight(1, 3) == 5


def test_crlf_files_keep_exact_byte_offsets() -> None:
    lines = LineIndex(b"a\r\nb\r\n")
    assert lines.line_count == 2
    assert lines.span(2, 2) == Span(3, 6, 2, 2)
    assert lines.text(1, 1) == "a\r\n"


def test_multibyte_characters_are_measured_in_bytes() -> None:
    source = "é = 1\n".encode()
    lines = LineIndex(source)
    assert lines.line_end(1) == len(source) == 7
    assert lines.text(1, 1) == "é = 1\n"


def test_out_of_range_lines_are_rejected() -> None:
    lines = LineIndex(b"a\nb\n")
    for bad in (0, 3):
        with pytest.raises(ValueError, match="outside"):
            lines.line_start(bad)
    with pytest.raises(ValueError, match="empty line range"):
        lines.span(2, 1)


@given(st.binary(max_size=400))
def test_agrees_with_a_naive_implementation(source: bytes) -> None:
    lines = LineIndex(source)
    expected = source.split(b"\n")
    if expected[-1] == b"":
        expected.pop()  # no line follows the final newline

    assert lines.line_count == len(expected)
    rebuilt = b"".join(
        source[lines.line_start(n) : lines.line_end(n)] for n in range(1, lines.line_count + 1)
    )
    assert rebuilt == source
    for number, content in enumerate(expected, start=1):
        assert source[lines.line_start(number) : lines.line_end(number)].rstrip(b"\n") == content
        assert lines.weight(number, number) == len(content.translate(None, b" \t\r\x0b\x0c"))
    for offset in range(len(source)):
        line = lines.line_of(offset)
        assert lines.line_start(line) <= offset < lines.line_end(line)
