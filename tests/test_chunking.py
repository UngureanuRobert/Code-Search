from __future__ import annotations

from textwrap import dedent

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from codesearch.analysis import analyze
from codesearch.chunking import ChunkingConfig, chunk_lines
from codesearch.domain import Chunk, ChunkKind
from codesearch.text import LineIndex
from invariants import assert_chunk_invariants

Summary = tuple[str, str | None, int, int]


def chunk(code: str, max_weight: int = 1500) -> tuple[bytes, list[Chunk]]:
    source = dedent(code).lstrip("\n").encode()
    result = analyze(source, "python", ChunkingConfig(max_weight=max_weight))
    assert_chunk_invariants(source, result.chunks, max_weight, result.symbols)
    return source, list(result.chunks)


def summarize(chunks: list[Chunk]) -> list[Summary]:
    return [(c.kind.value, c.symbol, c.span.start_line, c.span.end_line) for c in chunks]


def test_each_definition_is_its_own_chunk() -> None:
    _, chunks = chunk(
        """
        import os
        LIMIT = 10

        def first():
            return 1

        def second():
            return 2

        class Small:
            def method(self):
                return 3
        """
    )
    assert summarize(chunks) == [
        ("module", None, 1, 2),
        ("definition", "first", 4, 5),
        ("definition", "second", 7, 8),
        # A class that fits stays whole; its methods are not split out.
        ("definition", "Small", 10, 12),
    ]


def test_chunk_text_is_the_exact_source_lines() -> None:
    source, chunks = chunk(
        """
        def first():
            return 1

        def second():
            return 2
        """
    )
    assert chunks[1].text == "def second():\n    return 2\n"
    assert source[chunks[1].span.start_byte : chunks[1].span.end_byte].decode() == chunks[1].text


# At 70 the class body is too big as well. At 150 the body alone would fit, and
# keeping it whole would strand `class Service:` in a chunk of its own.
@pytest.mark.parametrize("budget", [70, 150])
def test_an_oversized_class_becomes_a_header_and_one_chunk_per_method(budget: int) -> None:
    _, chunks = chunk(
        '''
        class Service:
            """Does the work."""

            retries = 3

            def start(self):
                return self.connect("primary", retries=self.retries)

            def stop(self):
                return self.disconnect("primary", force=False)
        ''',
        max_weight=budget,
    )
    assert summarize(chunks) == [
        ("part", "Service", 1, 4),
        ("definition", "Service.start", 6, 7),
        ("definition", "Service.stop", 9, 10),
    ]


def test_an_oversized_function_is_split_into_parts_of_similar_size() -> None:
    # The function weighs 234 against a budget of 200. Filling the first chunk
    # to the limit would give lines 1-4 and a lone `return`; the split is even instead.
    _, chunks = chunk(
        """
        def pipeline(data):
            cleaned = [normalize(item) for item in data if item is not None]
            grouped = group_by_key(cleaned, key=lambda item: item.category)
            totals = {key: sum(values) for key, values in grouped.items()}
            return sorted(totals.items(), key=lambda pair: pair[1])

        def after():
            return 1
        """,
        max_weight=200,
    )
    assert summarize(chunks) == [
        ("part", "pipeline", 1, 3),
        ("part", "pipeline", 4, 5),
        ("definition", "after", 7, 8),
    ]


def test_definitions_inside_control_flow_get_their_own_chunks() -> None:
    _, chunks = chunk(
        """
        try:
            import fast
        except ImportError:
            def fallback():
                return None
        """
    )
    assert summarize(chunks) == [
        ("module", None, 1, 3),
        ("definition", "fallback", 4, 5),
    ]


def test_parts_of_a_definition_never_merge_with_code_outside_it() -> None:
    _, chunks = chunk(
        """
        A = 1

        def big(data):
            first = transform_the_input_data(data, mode="strict")
            second = transform_the_input_data(first, mode="lenient")
            return second

        B = 2
        """,
        max_weight=90,
    )
    assert summarize(chunks) == [
        ("module", None, 1, 1),
        ("part", "big", 3, 4),
        ("part", "big", 5, 6),
        ("module", None, 8, 8),
    ]


def test_comments_directly_above_a_definition_travel_with_it() -> None:
    _, chunks = chunk(
        """
        import os

        # Explains the function.
        # Second line.
        def documented():
            return 1

        # Separated by a blank line: stays with the module code.

        def undocumented():
            return 2
        """
    )
    assert summarize(chunks) == [
        ("module", None, 1, 1),
        ("definition", "documented", 3, 6),
        ("module", None, 8, 8),
        ("definition", "undocumented", 10, 11),
    ]


def test_leading_comments_join_the_first_part_of_an_oversized_definition() -> None:
    _, chunks = chunk(
        """
        # Why this class exists.
        @register
        class Big:
            first = compute_something_expensive("alpha", "beta")

            def method(self):
                return compute_something_expensive("gamma", "delta")
        """,
        max_weight=130,
    )
    assert summarize(chunks) == [
        ("part", "Big", 1, 4),
        ("definition", "Big.method", 6, 7),
    ]


def test_a_nested_function_is_split_out_only_when_its_parent_is_too_big() -> None:
    code = """
        def outer(values):
            prepared = [prepare_value(value, strict=True) for value in values]

            def inner(item):
                return transform_item(item, mode="careful", retries=3)

            return [inner(item) for item in prepared]
        """
    _, whole = chunk(code)
    assert summarize(whole) == [("definition", "outer", 1, 7)]

    _, split = chunk(code, max_weight=80)
    assert summarize(split) == [
        ("part", "outer", 1, 2),
        ("definition", "outer.inner", 4, 5),
        ("part", "outer", 7, 7),
    ]


def test_text_inside_a_long_string_is_not_lost() -> None:
    # A string's body belongs to no child node once it contains an escape
    # sequence, which is how these lines were once dropped from the index.
    body = "\n".join(f"line {number} of the help text \\t tabbed" for number in range(40))
    _, chunks = chunk(f'HELP = """\n{body}\n"""\n', max_weight=200)
    assert len(chunks) > 1
    assert all(c.kind is ChunkKind.MODULE for c in chunks)


def test_a_single_heavy_line_is_kept_whole() -> None:
    _, chunks = chunk(f'DATA = "{"x" * 500}"\nNEXT = 1\n', max_weight=100)
    assert summarize(chunks) == [("module", None, 1, 1), ("module", None, 2, 2)]


def test_deeply_nested_expressions_do_not_overflow_the_stack() -> None:
    terms = " +\n    ".join(f"value_number_{number}" for number in range(2000))
    _, chunks = chunk(f"TOTAL = (\n    {terms}\n)\n", max_weight=300)
    assert len(chunks) > 10


def test_empty_and_blank_files_have_no_chunks() -> None:
    assert chunk("")[1] == []
    assert analyze(b"\n\n   \n", "python").chunks == ()


def test_line_chunker_fills_windows_and_skips_blank_edges() -> None:
    source = b"aaaa\nbbbb\n\n\ncccc\ndddd\n\n"
    chunks = chunk_lines(LineIndex(source), ChunkingConfig(max_weight=8))
    assert [(c.kind, c.span.start_line, c.span.end_line) for c in chunks] == [
        (ChunkKind.TEXT, 1, 2),
        (ChunkKind.TEXT, 5, 6),
    ]
    assert_chunk_invariants(source, chunks, 8)


def test_files_without_a_grammar_fall_back_to_line_chunks() -> None:
    source = b"# Title\n\nSome prose.\n"
    result = analyze(source, None)
    assert result.language == "text"
    assert result.symbols == ()
    assert [c.kind for c in result.chunks] == [ChunkKind.TEXT]


# Fragments that combine into valid, invalid and oddly formatted Python alike.
_FRAGMENTS = st.sampled_from(
    [
        "def f(a, b):", "class K(Base):", "async def g():", "@decorator", "return a + b",
        "x = 1", "import os", "from . import y", "# comment", '"""doc"""', "'''", '"""',
        "if x:", "else:", "try:", "except E:", "for i in y:", "with a as b:", "pass", "lambda: 0",
        "(", ")", "[", "]", "{", "}", ":", ",", "\\", "é", "\t", "    ", "        ", " ",
        "\n", "\n", "\n", "\r\n", "\x0c", "print 'py2'", "x = '\\n'", "1 +", ";",
    ]
)  # fmt: skip


@settings(max_examples=300, deadline=None)
@given(st.lists(_FRAGMENTS, max_size=60).map("".join), st.integers(min_value=1, max_value=120))
# Found by this test: the parser's error node starts on the blank first line,
# and the chunk used to start there too.
@example("\n:lambda: 0:", 10)
# Also found by this test, on a later run with other random inputs: pieces that
# each share a line with the next used to chain into one chunk over the budget.
@example(
    "def f(a, b):def f(a, b):def f(a, b):def f(a, b):def f(a, b):@decorator(()\n"
    "def f(a, b):\ndef f(a, b):",
    73,
)
def test_invariants_hold_for_arbitrary_input(code: str, max_weight: int) -> None:
    source = code.encode()
    result = analyze(source, "python", ChunkingConfig(max_weight=max_weight))
    assert_chunk_invariants(source, result.chunks, max_weight, result.symbols)
    assert_chunk_invariants(
        source, chunk_lines(LineIndex(source), ChunkingConfig(max_weight)), max_weight
    )
