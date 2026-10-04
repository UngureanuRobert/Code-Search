from __future__ import annotations

from textwrap import dedent

from hypothesis import given, settings
from hypothesis import strategies as st

from codesearch.analysis import analyze
from codesearch.chunking import ChunkingConfig
from codesearch.domain import ChunkKind
from invariants import assert_chunk_invariants


def sections(text: str, max_weight: int = 1500) -> list[tuple[str | None, int, int]]:
    source = dedent(text).lstrip("\n").encode()
    result = analyze(source, "markdown", ChunkingConfig(max_weight=max_weight))
    assert_chunk_invariants(source, result.chunks, max_weight)
    assert all(chunk.kind is ChunkKind.SECTION for chunk in result.chunks)
    return [(chunk.symbol, chunk.span.start_line, chunk.span.end_line) for chunk in result.chunks]


def test_each_heading_starts_a_section_named_by_its_trail() -> None:
    assert sections(
        """
        # Title

        Intro text.

        ## Install

        pip install x

        ### Windows

        Use the installer.

        ## Usage

        Call it.
        """
    ) == [
        ("Title", 1, 3),
        ("Title > Install", 5, 7),
        ("Title > Install > Windows", 9, 11),
        ("Title > Usage", 13, 15),
    ]


def test_a_heading_with_nothing_under_it_joins_the_next_section() -> None:
    assert sections(
        """
        # Title

        ## First

        Text.
        """
    ) == [("Title > First", 1, 5)]


def test_a_comment_inside_a_code_block_is_not_a_heading() -> None:
    assert sections(
        """
        # Guide

        ```bash
        # install it
        ```

        More text.
        """
    ) == [("Guide", 1, 7)]


def test_text_before_the_first_heading_is_kept() -> None:
    assert sections(
        """
        Preamble.

        # Title

        Body.
        """
    ) == [(None, 1, 1), ("Title", 3, 5)]


def test_an_oversized_section_is_cut_by_lines_and_keeps_its_trail() -> None:
    body = "\n".join("word word word word" for _ in range(40))
    result = sections(f"# Big\n\n{body}\n", max_weight=200)

    assert len(result) > 2
    assert {trail for trail, _, _ in result} == {"Big"}


_FRAGMENTS = st.sampled_from(
    [
        "# Title",
        "## Sub",
        "### Deep",
        "#nospace",
        "text here",
        "```",
        "~~~",
        "    ",
        "\n",
        "\n",
        "\r\n",
    ]
)


@settings(max_examples=200, deadline=None)
@given(st.lists(_FRAGMENTS, max_size=40).map("".join), st.integers(min_value=1, max_value=60))
def test_invariants_hold_for_arbitrary_documents(text: str, max_weight: int) -> None:
    source = text.encode()
    result = analyze(source, "markdown", ChunkingConfig(max_weight=max_weight))
    assert_chunk_invariants(source, result.chunks, max_weight)
