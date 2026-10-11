"""What a language has to provide to be indexed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from tree_sitter import Language, Node

from codesearch.domain import Attribute, Import, Reference, Symbol
from codesearch.text import LineIndex


class Extractor(Protocol):
    """Turns a syntax tree into symbols, imports, references and what attributes hold.

    This is the only language-specific code in the pipeline. Chunking works on
    any tree-sitter tree once it knows which nodes are definitions.

    Implementations must take positions from ``node.start_byte``/``end_byte``
    and convert them with ``lines``, so that line numbers have one source of
    truth. Do not use ``node.start_point``, ``end_point`` or ``range``: reading
    ``.row``/``.column`` from the ``Point`` objects they return corrupts memory
    in tree-sitter 0.26.0 (see docs/adr/0002).
    """

    def extract(
        self, root: Node, lines: LineIndex
    ) -> tuple[list[Symbol], list[Import], list[Reference], list[Attribute]]: ...


@dataclass(frozen=True, slots=True)
class LanguageSpec:
    name: str
    extensions: tuple[str, ...]
    grammar: Language
    extractor: Extractor
    comment_types: frozenset[str]
