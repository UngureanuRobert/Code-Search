"""File analysis: bytes in, symbols, imports and chunks out."""

from __future__ import annotations

from tree_sitter import Parser

from codesearch.chunking import (
    DEFAULT_CHUNKING,
    ChunkingConfig,
    chunk_lines,
    chunk_markdown,
    chunk_tree,
)
from codesearch.domain import FileAnalysis
from codesearch.languages import MARKDOWN, get_language
from codesearch.text import LineIndex

ANALYZER_VERSION = 4
"""Bump whenever extraction or chunking changes what it produces.

The result of ``analyze`` depends only on its arguments, so it can be cached
under (content hash, language, chunking config, this version). Bumping the
version is what invalidates results computed by older code.
"""


def analyze(
    source: bytes,
    language: str | None,
    config: ChunkingConfig = DEFAULT_CHUNKING,
) -> FileAnalysis:
    """Analyze one file.

    ``language`` is a name from ``codesearch.languages.detect_language``. None
    means no grammar is available: the file is chunked by lines and yields no
    symbols or imports.

    The file's path is deliberately not a parameter. Nothing here may depend
    on where the file lives, or renaming a file would invalidate its cache entry.
    """
    lines = LineIndex(source)
    if language is None:
        return FileAnalysis(
            language="text", symbols=(), imports=(), chunks=tuple(chunk_lines(lines, config))
        )

    if language == MARKDOWN:
        return FileAnalysis(
            language=MARKDOWN, symbols=(), imports=(), chunks=tuple(chunk_markdown(lines, config))
        )

    spec = get_language(language)
    tree = Parser(spec.grammar).parse(source)
    root = tree.root_node
    symbols, imports, references, attributes = spec.extractor.extract(root, lines)
    chunks = chunk_tree(root, lines, symbols, spec.comment_types, config)
    return FileAnalysis(
        language=spec.name,
        symbols=tuple(symbols),
        imports=tuple(imports),
        chunks=tuple(chunks),
        has_syntax_errors=root.has_error,
        references=tuple(references),
        attributes=tuple(attributes),
    )
