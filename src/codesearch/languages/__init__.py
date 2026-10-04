"""Language registry: which grammar and extractor handle which files."""

from __future__ import annotations

from pathlib import PurePosixPath

import tree_sitter_python
from tree_sitter import Language

from codesearch.languages.base import Extractor, LanguageSpec
from codesearch.languages.python import PythonExtractor

__all__ = ["MARKDOWN", "Extractor", "LanguageSpec", "detect_language", "get_language"]

_SPECS = (
    LanguageSpec(
        name="python",
        extensions=(".py", ".pyi"),
        grammar=Language(tree_sitter_python.language()),
        extractor=PythonExtractor(),
        comment_types=frozenset({"comment"}),
    ),
)

_BY_NAME = {spec.name: spec for spec in _SPECS}
_BY_EXTENSION = {extension: spec for spec in _SPECS for extension in spec.extensions}


# Documents have no grammar here: they are split at their headings instead.
MARKDOWN = "markdown"
_DOCUMENT_EXTENSIONS = {".md": MARKDOWN, ".markdown": MARKDOWN}


def detect_language(path: str) -> str | None:
    """Name of the language that handles ``path``, or None if the file is not indexed."""
    suffix = PurePosixPath(path).suffix.lower()
    spec = _BY_EXTENSION.get(suffix)
    return spec.name if spec else _DOCUMENT_EXTENSIONS.get(suffix)


def get_language(name: str) -> LanguageSpec:
    try:
        return _BY_NAME[name]
    except KeyError:
        raise ValueError(f"unsupported language: {name!r}") from None
