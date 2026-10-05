"""Language registry: which grammar and extractor handle which files."""

from __future__ import annotations

from pathlib import PurePosixPath

import tree_sitter_python
from tree_sitter import Language

from codesearch.languages.base import Extractor, LanguageSpec
from codesearch.languages.python import PythonExtractor

__all__ = [
    "MARKDOWN",
    "Extractor",
    "LanguageSpec",
    "detect_language",
    "get_language",
    "is_test_path",
]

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


_TEST_DIRECTORIES = frozenset({"test", "tests", "testing"})
# `tests.py` next to the code it tests is how Django applications are laid out.
_TEST_MODULES = frozenset({"test", "tests", "conftest"})


def is_test_path(path: str) -> bool:
    """Whether a file is test code, going by where it is and what it is called.

    A test exercises a behaviour; it does not implement it. Someone asking how
    something works wants the implementation, and tests about the same thing
    read much like it, so search has to be able to tell the two apart.
    """
    parts = PurePosixPath(path).parts
    name = parts[-1] if parts else ""
    stem = name.rsplit(".", 1)[0]
    return (
        any(part.lower() in _TEST_DIRECTORIES for part in parts[:-1])
        or stem.startswith("test_")
        or stem.endswith("_test")
        or stem in _TEST_MODULES
    )


def get_language(name: str) -> LanguageSpec:
    try:
        return _BY_NAME[name]
    except KeyError:
        raise ValueError(f"unsupported language: {name!r}") from None
