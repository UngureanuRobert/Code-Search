from __future__ import annotations

import sysconfig
from pathlib import Path

import pytest

from codesearch.analysis import analyze
from codesearch.chunking import DEFAULT_CHUNKING
from codesearch.languages import detect_language, get_language
from invariants import assert_chunk_invariants

SRC = Path(__file__).parent.parent / "src" / "codesearch"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("pkg/module.py", "python"),
        ("stubs/module.pyi", "python"),
        ("SCRIPT.PY", "python"),
        ("README.md", "markdown"),
        ("notes.txt", None),
        ("Makefile", None),
        ("archive.py.bak", None),
    ],
)
def test_language_is_detected_from_the_extension(path: str, expected: str | None) -> None:
    assert detect_language(path) == expected


def test_unknown_language_names_are_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported language"):
        get_language("cobol")


def test_analysis_is_deterministic() -> None:
    source = (SRC / "chunking.py").read_bytes()
    assert analyze(source, "python") == analyze(source, "python")


def test_invalid_utf8_does_not_break_analysis() -> None:
    source = b"def f():\n    return '\xff\xfe'\n"
    result = analyze(source, "python")
    assert [symbol.qualname for symbol in result.symbols] == ["f"]
    assert_chunk_invariants(source, result.chunks, DEFAULT_CHUNKING.max_weight, result.symbols)


def test_invariants_hold_on_the_standard_library() -> None:
    """Run the whole pipeline over a few hundred real files.

    Hand-written cases only cover the shapes someone thought of. The standard
    library has decades of formatting habits in it, and this is the test that
    caught both the lines lost inside long strings and a crash in the parser
    binding.
    """
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    files = sorted(path for path in stdlib.rglob("*.py") if "site-packages" not in path.parts)
    assert len(files) > 100, "expected the standard library sources to be installed"

    symbols = 0
    for path in files:
        source = path.read_bytes()
        result = analyze(source, "python")
        symbols += len(result.symbols)
        try:
            assert_chunk_invariants(
                source, result.chunks, DEFAULT_CHUNKING.max_weight, result.symbols
            )
        except AssertionError as error:
            raise AssertionError(f"{path.relative_to(stdlib)}: {error}") from error
    assert symbols > 10_000


def test_parser_positions_are_never_read_through_point_objects() -> None:
    """Guard against reintroducing a crash.

    In tree-sitter 0.26.0, reading ``.row`` or ``.column`` from the ``Point``
    returned by ``node.start_point``/``end_point`` corrupts the interpreter's
    memory after enough calls. All positions come from byte offsets instead.
    """
    banned = ("start_point", "end_point", ".range")
    for path in SRC.rglob("*.py"):
        code_lines = [
            line for line in path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith(("#", '"', "`"))
        ]  # fmt: skip
        for name in banned:
            offenders = [line for line in code_lines if name in line and "``" not in line]
            assert not offenders, f"{path.name} uses {name}: {offenders[0].strip()}"
