from __future__ import annotations

from textwrap import dedent

from codesearch.analysis import analyze
from codesearch.domain import FileAnalysis, Import, Symbol, SymbolKind


def parse(code: str) -> FileAnalysis:
    return analyze(dedent(code).encode(), "python")


def by_qualname(code: str) -> dict[str, Symbol]:
    return {symbol.qualname: symbol for symbol in parse(code).symbols}


def test_kinds_follow_the_enclosing_scope() -> None:
    symbols = by_qualname(
        """
        def function():
            def nested():
                pass

        class Klass:
            def method(self):
                def helper():
                    pass

            class Inner:
                def inner_method(self):
                    pass
        """
    )
    assert {name: symbol.kind for name, symbol in symbols.items()} == {
        "function": SymbolKind.FUNCTION,
        "function.nested": SymbolKind.FUNCTION,
        "Klass": SymbolKind.CLASS,
        "Klass.method": SymbolKind.METHOD,
        "Klass.method.helper": SymbolKind.FUNCTION,
        "Klass.Inner": SymbolKind.CLASS,
        "Klass.Inner.inner_method": SymbolKind.METHOD,
    }
    assert symbols["Klass.method"].parent == "Klass"
    assert symbols["function"].parent is None


def test_spans_are_one_based_and_include_decorators() -> None:
    symbols = by_qualname(
        """
        import functools

        @functools.cache
        @other(1,
               2)
        def cached():
            return 1
        """
    )
    cached = symbols["cached"]
    assert (cached.span.start_line, cached.span.end_line) == (4, 8)
    assert cached.decorators == ("functools.cache", "other(1, 2)")


def test_signature_stops_at_the_colon() -> None:
    symbols = by_qualname(
        """
        async def fetch(
            url: str,
            *,
            timeout: float = 1.0,
        ) -> bytes:  # trailing comment
            pass

        class Child(Base, Mixin, metaclass=Meta): pass

        def one_liner(): return 1
        """
    )
    assert symbols["fetch"].signature == (
        "async def fetch( url: str, *, timeout: float = 1.0, ) -> bytes"
    )
    assert symbols["Child"].signature == "class Child(Base, Mixin, metaclass=Meta)"
    assert symbols["one_liner"].signature == "def one_liner()"


def test_bases_leave_out_keyword_arguments() -> None:
    symbols = by_qualname(
        """
        class A(pkg.Base, Generic[T], metaclass=abc.ABCMeta):
            pass

        class B:
            pass
        """
    )
    assert symbols["A"].bases == ("pkg.Base", "Generic[T]")
    assert symbols["B"].bases == ()


def test_docstrings_are_evaluated_and_dedented() -> None:
    symbols = by_qualname(
        '''
        def plain():
            """Summary.

            Indented body.
            """

        def raw():
            r"""Matches \\d+ digits."""

        def joined():
            "one " "two"

        def commented():
            # a comment before the docstring
            """After a comment."""

        def formatted():
            f"""not a {docstring}"""

        def bytes_literal():
            b"not a docstring"

        def none():
            return "not a docstring"
        '''
    )
    assert symbols["plain"].docstring == "Summary.\n\nIndented body."
    assert symbols["raw"].docstring == r"Matches \d+ digits."
    assert symbols["joined"].docstring == "one two"
    assert symbols["commented"].docstring == "After a comment."
    assert symbols["formatted"].docstring is None
    assert symbols["bytes_literal"].docstring is None
    assert symbols["none"].docstring is None


def test_module_and_class_variables_are_symbols_but_locals_are_not() -> None:
    symbols = by_qualname(
        """
        TIMEOUT = 30
        retries: int = 3
        declared: str
        a, b = 1, 2
        TIMEOUT += 1

        class Config:
            debug = False
            name: str

            def method(self):
                local = 1

        def function():
            local = 2
        """
    )
    variables = {name for name, symbol in symbols.items() if symbol.kind is SymbolKind.VARIABLE}
    assert variables == {"TIMEOUT", "retries", "declared", "Config.debug", "Config.name"}
    assert symbols["retries"].signature == "retries: int = 3"
    assert symbols["Config.debug"].parent == "Config"


def test_long_variable_signatures_are_truncated_to_the_first_line() -> None:
    symbols = by_qualname(
        f"""
        TABLE = {{
            "key": "value",
        }}
        LONG = "{"x" * 300}"
        """
    )
    assert symbols["TABLE"].signature == "TABLE = {"
    assert len(symbols["LONG"].signature) == 120
    assert symbols["LONG"].signature.endswith("…")


def test_definitions_inside_control_flow_are_found() -> None:
    symbols = by_qualname(
        """
        if TYPE_CHECKING:
            class Protocolish: ...
        else:
            Protocolish = object

        try:
            import fast
        except ImportError:
            def fallback():
                pass

        with context():
            for item in items:
                def looped():
                    pass

        match command:
            case "go":
                def matched():
                    pass
        """
    )
    assert {"Protocolish", "fallback", "looped", "matched"} <= symbols.keys()


def test_duplicate_qualnames_are_all_kept() -> None:
    result = parse(
        """
        class Shape:
            @property
            def area(self):
                return self._area

            @area.setter
            def area(self, value):
                self._area = value
        """
    )
    areas = [symbol for symbol in result.symbols if symbol.qualname == "Shape.area"]
    assert [symbol.decorators for symbol in areas] == [("property",), ("area.setter",)]
    assert areas[0].span != areas[1].span


def test_every_import_form() -> None:
    result = parse(
        """
        import os
        import os.path
        import numpy as np, sys
        from collections import OrderedDict, defaultdict as dd
        from . import sibling
        from .. import parent as p
        from ...pkg.mod import (
            First,
            Second as Renamed,
        )
        from typing import *
        from __future__ import annotations
        """
    )
    assert result.imports == (
        Import(module="os", name=None, alias=None, level=0, line=2),
        Import(module="os.path", name=None, alias=None, level=0, line=3),
        Import(module="numpy", name=None, alias="np", level=0, line=4),
        Import(module="sys", name=None, alias=None, level=0, line=4),
        Import(module="collections", name="OrderedDict", alias=None, level=0, line=5),
        Import(module="collections", name="defaultdict", alias="dd", level=0, line=5),
        Import(module="", name="sibling", alias=None, level=1, line=6),
        Import(module="", name="parent", alias="p", level=2, line=7),
        Import(module="pkg.mod", name="First", alias=None, level=3, line=9),
        Import(module="pkg.mod", name="Second", alias="Renamed", level=3, line=10),
        Import(module="typing", name="*", alias=None, level=0, line=12),
    )
    assert [item.bound_name for item in result.imports] == [
        "os", "os", "np", "sys", "OrderedDict", "dd", "sibling", "p", "First", "Renamed", None,
    ]  # fmt: skip


def test_imports_record_the_scope_they_bind_in() -> None:
    result = parse(
        """
        import top

        def lazy():
            import heavy

        class Plugin:
            from registry import register

            def load(self):
                from . import backend
        """
    )
    assert {item.bound_name: item.scope for item in result.imports} == {
        "top": None,
        "heavy": "lazy",
        "register": "Plugin",
        "backend": "Plugin.load",
    }


def test_broken_files_still_yield_what_can_be_parsed() -> None:
    result = parse(
        """
        import os

        def broken(:
            pass

        print "python 2"

        class Survivor:
            def method(self):
                return 1
        """
    )
    assert result.has_syntax_errors
    qualnames = {symbol.qualname for symbol in result.symbols}
    assert {"Survivor", "Survivor.method"} <= qualnames
    assert [item.module for item in result.imports] == ["os"]


def test_valid_files_report_no_syntax_errors() -> None:
    assert not parse("x = 1\n").has_syntax_errors
