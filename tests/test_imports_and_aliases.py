"""What an import reaches in every common layout, and what an alias stands for.

These came from running the graph on pytest, which keeps its code under `src/`:
more than half of its links were missing, because `_pytest.pathlib` was looked
for as `src._pytest.pathlib`.
"""

from __future__ import annotations

from textwrap import dedent

import pytest

from codesearch.analysis import analyze
from codesearch.graph import Edge, FileFacts, import_root, resolve


def graph(files: dict[str, str]) -> list[Edge]:
    facts = []
    for path, source in files.items():
        found = analyze(dedent(source).encode(), "python")
        facts.append(FileFacts(path, found.symbols, found.imports, found.references))
    return resolve(facts)


def called_from(edges: list[Edge], path: str, qualname: str) -> set[tuple[str, str]]:
    return {edge.target for edge in edges if edge.source == (path, qualname)}


CORE = "def work():\n    return 1\n"
USER = "from pkg.core import work\n\ndef use():\n    return work()\n"


def test_a_package_under_src_is_found_from_inside_and_from_its_tests() -> None:
    edges = graph(
        {
            "src/pkg/__init__.py": "",
            "src/pkg/core.py": CORE,
            "src/pkg/user.py": USER,
            "tests/test_core.py": USER.replace("def use", "def test_use"),
        }
    )

    assert called_from(edges, "src/pkg/user.py", "use") == {("src/pkg/core.py", "work")}
    assert called_from(edges, "tests/test_core.py", "test_use") == {("src/pkg/core.py", "work")}


def test_a_name_reexported_by_a_package_under_src_is_followed_to_its_definition() -> None:
    edges = graph(
        {
            "src/tool/__init__.py": "from _tool.core import work\n",
            "src/_tool/__init__.py": "",
            "src/_tool/core.py": CORE,
            "tests/test_tool.py": "import tool\n\ndef test_it():\n    tool.work()\n",
        }
    )

    assert called_from(edges, "tests/test_tool.py", "test_it") == {("src/_tool/core.py", "work")}


def test_a_lib_directory_works_like_src() -> None:
    edges = graph(
        {
            "lib/pkg/__init__.py": "",
            "lib/pkg/core.py": CORE,
            "tests/test_core.py": USER,
        }
    )

    assert called_from(edges, "tests/test_core.py", "use") == {("lib/pkg/core.py", "work")}


def test_a_lone_module_under_src_is_importable() -> None:
    edges = graph(
        {
            "src/single.py": CORE,
            "tests/test_single.py": "from single import work\n\ndef use():\n    work()\n",
        }
    )

    assert called_from(edges, "tests/test_single.py", "use") == {("src/single.py", "work")}


def test_a_package_called_src_is_imported_by_that_name() -> None:
    edges = graph(
        {
            "src/__init__.py": "",
            "src/core.py": CORE,
            "app.py": "from src.core import work\n\ndef use():\n    work()\n",
        }
    )

    assert called_from(edges, "app.py", "use") == {("src/core.py", "work")}


def test_relative_imports_keep_working_under_src() -> None:
    edges = graph(
        {
            "src/pkg/__init__.py": "",
            "src/pkg/core.py": CORE,
            "src/pkg/user.py": "from .core import work\n\ndef use():\n    return work()\n",
        }
    )

    assert called_from(edges, "src/pkg/user.py", "use") == {("src/pkg/core.py", "work")}


def test_an_empty_init_is_what_makes_a_package_of_a_nested_directory() -> None:
    edges = graph(
        {
            "services/api/pkg/__init__.py": "",
            "services/api/pkg/core.py": CORE,
            "services/api/pkg/user.py": USER,
        }
    )

    assert called_from(edges, "services/api/pkg/user.py", "use") == {
        ("services/api/pkg/core.py", "work")
    }


def test_each_project_of_a_monorepo_gets_its_own_package() -> None:
    edges = graph(
        {
            "one/src/common/__init__.py": "",
            "one/src/common/core.py": CORE,
            "one/src/common/user.py": USER.replace("pkg.core", "common.core"),
            "two/src/common/__init__.py": "",
            "two/src/common/core.py": CORE,
            "two/src/common/user.py": USER.replace("pkg.core", "common.core"),
        }
    )

    assert called_from(edges, "one/src/common/user.py", "use") == {
        ("one/src/common/core.py", "work")
    }
    assert called_from(edges, "two/src/common/user.py", "use") == {
        ("two/src/common/core.py", "work")
    }


def test_a_module_two_projects_have_is_not_picked_for_code_outside_both() -> None:
    edges = graph(
        {
            "one/src/common/__init__.py": "",
            "one/src/common/core.py": CORE,
            "two/src/common/__init__.py": "",
            "two/src/common/core.py": CORE,
            "tool.py": "from common.core import work\n\ndef use():\n    work()\n",
        }
    )

    assert called_from(edges, "tool.py", "use") == set()


@pytest.mark.parametrize(
    "folder", ["examples/demo", "docs/src", "tests/data/src", "vendor/src", "examples/src"]
)
def test_a_copy_kept_as_an_example_or_fixture_does_not_stand_for_the_real_package(
    folder: str,
) -> None:
    edges = graph(
        {
            f"{folder}/flask/__init__.py": "def Flask():\n    return 1\n",
            "app.py": "from flask import Flask\n\ndef make():\n    return Flask()\n",
        }
    )

    assert called_from(edges, "app.py", "make") == set()


def test_code_next_to_an_example_package_does_reach_it() -> None:
    edges = graph(
        {
            "examples/demo/shop/__init__.py": "def buy():\n    return 1\n",
            "examples/demo/run.py": "from shop import buy\n\ndef main():\n    buy()\n",
        }
    )

    assert called_from(edges, "examples/demo/run.py", "main") == {
        ("examples/demo/shop/__init__.py", "buy")
    }


def test_the_top_of_the_repository_still_wins_for_code_there() -> None:
    edges = graph(
        {
            "pkg/__init__.py": "",
            "pkg/core.py": CORE,
            "src/pkg/__init__.py": "",
            "src/pkg/core.py": CORE,
            "tests/test_core.py": USER,
        }
    )

    assert called_from(edges, "tests/test_core.py", "use") == {("pkg/core.py", "work")}


def test_a_stub_next_to_a_module_does_not_take_its_place() -> None:
    edges = graph(
        {
            "pkg/__init__.py": "",
            "pkg/core.py": CORE,
            "pkg/core.pyi": "def work() -> int: ...\n",
            "pkg/user.py": USER,
        }
    )

    assert called_from(edges, "pkg/user.py", "use") == {("pkg/core.py", "work")}


@pytest.mark.parametrize(
    ("path", "packages", "expected"),
    [
        ("top.py", set(), None),
        ("pkg/core.py", {"pkg"}, None),
        ("scripts/run.py", set(), None),
        ("src/pkg/core.py", {"src/pkg"}, ("src", True)),
        ("src/pkg/sub/core.py", {"src/pkg", "src/pkg/sub"}, ("src", True)),
        ("src/core.py", {"src"}, None),
        ("a/src/pkg/core.py", {"a/src/pkg"}, ("a/src", True)),
        ("lib/pkg/core.py", {"lib/pkg"}, ("lib", True)),
        ("x/pkg/core.py", {"x/pkg"}, ("x", False)),
        ("tests/data/src/m.py", set(), ("tests/data/src", False)),
    ],
)
def test_where_a_file_is_imported_from(
    path: str, packages: set[str], expected: tuple[str, bool] | None
) -> None:
    assert import_root(path, packages) == expected


# --- aliases ---------------------------------------------------------------------------


def test_a_name_for_a_method_of_an_object_stands_for_that_method() -> None:
    edges = graph(
        {
            "errors.py": """
                class Maker:
                    def call(self):
                        return 1

                _maker = Maker()
                call = _maker.call
                """,
            "user.py": """
                import errors

                def first():
                    errors.call()
                """,
            "other.py": """
                from errors import call

                def second():
                    call()
                """,
        }
    )

    assert called_from(edges, "user.py", "first") == {("errors.py", "Maker.call")}
    assert called_from(edges, "other.py", "second") == {("errors.py", "Maker.call")}


def test_another_name_for_a_class_or_function_stands_for_it() -> None:
    edges = graph(
        {
            "paths.py": """
                class LocalPath:
                    pass

                def build():
                    return 1

                local = LocalPath
                make = build
                again = make
                """,
            "user.py": """
                from paths import again, local

                def use():
                    local()
                    again()
                """,
        }
    )

    assert called_from(edges, "user.py", "use") == {
        ("paths.py", "LocalPath"),
        ("paths.py", "build"),
    }


def test_a_name_imported_and_given_another_name_is_followed() -> None:
    edges = graph(
        {
            "base.py": "def work():\n    return 1\n",
            "api.py": "import base\n\nrun = base.work\n",
            "user.py": "from api import run\n\ndef use():\n    run()\n",
        }
    )

    assert called_from(edges, "user.py", "use") == {("base.py", "work")}


def test_a_method_given_a_second_name_in_its_class() -> None:
    edges = graph(
        {
            "mod.py": """
                class Box:
                    def open_it(self):
                        return 1

                    unpack = open_it

                    def use(self):
                        return self.unpack()
                """,
        }
    )

    assert called_from(edges, "mod.py", "Box.use") == {("mod.py", "Box.open_it")}


@pytest.mark.parametrize(
    "assignment",
    [
        "thing = None",
        "thing = 3",
        "thing = 'text'",
        "thing = make_it()",
        "thing = outside.name",
        "thing = [1, 2]",
        "thing = a if b else c",
    ],
)
def test_a_variable_that_is_not_another_name_stays_itself(assignment: str) -> None:
    edges = graph({"mod.py": f"{assignment}\n\ndef use():\n    thing()\n"})

    assert called_from(edges, "mod.py", "use") == {("mod.py", "thing")}


def test_names_defined_in_terms_of_each_other_do_not_hang() -> None:
    edges = graph({"mod.py": "first = second\nsecond = first\n\ndef use():\n    first()\n"})

    assert called_from(edges, "mod.py", "use") == {("mod.py", "first")}


def test_a_name_that_shadows_itself_does_not_hang() -> None:
    edges = graph({"mod.py": "same = same\n\ndef use():\n    same()\n"})

    assert called_from(edges, "mod.py", "use") == {("mod.py", "same")}


def test_an_alias_of_an_attribute_the_class_does_not_have_stays_itself() -> None:
    edges = graph(
        {
            "mod.py": """
                class Maker:
                    pass

                _maker = Maker()
                call = _maker.missing

                def use():
                    call()
                """,
        }
    )

    assert called_from(edges, "mod.py", "use") == {("mod.py", "call")}


# --- what a call on a class, or on something unknown, reaches ---------------------------


def test_a_method_called_on_a_class_that_inherits_it() -> None:
    edges = graph(
        {
            "reports.py": """
                class Base:
                    @classmethod
                    def load(cls):
                        return cls()

                class Child(Base):
                    pass
                """,
            "user.py": "from reports import Child\n\ndef use():\n    Child.load()\n",
        }
    )

    assert called_from(edges, "user.py", "use") == {("reports.py", "Base.load")}


@pytest.mark.parametrize("method", ["append", "update", "pop", "strip", "join", "seek", "get"])
def test_a_builtin_method_on_something_unknown_is_not_guessed(method: str) -> None:
    edges = graph(
        {
            "report.py": f"class Report:\n    def {method}(self):\n        return 1\n",
            "user.py": f"def use(items):\n    items.{method}()\n",
        }
    )

    assert called_from(edges, "user.py", "use") == set()


def test_a_name_only_this_project_uses_is_still_a_guess_worth_making() -> None:
    edges = graph(
        {
            "report.py": "class Report:\n    def summarize(self):\n        return 1\n",
            "user.py": "def use(thing):\n    thing.summarize()\n",
        }
    )

    assert called_from(edges, "user.py", "use") == {("report.py", "Report.summarize")}
    assert {edge.confidence for edge in edges} == {"name"}


def test_a_builtin_name_is_still_found_when_the_type_is_known() -> None:
    edges = graph(
        {
            "report.py": "class Report:\n    def append(self):\n        return 1\n",
            "user.py": """
                from report import Report

                def use(report: Report):
                    report.append()
                """,
        }
    )

    assert called_from(edges, "user.py", "use") == {("report.py", "Report.append")}
