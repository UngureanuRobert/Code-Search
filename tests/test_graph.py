from __future__ import annotations

from textwrap import dedent

from codesearch.analysis import analyze
from codesearch.graph import Edge, FileFacts, dependents, resolve

REPO = {
    "pkg/__init__.py": """
        from .core import run as run
        from .models import User
        """,
    "pkg/models.py": """
        class Base:
            def save(self):
                return True

        class User(Base):
            def rename(self, name):
                self.validate(name)
                return self.save()

            def validate(self, name):
                return bool(name)
        """,
    "pkg/core.py": """
        from . import helpers
        from .models import User

        def run():
            user = User()
            helpers.clean()
            user.rename("x")
            return finish()

        def finish():
            import json
            return json.dumps({})

        def tidy(record):
            return record.validate("x")
        """,
    "pkg/helpers.py": """
        def clean():
            return None
        """,
    "pkg/public.py": """
        from .helpers import *
        from .models import *
        """,
    "script.py": """
        import pkg.public
        from pkg.public import *

        def job():
            clean()
            return pkg.public.User()
        """,
    "app.py": """
        import pkg
        from pkg import run as go

        def main():
            go()
            return pkg.User()
        """,
}


def edges() -> list[Edge]:
    facts = []
    for path, code in REPO.items():
        analysis = analyze(dedent(code).lstrip("\n").encode(), "python")
        facts.append(FileFacts(path, analysis.symbols, analysis.imports, analysis.references))
    return resolve(facts)


def found(source: str, target: str) -> tuple[str, str] | None:
    """(kind, confidence) of the edge between two ``path::qualname`` names, if there is one."""
    for edge in edges():
        if "::".join(edge.source) == source and "::".join(edge.target) == target:
            return edge.kind, edge.confidence
    return None


def test_names_defined_in_the_same_file_resolve_locally() -> None:
    assert found("pkg/core.py::run", "pkg/core.py::finish") == ("call", "local")
    assert found("pkg/models.py::User", "pkg/models.py::Base") == ("inherit", "local")


def test_imports_are_followed_to_the_defining_file() -> None:
    assert found("pkg/core.py::run", "pkg/models.py::User") == ("call", "import")
    assert found("pkg/core.py::run", "pkg/helpers.py::clean") == ("call", "import")


def test_re_exports_through_a_package_are_followed() -> None:
    # `from pkg import run as go`: pkg/__init__.py only re-exports run from pkg/core.py.
    assert found("app.py::main", "pkg/core.py::run") == ("call", "import")
    assert found("app.py::main", "pkg/models.py::User") == ("call", "import")


def test_self_calls_resolve_to_the_class_or_to_a_base_class() -> None:
    assert found("pkg/models.py::User.rename", "pkg/models.py::User.validate") == ("call", "self")
    assert found("pkg/models.py::User.rename", "pkg/models.py::Base.save") == ("call", "inherited")


def test_a_method_on_an_unknown_object_is_a_guess_only_when_the_name_is_unique() -> None:
    # `record.validate("x")`: nothing says what `record` is, but only one `validate` exists.
    assert found("pkg/core.py::tidy", "pkg/models.py::User.validate") == ("call", "name")


def test_a_method_on_a_variable_whose_class_is_known_is_not_a_guess() -> None:
    # `user = User()` says what `user` holds; tests/test_typed_graph.py has the rest.
    assert found("pkg/core.py::run", "pkg/models.py::User.rename") == ("call", "typed")


def test_names_from_outside_the_repository_produce_no_edge() -> None:
    assert not [edge for edge in edges() if edge.target[1].startswith("dumps")]


def test_dependents_follow_the_graph_backwards_and_keep_the_weakest_confidence() -> None:
    result = dependents(edges(), [("pkg/models.py", "Base.save")], depth=3)
    summary = [("::".join(item.node), item.depth, item.confidence) for item in result]

    assert summary == [
        ("pkg/models.py::User.rename", 1, "inherited"),
        ("pkg/core.py::run", 2, "typed"),
        ("app.py::main", 3, "typed"),
    ]
    assert dependents(edges(), [("pkg/models.py", "Base.save")], depth=1) == result[:1]


def test_names_brought_in_by_a_star_import_are_followed() -> None:
    # pkg/public.py defines nothing: everything in it comes from `import *`.
    assert found("script.py::job", "pkg/helpers.py::clean") == ("call", "import")
    assert found("script.py::job", "pkg/models.py::User") == ("call", "import")
