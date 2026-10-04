from __future__ import annotations

from textwrap import dedent

from codesearch.analysis import analyze
from codesearch.domain import ReferenceKind


def references(code: str) -> list[tuple[str, str, int, str | None]]:
    result = analyze(dedent(code).lstrip("\n").encode(), "python")
    return [(r.name, r.kind.value, r.line, r.scope) for r in result.references]


def test_calls_are_recorded_with_the_scope_they_appear_in() -> None:
    assert references(
        """
        import os

        setup()

        def outer(x):
            helper(x)
            return os.path.join("a", x)

        class Service:
            retries = default_retries()

            def run(self):
                self.connect()
                return self.client.send(1)
        """
    ) == [
        ("setup", "call", 3, None),
        ("helper", "call", 6, "outer"),
        ("os.path.join", "call", 7, "outer"),
        ("default_retries", "call", 10, "Service"),
        ("self.connect", "call", 13, "Service.run"),
        ("self.client.send", "call", 14, "Service.run"),
    ]


def test_a_nested_function_owns_its_own_calls() -> None:
    assert references(
        """
        def outer():
            before()

            def inner():
                inside()

            after()
        """
    ) == [
        ("before", "call", 2, "outer"),
        ("inside", "call", 5, "outer.inner"),
        ("after", "call", 7, "outer"),
    ]


def test_base_classes_and_decorators_are_references_of_the_definition() -> None:
    assert references(
        """
        @register
        @app.command("go")
        class Child(Base, pkg.Mixin, metaclass=Meta):
            @property
            def value(self):
                return 1
        """
    ) == [
        ("register", "decorate", 3, "Child"),
        ("app.command", "decorate", 3, "Child"),
        ("Base", "inherit", 3, "Child"),
        ("pkg.Mixin", "inherit", 3, "Child"),
        ("property", "decorate", 5, "Child.value"),
    ]


def test_super_calls_keep_a_resolvable_name_and_other_call_chains_are_dropped() -> None:
    assert references(
        """
        class Child(Base):
            def __init__(self):
                super().__init__()
                make().run()
                items[0].close()
        """
    ) == [
        ("Base", "inherit", 1, "Child"),
        ("super.__init__", "call", 3, "Child.__init__"),
        ("make", "call", 4, "Child.__init__"),
    ]


def test_arguments_are_searched_for_calls_too() -> None:
    names = [name for name, _, _, _ in references("result = outer(inner(1), key=make())\n")]
    assert sorted(names) == ["inner", "make", "outer"]
    assert ReferenceKind.CALL.value == "call"
