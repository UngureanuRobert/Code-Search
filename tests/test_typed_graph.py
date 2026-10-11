"""Calls on a variable are resolved through what the variable holds."""

from __future__ import annotations

from textwrap import dedent

from codesearch.analysis import analyze
from codesearch.graph import Edge, FileFacts, dependents, resolve

# Two classes with a method of the same name, so that a name alone settles nothing.
LIBRARY = {
    "web/__init__.py": """
        from .client import Client, anything, open_client, session
        from .models import Reply, Request
        """,
    "web/models.py": """
        import typing

        T = typing.TypeVar("T")

        class Headers:
            def get(self, key):
                return key

        class Message:
            def read(self):
                return b""

        class Request(Message):
            def get(self, key):
                return key

        class Reader:
            def shut(self):
                return None

            def pull(self):
                return b""

        class Writer:
            def sync(self):
                return None

            def pull(self):
                return b""

        class Detached(Reader, Writer):
            pass

        Anything = typing.Union[Reader, Writer]

        class Reply(Message):
            def __init__(self, stream: "Reader | Writer | None" = None):
                self._headers = Headers()
                self.extras = Headers()
                self.stream = stream

            def detach(self):
                self.stream = Detached()

            def finish(self):
                self.stream.shut()
                self.stream.pull()

            @property
            def headers(self) -> Headers:
                return self._headers

            def json(self):
                return {}

            def same(self: T) -> T:
                return self
        """,
    "web/client.py": """
        import typing
        from contextlib import contextmanager

        from .models import Reply, Request

        class Pool:
            def get(self, key):
                return key

        class Entered:
            def get(self, key):
                return key

        class Client:
            def __init__(self, pool: "Pool | None" = None):
                self._pool = pool
                self._last: typing.Optional[Reply] = None

            def get(self, url) -> Reply:
                self._pool.get(url)
                return Reply()

            async def aget(self, url) -> Reply:
                return Reply()

            @contextmanager
            def stream(self, url) -> typing.Iterator[Reply]:
                yield Reply()

            def last(self):
                return self._last.json()

            @property
            def pool(self) -> Pool:
                return self._pool

            def warm(self):
                return self.pool.get("warm")

            def close(self):
                return None

        class Gate:
            def __enter__(self) -> Entered:
                return Entered()

            def get(self, key):
                return key

        def open_client() -> Client:
            return Client()

        def anything():
            return Client()

        @contextmanager
        def session() -> typing.Iterator[Client]:
            yield Client()
        """,
}

USES = {
    "use/direct.py": """
        import web
        from web.client import Gate, Client as C

        def made_here(url):
            client = web.Client()
            return client.get(url)

        def annotated(request: web.Request, quoted: "C", maybe: C | None = None):
            request.get("a")
            request.read()
            quoted.close()
            maybe.close()

        def through_a_function(url):
            client = web.open_client()
            reply = client.get(url)
            reply.json()
            return reply.headers.get("x")

        async def awaited(url):
            client = web.Client()
            reply = await client.aget(url)
            return reply.json()

        def in_a_with(url):
            with web.Client() as client:
                client.get(url)
            with web.session() as managed:
                managed.close()
            with web.Client().stream(url) as never:
                never.json()
            with Gate() as entered:
                entered.get("k")

        def streamed(url):
            client = web.Client()
            with client.stream(url) as reply:
                reply.json()
        """,
    "use/unsure.py": """
        import web
        from web.models import T

        def no_annotation(url):
            client = web.anything()
            client.close()

        def not_a_class(value: T):
            value.json()

        def not_defined_there():
            thing = web.Client.missing()
            thing.close()

        def hidden(web: web.Request):
            web.get("a")
        """,
    "use/attributes.py": """
        import io

        import web
        from web.models import Anything, Reader, Reply, Writer

        def reads_an_attribute(reply: Reply):
            reply.extras.get("a")

        class Late(Reply):
            def peek(self):
                # Neither is assigned in this class: both come from `Reply`.
                self.extras.get("a")
                return self.stream.shut()

        def on_a_subclass(late: Late):
            late.extras.get("a")

        def one_of_two(stream: Reader | Writer):
            stream.shut()
            stream.sync()
            stream.pull()

        def one_of_them_is_elsewhere(stream: Reader | io.BytesIO | None):
            stream.shut()

        def an_alias_could_be_anything(stream: Reader | Anything):
            stream.shut()
        """,
}


def edges(*repositories: dict[str, str]) -> list[Edge]:
    facts = []
    for repository in repositories:
        for path, code in repository.items():
            analysis = analyze(dedent(code).lstrip("\n").encode(), "python")
            facts.append(
                FileFacts(
                    path,
                    analysis.symbols,
                    analysis.imports,
                    analysis.references,
                    analysis.attributes,
                )
            )
    return resolve(facts)


ALL = edges(LIBRARY, USES)


def targets(source: str) -> dict[str, str]:
    """Per definition that ``source`` calls, how that was worked out."""
    return {
        "::".join(edge.target): edge.confidence
        for edge in ALL
        if "::".join(edge.source) == source and edge.kind == "call"
    }


def test_a_call_on_a_variable_made_by_a_constructor_goes_to_that_class() -> None:
    # Four classes have a `get`; only what `client` holds says which one this is.
    assert targets("use/direct.py::made_here") == {
        "web/client.py::Client": "import",
        "web/client.py::Client.get": "typed",
    }


def test_a_call_on_an_annotated_parameter_goes_to_the_annotated_class() -> None:
    assert targets("use/direct.py::annotated") == {
        "web/models.py::Request.get": "typed",
        "web/models.py::Message.read": "typed",  # found on the base class
        "web/client.py::Client.close": "typed",  # `"C"` and `C | None`, through the alias
    }


def test_a_return_annotation_carries_the_type_on() -> None:
    assert targets("use/direct.py::through_a_function") == {
        "web/client.py::open_client": "import",
        "web/client.py::Client.get": "typed",
        "web/models.py::Reply.json": "typed",
        # `reply.headers` is a property that says what it returns
        "web/models.py::Headers.get": "typed",
    }


def test_an_awaited_call_gives_what_the_coroutine_declares() -> None:
    assert targets("use/direct.py::awaited") == {
        "web/client.py::Client": "import",
        "web/client.py::Client.aget": "typed",
        "web/models.py::Reply.json": "typed",
    }


def test_a_with_statement_binds_what_the_context_manager_gives() -> None:
    assert targets("use/direct.py::in_a_with") == {
        "web/client.py::Client": "import",
        "web/client.py::Client.get": "typed",  # the object itself, by convention
        "web/client.py::session": "import",
        "web/client.py::Client.close": "typed",  # Iterator[Client] from a generator
        "web/client.py::Gate": "import",
        "web/client.py::Entered.get": "typed",  # __enter__ declares another class
        # `with web.Client().stream(url) as never`: a call on the result of a
        # call is not followed, so `never.json()` is the guess by name it was.
        "web/models.py::Reply.json": "name",
    }
    assert targets("use/direct.py::streamed") == {
        "web/client.py::Client": "import",
        "web/client.py::Client.stream": "typed",
        "web/models.py::Reply.json": "typed",
    }


def test_attributes_of_self_are_typed_from_the_whole_class() -> None:
    assert targets("web/client.py::Client.get") == {
        "web/client.py::Pool.get": "typed",  # self._pool = pool, and pool: "Pool | None"
        "web/models.py::Reply": "import",
    }
    assert targets("web/client.py::Client.last") == {"web/models.py::Reply.json": "typed"}


def test_an_attribute_of_another_class_is_followed_through_what_that_class_assigns() -> None:
    # `reply.extras` is no property: `Reply.__init__` assigns it a `Headers`.
    assert targets("use/attributes.py::reads_an_attribute") == {
        "web/models.py::Headers.get": "typed"
    }
    # ...and a subclass that says nothing about it has it from its base.
    assert targets("use/attributes.py::on_a_subclass") == {"web/models.py::Headers.get": "typed"}


def test_a_variable_that_holds_one_of_several_classes_resolves_only_where_they_agree() -> None:
    assert targets("use/attributes.py::one_of_two") == {
        "web/models.py::Reader.shut": "typed",  # only `Reader` has a `shut`
        "web/models.py::Writer.sync": "typed",  # only `Writer` has a `sync`
        # both have a `pull`, and which one runs depends on what arrives: no claim
    }
    # `Reply.stream` is a parameter that may be either, or a `Detached`, which is both.
    assert targets("web/models.py::Reply.finish") == {"web/models.py::Reader.shut": "typed"}


def test_a_class_from_elsewhere_among_the_alternatives_is_left_out() -> None:
    assert targets("use/attributes.py::one_of_them_is_elsewhere") == {
        "web/models.py::Reader.shut": "typed"
    }


def test_an_alias_among_the_alternatives_means_nothing_is_claimed() -> None:
    # `Anything` is a name of this repository that is not a class. `shut`
    # exists once, so the call stays the guess by name it would have been.
    assert targets("use/attributes.py::an_alias_could_be_anything") == {
        "web/models.py::Reader.shut": "name"
    }


def test_an_attribute_of_self_may_be_a_property_or_come_from_a_base_class() -> None:
    assert targets("web/client.py::Client.warm") == {"web/client.py::Pool.get": "typed"}
    assert targets("use/attributes.py::Late.peek") == {
        "web/models.py::Headers.get": "typed",
        "web/models.py::Reader.shut": "typed",
    }


def test_what_cannot_be_known_is_not_claimed() -> None:
    # No return annotation: `close` exists once, so this stays the guess it was.
    assert targets("use/unsure.py::no_annotation") == {
        "web/client.py::anything": "import",
        "web/client.py::Client.close": "name",
    }
    # A type variable is not a class, and three classes have a `json`... one, here.
    assert targets("use/unsure.py::not_a_class") == {"web/models.py::Reply.json": "name"}
    # `Client.missing` does not exist; settling for `Client` would invent a type.
    assert targets("use/unsure.py::not_defined_there") == {
        "web/client.py::Client": "import",
        "web/client.py::Client.close": "name",
    }


def test_a_local_name_hides_an_import_of_the_same_name() -> None:
    assert targets("use/unsure.py::hidden") == {"web/models.py::Request.get": "typed"}


def test_a_typed_link_ranks_between_a_certain_one_and_a_guess() -> None:
    found = dependents(ALL, [("web/client.py", "Client.close")], depth=1)

    assert [("::".join(item.node), item.confidence) for item in found] == [
        ("use/direct.py::annotated", "typed"),
        ("use/direct.py::in_a_with", "typed"),
        ("use/unsure.py::no_annotation", "name"),
        ("use/unsure.py::not_defined_there", "name"),
    ]
