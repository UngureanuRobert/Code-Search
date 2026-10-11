"""What a variable holds depends on where in the function the call on it is made."""

from __future__ import annotations

from textwrap import dedent

from codesearch.analysis import analyze
from codesearch.graph import FileFacts, resolve

REPOSITORY = {
    "net/streams.py": """
        class Sync:
            def close(self):
                return None

            def __iter__(self):
                return iter(())

        class Async:
            def aclose(self):
                return None

            def __aiter__(self):
                return self

        class Bytes(Async, Sync):
            def __iter__(self):
                return iter(())

            def __aiter__(self):
                return self

        def encode(content) -> tuple[dict[str, str], Sync | Async]:
            return {}, Bytes()

        def several() -> "tuple[Sync, ...]":
            return (Sync(), Sync())

        def loose():
            return Sync(), Sync()
        """,
    "net/models.py": """
        from .streams import Async, Sync, encode

        class Parts:
            def changed(self) -> "Parts":
                return self

            def render(self):
                return ""

        def parse(text) -> Parts:
            return Parts()

        class URL:
            def __init__(self, text: "URL | str" = ""):
                if isinstance(text, URL):
                    self._parts = text._parts.changed()
                else:
                    self._parts = parse(text)

            def copy_with(self, **changes) -> "URL":
                return self

            def join(self, other) -> "URL":
                return self

            def key(self):
                return self._parts.render()

            def __eq__(self, other):
                if not isinstance(other, self.__class__):
                    return False
                return self.key() == other.key()

            @classmethod
            def build(cls, text):
                made = cls(text)
                made.key()
                return made

        class Timeout:
            def as_dict(self):
                return {}

        class Limits:
            def as_dict(self):
                return {}

        class Headers:
            def get(self, key):
                return key

        class Request:
            headers: Headers

            def __init__(self, url, stream: "Sync | Async | None" = None, params=None):
                self.url = URL(url) if params is None else URL(url + params)
                if stream is None:
                    headers, stream = encode(url)
                    self.stream = stream
                else:
                    self.stream = stream

            def get(self, key):
                return key

            def close(self):
                self.stream.close()

            def aclose(self):
                self.stream.aclose()
        """,
    "net/client.py": """
        from .models import URL, Limits, Request, Timeout
        from .streams import Async, Sync, encode, loose, several

        class Client:
            def __init__(self):
                self._timeout = Timeout()

            @property
            def timeout(self) -> Timeout:
                return self._timeout

            def limits(self) -> Limits:
                return Limits()

            def send(self, timeout=None):
                timeout = self.timeout if timeout is None else Timeout()
                timeout.as_dict()
                request = Request("u")
                request.url.join("x")
                request.headers.get("a")
                bound = self.limits
                bound.as_dict()

        def in_order(request: Request, flow, url: "URL | str"):
            request.close()
            request = next(flow)
            request.aclose()
            url = URL(url)
            url = url.copy_with(path="/")
            url.join("x")

        def unpacked(content):
            headers, stream = encode(content)
            stream.close()
            first, second = several()
            second.close()
            one, other = loose()
            one.close()
            left, right = Sync(), Async()
            right.aclose()

        def tested(request: Request, thing, other):
            assert isinstance(request.stream, Async)
            request.stream.__aiter__()
            if isinstance(thing, Sync):
                thing.close()
            thing.close()
            if not isinstance(other, (Sync, Async)):
                raise TypeError("not a stream")
            other.close()
            request.stream = make()
            request.stream.__aiter__()

        def round_a_loop(items):
            thing = Sync()
            for item in items:
                thing.close()
                thing = Request("u")
            thing.close()
            done = Sync()
            while items:
                done = Request("v")
                done.close()

        def names_of_their_own(stream: Sync, streams):
            [stream.close() for stream in streams]
            stream.close()
            return lambda stream: stream.close()

        def parts_of(url: URL):
            url._parts.render()
        """,
}


def typed(source: str) -> list[str]:
    """The definitions ``source`` calls through what a variable holds, in the order of the calls."""
    facts = []
    for path, code in REPOSITORY.items():
        analysis = analyze(dedent(code).lstrip("\n").encode(), "python")
        facts.append(
            FileFacts(
                path, analysis.symbols, analysis.imports, analysis.references, analysis.attributes
            )
        )
    found = [
        edge
        for edge in resolve(facts)
        if "::".join(edge.source) == source and edge.confidence == "typed"
    ]
    return ["::".join(edge.target) for edge in sorted(found, key=lambda edge: edge.line)]


def test_a_name_holds_what_was_last_bound_to_it_before_the_call() -> None:
    assert typed("net/client.py::in_order") == [
        "net/models.py::Request.close",  # still the parameter, annotated `Request`
        # `request.aclose()` after `request = next(flow)`: nothing says what it holds now
        "net/models.py::URL.copy_with",  # `url = URL(url)` hides the annotation `URL | str`
        "net/models.py::URL.join",  # and `copy_with` declares that it returns a `URL`
    ]


def test_names_bound_together_hold_the_items_of_what_was_returned() -> None:
    assert typed("net/client.py::unpacked") == [
        "net/streams.py::Sync.close",  # the second item of `tuple[dict, Sync | Async]`
        "net/streams.py::Sync.close",  # any item of `tuple[Sync, ...]`
        # `loose()` declares nothing, so `one.close()` is not claimed
        "net/streams.py::Async.aclose",  # left, right = Sync(), Async()
    ]


def test_one_of_two_values_and_an_attribute_that_is_read() -> None:
    assert typed("net/client.py::Client.send") == [
        # Either the property `timeout`, which declares a `Timeout`, or `Timeout()`.
        "net/models.py::Timeout.as_dict",
        # `Request.__init__` assigns `URL(...)` to `self.url` on both sides of an `if`-expression.
        "net/models.py::URL.join",
        "net/models.py::Headers.get",  # `headers: Headers`, declared on the class
        # `bound = self.limits` holds the method itself, not the `Limits` it returns.
    ]


def test_an_isinstance_test_says_what_a_name_holds_from_there_on() -> None:
    assert typed("net/client.py::tested") == [
        # `Bytes` has an `__aiter__` of its own, so the assert is what settles it.
        "net/streams.py::Async.__aiter__",
        "net/streams.py::Sync.close",  # inside `if isinstance(thing, Sync):`
        # after that `if`, `thing` may be anything again
        "net/streams.py::Sync.close",  # past `if not isinstance(...): raise`; only `Sync` has it
        # `request.stream = make()` replaces what the assert was about
    ]


def test_what_is_bound_further_down_a_loop_comes_round_again() -> None:
    assert typed("net/client.py::round_a_loop") == [
        # `thing` is a `Sync` the first time round and a `Request` after: both
        # have a `close`, so neither call on it is claimed.
        "net/models.py::Request.close",  # bound just above the call, in the same round
    ]


def test_a_comprehension_and_a_lambda_have_names_of_their_own() -> None:
    assert typed("net/client.py::names_of_their_own") == ["net/streams.py::Sync.close"]


def test_an_attribute_assigned_in_terms_of_itself_holds_what_the_rest_says() -> None:
    assert typed("net/client.py::parts_of") == ["net/models.py::Parts.render"]
    assert typed("net/models.py::URL.__init__") == ["net/models.py::Parts.changed"]
    assert typed("net/models.py::URL.key") == ["net/models.py::Parts.render"]


def test_an_instance_of_the_same_class_is_recognized() -> None:
    # `isinstance(other, self.__class__)`, and `made = cls(text)` in a class method.
    assert typed("net/models.py::URL.__eq__") == ["net/models.py::URL.key"]
    assert typed("net/models.py::URL.build") == ["net/models.py::URL.key"]


def test_an_attribute_holds_what_every_assignment_to_it_may_have_put_there() -> None:
    # `self.stream = stream` twice: once the item of a tuple, once the parameter.
    assert typed("net/models.py::Request.close") == ["net/streams.py::Sync.close"]
    assert typed("net/models.py::Request.aclose") == ["net/streams.py::Async.aclose"]
