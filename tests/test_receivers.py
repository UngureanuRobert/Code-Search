"""What a variable holds, read off the code around a call on it."""

from __future__ import annotations

from textwrap import dedent

from codesearch.analysis import analyze


def receivers(code: str) -> dict[str, str | None]:
    """Per call, as written, what its variable was found to hold."""
    result = analyze(dedent(code).lstrip("\n").encode(), "python")
    return {reference.name: reference.receiver for reference in result.references}


def test_an_annotated_parameter_holds_an_instance_of_its_annotation() -> None:
    assert receivers(
        """
        def handle(request: Request, url: "URL", proxy: httpx.Proxy | None = None,
                   auth: typing.Optional[Auth] = None, limits: Optional[Limits] = None):
            request.read()
            url.join("x")
            proxy.close()
            auth.flow()
            limits.check()
        """
    ) == {
        "request.read": "Request()",
        "url.join": "URL()",
        "proxy.close": "httpx.Proxy()",
        "auth.flow": "Auth()",
        "limits.check": "Limits()",
    }


def test_an_annotation_that_does_not_name_classes_says_nothing() -> None:
    assert receivers(
        """
        def handle(items: list[Item], either: A | list[B], anything, *rest: Item, **named: Item):
            items.append(1)
            either.go()
            anything.go()
            rest.count(1)
            named.get("x")
        """
    ) == {
        "items.append": None,
        "either.go": None,
        "anything.go": None,
        "rest.count": None,
        "named.get": None,
    }


def test_a_variable_holds_what_the_call_that_made_it_returns() -> None:
    found = receivers(
        """
        def run(url):
            client = httpx.Client(timeout=3)
            response = client.get(url)
            body: Body = response.parse()
            client.close()
            response.read()
            body.text()
        """
    )

    assert found["client.close"] == "httpx.Client()"
    # `response` is described through `client`, so nothing local is left to look up.
    assert found["response.read"] == "httpx.Client().get()"
    # An annotation is a statement of intent and wins over the value assigned.
    assert found["body.text"] == "Body()"
    # The calls that create the variables are calls on names, not on variables.
    assert found["httpx.Client"] is None


def test_with_and_await_are_seen_through() -> None:
    found = receivers(
        """
        async def run(url):
            with httpx.Client() as client, open("log") as log:
                client.get(url)
            async with httpx.AsyncClient() as http:
                reply = await http.get(url)
                reply.json()
        """
    )

    assert found["client.get"] == "httpx.Client(with)"
    assert found["http.get"] == "httpx.AsyncClient(with)"
    assert found["reply.json"] == "httpx.AsyncClient(with).get()"


def test_a_name_holds_what_was_bound_to_it_last_before_the_call() -> None:
    assert receivers(
        """
        def run(client, url: URL, things):
            client.get(url)
            client = httpx.Client()
            client.get("again")
            url = url.copy_with(path="/")
            url.join("x")
            reply = make()
            reply.read()
            reply = None
            reply.close()
            total = Counter()
            total += 1
            total.most_common()
        """
    ) == {
        "client.get": "httpx.Client()",  # the second one; the first is listed under the same name
        "httpx.Client": None,
        "url.copy_with": "URL()",  # the right-hand side is read before `url` is bound again
        "url.join": "URL().copy_with()",
        "make": None,
        "reply.read": "make()",
        "reply.close": None,
        "Counter": None,
        "total.most_common": None,
    }


def test_a_binding_that_says_nothing_leaves_the_name_unknown() -> None:
    assert receivers(
        """
        def run(client, things, pair):
            client.get("x")
            for item in things:
                item.run()
            first, second = pair
            first.go()
            try:
                pass
            except Failure as error:
                error.explain()
        """
    ) == {
        "client.get": None,
        "item.run": None,
        "first.go": None,
        "error.explain": None,
    }


def test_a_binding_under_an_if_or_in_a_loop_adds_an_alternative() -> None:
    found = receivers(
        """
        def run(fast, things, stream: Reader):
            if fast:
                stream = Writer()
            stream.close()
            node = Start()
            for thing in things:
                node.visit(thing)
                node = Later()
            other = Start()
            while things:
                other = Later()
                other.go()
        """
    )

    assert found["stream.close"] == "Reader()|Writer()"  # the `if` may not have been taken
    assert found["node.visit"] == "Later()|Start()"  # `Later()` from the round before
    assert found["other.go"] == "Later()"  # bound just above, every time round


def test_names_bound_together_and_one_of_two_values() -> None:
    found = receivers(
        """
        def run(fast, other: Other):
            headers, stream = encode(fast)
            stream.close()
            left, right = Reader(), other
            left.pull()
            right.go()
            client = Quick() if fast else self.careful
            client.get("x")
            same = client
            same.get("y")
            if (match := PATTERN.search(fast)):
                match.group(0)
        """
    )

    assert found["stream.close"] == "encode()[1]"  # the second item of what `encode` returns
    assert found["left.pull"] == "Reader()"
    assert found["right.go"] == "Other()"
    assert found["client.get"] == "Quick()|self.careful"
    assert found["same.get"] == "Quick()|self.careful"
    assert found["match.group"] == "PATTERN.search()"


def test_an_isinstance_test_says_what_a_name_or_an_attribute_holds() -> None:
    found = receivers(
        """
        def run(thing, other, request: Request, kind):
            assert isinstance(request.stream, AsyncStream), "not async"
            request.stream.aclose()
            if isinstance(thing, (Reader, Writer)):
                thing.pull()
            elif isinstance(thing, Detached):
                thing.shut()
            thing.sync()
            if not isinstance(other, Reader):
                return None
            other.shut()
            request = make()
            request.stream.read()
            if not isinstance(kind, Reader):
                log("no reader")
            kind.pull()
        """
    )

    assert found["request.stream.aclose"] == "AsyncStream()"
    assert found["thing.pull"] == "Reader()|Writer()"
    assert found["thing.shut"] == "Detached()"
    assert found["thing.sync"] is None  # past the `if`, it may be anything again
    assert found["other.shut"] == "Reader()"  # anything else has returned by now
    # `request` was replaced, so what the assert said of its stream no longer holds.
    assert found["request.stream.read"] == "make().stream"
    assert found["kind.pull"] is None  # that `if` does not leave


def test_a_comprehension_and_a_lambda_have_names_of_their_own() -> None:
    found = receivers(
        """
        def run(stream: Reader, streams, client: Client):
            [stream.shut() for stream in streams]
            later = lambda stream: stream.sync()
            first = [client.get(name) for name in streams]
            stream.pull()
            client = None
            return lambda: client.close()
        """
    )

    assert found["stream.shut"] is None
    assert found["stream.sync"] is None
    assert found["client.get"] == "Client()"
    assert found["stream.pull"] == "Reader()"
    # A lambda runs when it is called: by then `client` may be either.
    assert found["client.close"] is None


def test_a_name_that_may_hold_one_of_several_classes_lists_them() -> None:
    found = receivers(
        """
        def run(stream: Reader | Writer | None, other: typing.Union[A, "B"], fast):
            stream.close()
            other.go()
            if fast:
                client = Quick()
            else:
                client = Careful()
            client.get("x")
        """
    )

    assert found["stream.close"] == "Reader()|Writer()"  # None is nothing to call on
    assert found["other.go"] == "A()|B()"
    assert found["client.get"] == "Careful()|Quick()"


def test_too_many_alternatives_say_nothing() -> None:
    found = receivers(
        """
        def run(thing: A | B | C | D | E | F | G):
            thing.go()
        """
    )

    assert found["thing.go"] is None


def test_binding_the_same_thing_twice_is_still_one_thing() -> None:
    found = receivers(
        """
        def run(fast):
            if fast:
                client = httpx.Client()
            else:
                client = httpx.Client()
            client.get("x")
        """
    )

    assert found["client.get"] == "httpx.Client()"


def test_only_a_few_calls_are_followed_and_a_local_is_never_called() -> None:
    found = receivers(
        """
        def run():
            a = Start()
            b = a.one()
            c = b.two()
            d = c.three()
            factory = pick()
            made = factory()
            c.use()
            d.use()
            made.use()
        """
    )

    assert found["c.use"] == "Start().one().two()"
    assert found["d.use"] is None  # four calls deep: too far to trust
    assert found["made.use"] is None  # what `factory()` returns depends on what `pick()` gave


def test_a_nested_function_keeps_its_own_names() -> None:
    found = receivers(
        """
        def outer(request: Request):
            def inner(request):
                request.read()
            reply = Reply()
            request.close()
            return inner
        """
    )

    assert found["request.read"] is None  # the inner parameter says nothing
    assert found["request.close"] == "Request()"


def test_module_level_variables_count_too() -> None:
    found = receivers(
        """
        client = httpx.Client()
        client.get("x")
        """
    )

    assert found["client.get"] == "httpx.Client()"


def test_a_call_on_an_attribute_is_described_as_that_attribute() -> None:
    found = receivers(
        """
        class Service:
            def __init__(self, stream: ByteStream):
                self._stream = stream
                self._pool = Pool(size=4)

            def run(self, request: Request):
                self._stream.close()
                self._pool.release()
                self.unknown.go()
                self.plain()
                request.url.host.lower()
                self._pool = Other()
                self._pool.release_all()
        """
    )

    # What the class says its attributes hold is worked out for the whole
    # repository: a base class or a property may be what says it.
    assert found["self._stream.close"] == "self._stream"
    assert found["self._pool.release"] == "self._pool"
    assert found["self.unknown.go"] == "self.unknown"
    assert found["self.plain"] is None  # a method of the class itself: nothing to describe
    assert found["request.url.host.lower"] == "Request().url.host"
    assert found["self._pool.release_all"] == "Other()"  # assigned just above


def test_what_an_attribute_holds_is_read_from_all_methods_of_the_class() -> None:
    result = analyze(
        dedent(
            """
            class Service:
                headers: Headers
                cache: Cache

                def __init__(self, stream: ByteStream, flag=False):
                    self._stream = stream
                    self._transport = self._pick_transport(flag)
                    self._pool = Pool(size=4)
                    self.cache = build_cache()
                    self.mixed = First()
                    self.loose = flag
                    self.url = URL(flag) if flag else URL()
                    first, self.odd = pair()

                def reset(self):
                    self.mixed = Second()
                    self.same = self._pool
            """
        )
        .lstrip("\n")
        .encode(),
        "python",
    )

    assert {a.name: a.holds for a in result.attributes} == {
        "_stream": "ByteStream()",  # what the parameter was annotated as
        "_transport": "self._pick_transport()",
        "_pool": "Pool()",
        "headers": "Headers()",
        "cache": "Cache()",  # declared on the class: that wins over what is assigned
        "mixed": "First()|Second()",  # two methods assign two things: it holds one of them
        "url": "URL()",
        "same": "self._pool",
    }  # nothing describes what `loose` and `odd` are given


def test_what_each_class_says_about_its_attributes_is_kept_for_other_files() -> None:
    result = analyze(
        dedent(
            """
            class Reply:
                status: int
                cache: Cache

                def __init__(self, stream: Reader | Writer | None, raw):
                    self.headers = Headers(raw)
                    self.stream = stream
                    self.raw = raw

                def reset(self):
                    self.stream = Detached()

            class Other:
                def __init__(self):
                    self.reply = Reply(None, None)
            """
        )
        .lstrip("\n")
        .encode(),
        "python",
    )

    assert [(a.owner, a.name, a.holds) for a in result.attributes] == [
        ("Reply", "cache", "Cache()"),
        ("Reply", "headers", "Headers()"),
        ("Reply", "status", "int()"),
        # One of three things: what the parameter may be, or what `reset` puts there.
        ("Reply", "stream", "Detached()|Reader()|Writer()"),
        ("Other", "reply", "Reply()"),
    ]  # `raw` is assigned something nothing describes, so nothing is said about it


def test_super_calls_and_other_chains_get_no_receiver() -> None:
    found = receivers(
        """
        class Child(Base):
            def run(self, other: Other):
                value = super().make()
                value.use()
                other.thing().more()
        """
    )

    assert found["super.make"] is None
    assert found["value.use"] is None
