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


def test_a_name_bound_in_more_than_one_way_holds_nothing_known() -> None:
    assert receivers(
        """
        def run(client, url: URL, things):
            client = httpx.Client()   # also a parameter without an annotation
            client.get(url)
            url = url.copy_with(path="/")   # an annotation and an assignment disagree
            url.join("x")
            reply = make()
            reply = None
            reply.read()
            for item in things:
                item.run()
            first, second = pair()
            first.go()
            total = Counter()
            total += 1
            total.most_common()
            try:
                pass
            except Failure as error:
                error.explain()
        """
    ) == {
        "httpx.Client": None,
        "client.get": None,
        "url.copy_with": None,
        "url.join": None,
        "make": None,
        "reply.read": None,
        "item.run": None,
        "pair": None,
        "first.go": None,
        "Counter": None,
        "total.most_common": None,
        "error.explain": None,
    }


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


def test_what_an_attribute_holds_is_read_from_all_methods_of_the_class() -> None:
    found = receivers(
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

            def reset(self):
                self.mixed = Second()

            def run(self):
                self._stream.close()
                self._transport.close()
                self._pool.release()
                self.headers.get("a")
                self.cache.clear()
                self.mixed.go()
                self.loose.go()
                self.unknown.go()
                self.plain()
        """
    )

    assert found["self._stream.close"] == "ByteStream()"  # what the parameter was annotated as
    assert found["self._transport.close"] == "self._pick_transport()"
    assert found["self._pool.release"] == "Pool()"
    assert found["self.headers.get"] == "Headers()"
    assert found["self.cache.clear"] == "Cache()"  # declared on the class: that wins
    # Two methods assign two different things: it holds one of them.
    assert found["self.mixed.go"] == "First()|Second()"
    assert found["self.loose.go"] is None
    assert found["self.unknown.go"] is None
    assert found["self.plain"] is None  # a method of the class itself: nothing to describe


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
