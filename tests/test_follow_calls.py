"""A question that names two definitions is answered with the calls that join them.

Uses the real PostgreSQL and Qdrant, a throwaway collection and a stand-in
embedder. What is asserted comes from the reference graph, never from an
order that a made-up embedding would decide.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from codesearch import store
from codesearch.search import Followed, Searcher
from conftest import RepoBuilder, require_services
from test_incremental import Sandbox

pytestmark = pytest.mark.integration

# Long enough to be cut into several chunks, with its one call on the last line.
BULK = (
    "from shop.orders import place\n\n\n"
    "def bulk(cart):\n"
    + "".join(f"    step_{n} = cart  # {'x' * 60}\n" for n in range(40))
    + "    return place(cart)\n"
)
BULK_CALL_LINE = BULK.count("\n")

FILES: dict[str, str | bytes | None] = {
    "shop/api.py": (
        "from shop.orders import place\n\n\n"
        'def checkout(cart):\n    """What the web layer calls."""\n    return place(cart)\n'
    ),
    "shop/orders.py": (
        "from shop.mail import send_receipt\n"
        "from shop.stock import release, reserve\n\n\n"
        "def place(cart):\n    order = list(cart)\n    return reserve(order)\n\n\n"
        "def cancel(order):\n    release(order)\n    send_receipt(order)\n"
        "    return release(order)\n"
    ),
    "shop/stock.py": (
        "def reserve(order):\n    return len(order)\n\n\n"
        "def release(order):\n    return -len(order)\n"
    ),
    "shop/mail.py": "def send_receipt(order):\n    return str(order)\n",
    "shop/bulk.py": BULK,
    # `thing` could be anything: the graph can only guess that this is Vault.archive.
    "shop/audit.py": "def audit(thing):\n    return thing.archive()\n",
    "shop/vault.py": "class Vault:\n    def archive(self):\n        return True\n",
    "tests/test_api.py": (
        "from shop.api import checkout\n\n\n"
        "def test_checkout_reserves():\n    assert checkout([1]) == 1\n"
    ),
}


@pytest.fixture
def sandbox() -> Iterator[Sandbox]:
    require_services()
    box = Sandbox()
    try:
        yield box
    finally:
        box.close()


@pytest.fixture
def searcher(sandbox: Sandbox, repo: RepoBuilder) -> Searcher:
    sandbox.index(repo, repo.commit(FILES), "shop")
    with sandbox.engine.connect() as connection:
        snapshot = store.find_snapshot(connection, f"shop-{sandbox.tag}")
    assert snapshot is not None
    return Searcher(
        engine=sandbox.engine,
        qdrant=sandbox.qdrant,
        collection=sandbox.collection,
        snapshot_id=snapshot.id,
        embedder=sandbox.embedder,
    )


def places(searcher: Searcher, query: str) -> list[tuple[str, str | None]]:
    return [(hit.path, hit.symbol) for hit in searcher.chain(query, 6)]


def test_the_function_in_between_is_found_though_the_question_does_not_name_it(
    searcher: Searcher,
) -> None:
    assert places(searcher, "How does a call to `checkout` end up calling `reserve`?") == [
        ("shop/api.py", "checkout"),
        ("shop/orders.py", "place"),
        ("shop/stock.py", "reserve"),
    ]


def test_the_chain_is_in_call_order_whichever_end_the_question_names_first(
    searcher: Searcher,
) -> None:
    assert places(searcher, "What leads to `reserve` when `checkout` runs?") == [
        ("shop/api.py", "checkout"),
        ("shop/orders.py", "place"),
        ("shop/stock.py", "reserve"),
    ]


def test_a_question_about_one_function_gets_what_it_calls_in_call_order(
    searcher: Searcher,
) -> None:
    hits, followed = searcher.sources("What happens when `cancel` is called?", 6)

    assert followed == Followed(3, "calls", (("cancel", "release", "send_receipt"),))
    assert [(hit.path, hit.symbol) for hit in hits[:3]] == [
        ("shop/orders.py", "cancel"),
        ("shop/stock.py", "release"),  # called twice, shown once, where it is first called
        ("shop/mail.py", "send_receipt"),
    ]
    assert len({hit.chunk_id for hit in hits}) == len(hits) == 6


def test_what_a_function_calls_is_not_offered_when_it_is_unclear_which_function(
    searcher: Searcher,
) -> None:
    # No calls at all, two names, a name that is not a definition, no name.
    assert searcher.callees("What does `reserve` do?", 6) == []
    assert searcher.callees("How do `cancel` and `place` differ?", 6) == []
    assert searcher.callees("What happens when `refund` is called?", 6) == []
    assert searcher.callees("what happens when an order is cancelled", 6) == []
    # A guess by name is not shown as something the function calls.
    assert searcher.callees("What happens when `audit` is called?", 6) == []


def test_a_chain_between_two_names_wins_over_what_one_of_them_calls(searcher: Searcher) -> None:
    _, followed = searcher.sources("How does a call to `checkout` end up calling `reserve`?", 6)

    assert followed == Followed(3, "chain", (("checkout", "place", "reserve"),))


def test_nothing_is_followed_without_two_names_joined_by_calls(searcher: Searcher) -> None:
    assert places(searcher, "How does `checkout` work?") == []
    assert places(searcher, "how is an order placed and its stock reserved") == []
    assert places(searcher, "Does `checkout` ever reach `send_receipt`?") == []
    assert places(searcher, "Does `checkout` call `no_such_function`?") == []


def test_a_guess_by_name_is_not_followed(searcher: Searcher) -> None:
    # The graph has this edge, as a guess. A chain built on it would present
    # the guess as how the code runs.
    assert places(searcher, "How does `audit` end up calling `Vault.archive`?") == []


def test_a_long_caller_is_shown_at_the_part_that_makes_the_call(searcher: Searcher) -> None:
    first = searcher.chain("How does `bulk` end up calling `reserve`?", 6)[0]

    assert (first.path, first.symbol) == ("shop/bulk.py", "bulk")
    assert first.start_line <= BULK_CALL_LINE <= first.end_line
    assert first.start_line > 4  # not the part with the `def` line


def test_a_chain_from_a_test_is_followed_when_the_question_names_the_test(
    searcher: Searcher,
) -> None:
    found = places(searcher, "How does `test_checkout_reserves` end up calling `place`?")

    assert found == [
        ("tests/test_api.py", "test_checkout_reserves"),
        ("shop/api.py", "checkout"),
        ("shop/orders.py", "place"),
    ]


def test_the_sources_of_an_answer_start_with_the_chain_and_keep_room_for_the_search(
    searcher: Searcher,
) -> None:
    hits, followed = searcher.sources("How does a call to `checkout` end up calling `reserve`?", 5)

    assert followed == Followed(3, "chain", (("checkout", "place", "reserve"),))
    assert [hit.symbol for hit in hits[:3]] == ["checkout", "place", "reserve"]
    assert len(hits) == 5
    assert len({hit.chunk_id for hit in hits}) == 5  # the chain is not repeated after itself


def test_a_question_without_a_chain_gets_the_search_results_unchanged(searcher: Searcher) -> None:
    query = "how is an order placed and its stock reserved"

    assert searcher.sources(query, 5) == (searcher.hybrid(query, 5, rerank=True), Followed())
