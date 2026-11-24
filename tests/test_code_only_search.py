"""A question about how something works is answered from the code, not from its tests.

Uses the real PostgreSQL and Qdrant, a throwaway collection and a stand-in
embedder. The repository is small enough for every chunk to be a candidate,
so what is asserted is what the search leaves out, never an order that a
made-up embedding would decide.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from qdrant_client import models
from sqlalchemy import text

from codesearch import store
from codesearch.languages import is_test_path
from codesearch.search import Searcher
from conftest import RepoBuilder, require_services
from test_incremental import Sandbox

pytestmark = pytest.mark.integration

FILES: dict[str, str | bytes | None] = {
    "shop/cart.py": (
        'def total(prices):\n    """The sum of the prices in a cart."""\n    return sum(prices)\n'
    ),
    "tests/test_cart.py": (
        "from shop.cart import total\n\n\n"
        "def test_total_adds_the_prices():\n    assert total([1, 2]) == 3\n"
    ),
    # A helper that only tests use, in a test directory inside the package.
    "shop/tests/helpers.py": "def cart_of_two_prices():\n    return [1, 2]\n",
}
IMPLEMENTATION = "shop/cart.py"
TESTS = {"tests/test_cart.py", "shop/tests/helpers.py"}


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


def paths(searcher: Searcher, query: str) -> set[str]:
    return {hit.path for hit in searcher.hybrid(query)}


def test_a_question_in_plain_words_is_answered_from_the_code_alone(searcher: Searcher) -> None:
    assert paths(searcher, "how is the sum of the prices in a cart computed") == {IMPLEMENTATION}


def test_naming_the_code_in_a_question_still_leaves_its_tests_out(searcher: Searcher) -> None:
    assert paths(searcher, "what does `total` return for an empty cart") == {IMPLEMENTATION}


def test_a_question_about_the_tests_gets_them(searcher: Searcher) -> None:
    assert paths(searcher, "which test checks the sum of the prices") >= TESTS


def test_a_bare_name_finds_its_definition_wherever_it_lives(searcher: Searcher) -> None:
    # Neither name says "test" in a way a sentence would; both live in test files.
    assert searcher.hybrid("test_total_adds_the_prices")[0].path == "tests/test_cart.py"
    assert searcher.hybrid("cart_of_two_prices")[0].path == "shop/tests/helpers.py"


def test_the_single_modes_search_everything(searcher: Searcher) -> None:
    # Only the combined search has an opinion about what the question wants.
    assert {hit.path for hit in searcher.keyword("total prices")} >= {
        IMPLEMENTATION,
        "tests/test_cart.py",
    }
    assert {hit.path for hit in searcher.semantic("total prices")} == {IMPLEMENTATION, *TESTS}


def test_the_database_tells_test_code_apart_as_the_search_does(sandbox: Sandbox) -> None:
    # A search by name puts tests last; it once did so only for `tests/` at the top.
    paths = [
        "tests/test_cart.py",
        "shop/tests/helpers.py",
        "shop/Testing/data.py",
        "shop/test_cart.py",
        "shop/cart_test.go",
        "conftest.py",
        "shop/tests.py",
        "test",
        "shop/cart.py",
        "shop/testimony.py",
        "shop/latest_tests.md",
        "contest.py",
        "shop/attest/cart.py",
        ".test_hidden",
        "shop/Test_cart.py",
    ]
    with sandbox.engine.connect() as connection:
        rows = connection.execute(
            text(
                f"SELECT p, {store.is_test_path_sql('p')} AS test "
                "FROM unnest(CAST(:paths AS text[])) AS p"
            ),
            {"paths": paths},
        )
        in_sql = {row.p: row.test for row in rows}

    assert in_sql == {path: is_test_path(path) for path in paths}
    assert sum(in_sql.values()) == 8  # both kinds are there to compare


def test_an_index_written_before_tests_were_marked_is_searched_whole(
    sandbox: Sandbox, searcher: Searcher
) -> None:
    # Such an index has no mark on any chunk. Search must keep working on it
    # as it did, until `codesearch index --full` writes the marks.
    sandbox.qdrant.delete_payload(
        sandbox.collection,
        keys=["test"],
        points=models.Filter(
            must=[
                models.FieldCondition(
                    key="repo", match=models.MatchValue(value=f"shop-{sandbox.tag}")
                )
            ]
        ),
    )
    found = paths(searcher, "how is the sum of the prices in a cart computed")
    assert IMPLEMENTATION in found
    assert found & TESTS


def test_a_project_about_testing_answers_from_its_code_though_questions_say_test(
    sandbox: Sandbox, repo: RepoBuilder
) -> None:
    runner = "".join(f"def runtest_step_{n}():\n    return {n}\n\n" for n in range(25))
    commit = repo.commit(
        {
            "tool/runner.py": runner + "def run_a_test_case():\n    return 'ran the test'\n",
            "tests/test_runner.py": "def test_run_a_test_case():\n    assert True\n",
        }
    )
    sandbox.index(repo, commit, "tool")
    with sandbox.engine.connect() as connection:
        snapshot = store.find_snapshot(connection, f"tool-{sandbox.tag}")
    assert snapshot is not None
    searcher = Searcher(
        engine=sandbox.engine,
        qdrant=sandbox.qdrant,
        collection=sandbox.collection,
        snapshot_id=snapshot.id,
        embedder=sandbox.embedder,
    )

    assert searcher.wants_code_only("how is a test case run")
    assert {hit.path for hit in searcher.hybrid("how is a test case run")} == {"tool/runner.py"}
    assert not searcher.wants_code_only("which test checks the runner")
    assert "tests/test_runner.py" in {
        hit.path for hit in searcher.hybrid("which test checks the runner")
    }


def test_an_ordinary_project_still_takes_the_word_test_at_its_word(searcher: Searcher) -> None:
    assert not searcher.wants_code_only("how is this test set up")
    assert searcher.wants_code_only("how is the sum computed")
