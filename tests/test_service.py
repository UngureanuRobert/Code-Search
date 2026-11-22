"""The search service against the real PostgreSQL and Qdrant, with stand-in models.

A small repository is indexed and its history stored under throwaway names;
the service then answers the same calls the web page makes.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import text

from codesearch import store
from codesearch.answering import Answer, Claim, ClaimListener, Source
from codesearch.api import create_app
from codesearch.config import Settings, get_settings
from codesearch.history import update_history
from codesearch.indexer import index_repository
from codesearch.llm import ModelError
from codesearch.search import Followed
from codesearch.service import (
    AnswerError,
    IssueView,
    NotConfiguredError,
    Service,
    SourceView,
    UnknownRepositoryError,
    UnknownSymbolError,
)
from conftest import CountingEmbedder, RepoBuilder, require_services

pytestmark = pytest.mark.integration

SHOP = """\
def price(amount):
    return amount


class Shop:
    def pay(self, amount):
        return price(amount)

    def refund(self, amount):
        return -amount
"""
APP = """\
from shop import price


def checkout(amount):
    return price(amount)


def nightly_report():
    return checkout(0)
"""


class WordReranker:
    """Prefers texts that contain one word."""

    name = "word"

    def __init__(self, word: str) -> None:
        self.word = word

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(self.word in text) for text in texts]


@dataclass
class World:
    """An indexed repository and a service looking at it."""

    name: str
    commits: list[str]
    settings: Settings
    service: Service
    loads: list[str] = field(default_factory=list)
    """Every model the service has loaded, by name."""
    asked: list[tuple[str, int]] = field(default_factory=list)
    """Every question that reached the language model, with how many sources it was given."""
    chains: list[Followed] = field(default_factory=list)
    """For each of them, which of the first sources it was told came from following calls."""


@pytest.fixture
def world(repo: RepoBuilder) -> Iterator[World]:
    require_services()
    tag = uuid.uuid4().hex[:8]
    name = f"shop-{tag}"
    embedder = CountingEmbedder(f"fake-{tag}")
    settings = get_settings().model_copy(
        update={
            "qdrant_collection": f"test_chunks_{tag}",
            "qdrant_history_collection": f"test_history_{tag}",
            "embedding_model": embedder.name,
            "reranker_model": "word",
            "anthropic_api_key": None,
            # Whatever this machine is set up to answer with must not decide a test.
            "answer_provider": "anthropic",
        }
    )
    engine = store.get_engine()
    qdrant = QdrantClient(url=settings.qdrant_url)
    first = repo.commit({"shop.py": SHOP, "app.py": APP, "README.md": "# Shop\n"}, "Add the shop")
    second = repo.commit(
        {"shop.py": SHOP.replace("price(amount)\n", "price(amount) + 1\n")},
        "Charge a zebra fee (#7)",
    )
    index_repository(
        repo.root,
        "HEAD",
        name,
        embedder=embedder,
        engine=engine,
        qdrant=qdrant,
        collection=settings.qdrant_collection,
    )
    update_history(
        repo.root,
        "HEAD",
        name,
        embedder=embedder,
        engine=engine,
        qdrant=qdrant,
        collection=settings.qdrant_history_collection,
    )
    found = World(name, [first, second], settings, service=None)  # type: ignore[arg-type]

    def load_embedder(model: str) -> CountingEmbedder:
        found.loads.append(model)
        return embedder

    def load_reranker(model: str) -> WordReranker:
        found.loads.append(model)
        return WordReranker("refund")

    def answer(
        question: str,
        sources: Sequence[Source],
        followed: Followed,
        listener: ClaimListener | None,
    ) -> Answer:
        found.asked.append((question, len(sources)))
        found.chains.append(followed)
        if question == "unreachable":
            raise ModelError("could not reach the model")
        if listener is not None:
            listener.claim(Claim("It is charged in pay [1].", 1))
        return Answer(
            "It is charged in pay [1].", True, (sources[0],), (9,), "claude-test", 4000, 200, 0.02
        )

    found.service = Service(
        settings,
        engine=engine,
        qdrant=qdrant,
        load_embedder=load_embedder,
        load_reranker=load_reranker,
        answerer=answer,
    )
    try:
        yield found
    finally:
        with engine.begin() as connection:
            for table in ("snapshots", "commits", "issues", "histories"):
                connection.execute(text(f"DELETE FROM {table} WHERE repo = :repo"), {"repo": name})
            connection.execute(
                text("DELETE FROM embeddings WHERE model = :model"), {"model": embedder.name}
            )
        for collection in (settings.qdrant_collection, settings.qdrant_history_collection):
            if qdrant.collection_exists(collection):
                qdrant.delete_collection(collection)


def names(stages: object) -> list[str]:
    return [name for name, _ in stages.items()]  # type: ignore[attr-defined]


def test_the_repository_is_listed_with_the_size_of_its_index_and_history(world: World) -> None:
    (listed,) = [repo for repo in world.service.repositories() if repo.name == world.name]

    assert listed.commit == world.commits[-1]
    assert (listed.files, listed.commits) == (3, 2)
    assert listed.chunks >= 3


def test_a_search_by_name_loads_no_model(world: World) -> None:
    results, stages = world.service.search(world.name, "Shop.pay", mode="symbol")

    assert world.loads == []
    assert names(stages) == ["symbol search", "load text"]
    assert results[0].path == "shop.py"
    assert results[0].symbol in ("Shop", "Shop.pay")
    assert "def pay(self, amount):" in results[0].text


def test_a_full_search_times_every_stage_and_loads_the_models_once(world: World) -> None:
    question = "how is money given back to a customer"
    results, stages = world.service.search(world.name, question, mode="rerank", limit=5)

    assert sorted(world.loads) == sorted([world.settings.embedding_model, "word"])
    # Each model is loaded where it is first needed, and timed apart from that step.
    assert names(stages) == [
        "classify",
        "symbol search",
        "keyword search",
        "load models",
        "embed question",
        "vector search",
        "fusion",
        "rerank",
        "load text",
    ]
    assert all(milliseconds >= 0 for _, milliseconds in stages.items())
    # The stand-in reranker likes the word "refund": the chunk that has it leads.
    assert "refund" in results[0].text

    _, again = world.service.search(world.name, question, mode="rerank", limit=5)
    assert "load models" not in names(again)
    assert len(world.loads) == 2

    _, keyword_only = world.service.search(world.name, "refund", mode="keyword")
    assert names(keyword_only) == ["keyword search", "load text"]


def test_an_answer_marks_the_sources_it_cites_and_reports_its_cost(world: World) -> None:
    answer, stages = world.service.ask(world.name, "where is the fee charged?")

    assert world.asked == [("where is the fee charged?", len(answer.sources))]
    assert answer.text == "It is charged in pay [1]."
    assert [(source.number, source.cited) for source in answer.sources][:2] == [
        (1, True),
        (2, False),
    ]
    assert answer.rejected == (9,)
    assert answer.cost == 0.02  # what the model said it cost, passed on unchanged
    assert names(stages)[-1] == "answer"
    assert "rerank" in names(stages)
    # Nothing in the question names two definitions, so nothing was followed.
    assert world.chains == [Followed()]
    assert not any(source.followed for source in answer.sources)


def test_an_answer_about_a_chain_of_calls_is_given_the_chain_first(world: World) -> None:
    question = "How does `nightly_report` end up calling `price`?"
    answer, stages = world.service.ask(world.name, question)

    followed = [source for source in answer.sources if source.followed]
    assert [(source.number, source.result.symbol) for source in followed] == [
        (1, "nightly_report"),
        (2, "checkout"),  # in between, and nowhere in the question
        (3, "price"),
    ]
    assert world.chains == [
        Followed(3, "chain", (("nightly_report", "checkout", "price"),))
    ]  # and the model is told which those are
    assert "follow calls" in names(stages)


class Watcher:
    """Writes down what it is told while an answer comes together."""

    def __init__(self) -> None:
        self.told: list[tuple[str, object]] = []

    def stage(self, name: str, milliseconds: float) -> None:
        self.told.append(("stage", name))

    def sources(self, sources: Sequence[SourceView]) -> None:
        self.told.append(("sources", [(view.number, view.cited) for view in sources]))

    def claim(self, claim: Claim) -> None:
        self.told.append(("claim", claim.text))

    def restart(self) -> None:
        self.told.append(("restart", None))


def test_whoever_waits_for_an_answer_is_told_how_it_comes_along(world: World) -> None:
    watcher = Watcher()
    answer, stages = world.service.ask(world.name, "where is the fee charged?", listener=watcher)

    kinds = [kind for kind, _ in watcher.told]
    # Every stage as it ends, the sources before the model is asked, its claims as written.
    # A stage that runs twice (loading the embedder, then the reranker) is told twice.
    told_stages = [name for kind, name in watcher.told if kind == "stage"]
    assert list(dict.fromkeys(told_stages)) == names(stages)
    assert told_stages.count("load models") == 2
    assert kinds.index("sources") < kinds.index("claim") < len(kinds) - 1
    assert watcher.told[-1] == ("stage", "answer")
    (listed,) = [value for kind, value in watcher.told if kind == "sources"]
    assert listed == [(source.number, False) for source in answer.sources]  # cited: not yet
    assert ("claim", "It is charged in pay [1].") in watcher.told


def test_a_search_by_name_does_not_wait_while_the_models_are_busy(world: World) -> None:
    # Another request is reranking, say, and holds the models for as long as that takes.
    busy = threading.Event()
    release = threading.Event()

    def other_request() -> None:
        with world.service._models:
            busy.set()
            release.wait(10)

    holder = threading.Thread(target=other_request)
    holder.start()
    busy.wait(5)
    try:
        started = time.perf_counter()
        results, stages = world.service.search(world.name, "Shop.pay", mode="symbol")
        assert time.perf_counter() - started < 5
        assert results[0].path == "shop.py"
        assert "wait for models" not in names(stages)

        # A search that needs a model takes its turn, and says how long it queued.
        waited: list[list[str]] = []
        searching = threading.Thread(
            target=lambda: waited.append(
                names(world.service.search(world.name, "refund", mode="semantic")[1])
            )
        )
        searching.start()
        time.sleep(0.2)
        assert waited == []  # still waiting for its turn
    finally:
        release.set()
        holder.join()
    searching.join(10)
    assert waited
    assert "wait for models" in waited[0]


def test_a_model_api_failure_becomes_a_message_fit_to_show(world: World) -> None:
    with pytest.raises(AnswerError, match="could not reach the model"):
        world.service.ask(world.name, "unreachable")


def test_without_an_api_key_asking_is_refused_before_any_search(world: World) -> None:
    keyless = Service(world.settings, load_embedder=lambda name: CountingEmbedder(name))

    assert world.service.can_answer
    assert not keyless.can_answer
    with pytest.raises(NotConfiguredError):
        keyless.ask(world.name, "where is the fee charged?")


def test_a_local_model_that_is_not_there_is_reported_before_any_search(world: World) -> None:
    # Port 9 is the "discard" port: nothing answers there.
    settings = world.settings.model_copy(
        update={"answer_provider": "ollama", "ollama_url": "http://127.0.0.1:9"}
    )
    embedder = CountingEmbedder(world.settings.embedding_model)
    free = Service(settings, load_embedder=lambda name: embedder)

    assert free.can_answer  # nothing has to be set for a free model to be the one that answers
    assert (free.answer_model, free.answer_local) == ("qwen2.5-coder:3b", True)
    with pytest.raises(NotConfiguredError, match="Ollama, which is not running"):
        free.ask(world.name, "where is the fee charged?")
    assert embedder.embedded == []  # the question was not even searched for


def test_impact_follows_callers_of_callers(world: World) -> None:
    found, stages = world.service.impact(world.name, "price", depth=3)

    assert found.definitions == (("shop.py", "price"),)
    assert [
        (item.path, item.qualname, item.depth, item.confidence) for item in found.dependents
    ] == [
        ("shop.py", "Shop.pay", 1, "local"),  # a call in the same file
        ("app.py", "checkout", 1, "import"),  # a call through an import
        ("app.py", "nightly_report", 2, "import"),  # a caller of a caller
    ]
    assert found.dependents[2].via == "checkout"
    assert names(stages) == ["load graph", "follow references"]

    direct, _ = world.service.impact(world.name, "price", depth=1)
    assert [item.qualname for item in direct.dependents] == ["Shop.pay", "checkout"]
    with pytest.raises(UnknownSymbolError, match="no definition named 'Nope'"):
        world.service.impact(world.name, "Nope")
    with pytest.raises(UnknownRepositoryError):
        world.service.impact("no-such-repository", "price")


def test_changes_by_name_and_by_words(world: World) -> None:
    first, second = world.commits
    by_name, stages = world.service.changes(world.name, "Shop.pay", mode="symbol")

    assert [commit.sha for commit in by_name] == [second, first]
    assert world.loads == []
    assert names(stages) == ["symbol search", "load text"]
    assert by_name[0].subject == "Charge a zebra fee (#7)"
    assert by_name[0].pr_number == 7
    assert by_name[0].files == (("shop.py", ("Shop.pay",)),)
    assert by_name[0].authored_at.tzinfo is not None

    by_words, _ = world.service.changes(world.name, "zebra", mode="keyword")
    assert [commit.sha for commit in by_words] == [second]

    # A bare name is answered from the table whatever the mode: still no model.
    best_mode, stages = world.service.changes(world.name, "Shop.pay", mode="rerank")
    assert [commit.sha for commit in best_mode] == [second, first]
    assert world.loads == []
    assert names(stages) == ["symbol search", "load text"]

    with pytest.raises(UnknownRepositoryError, match="no history is stored"):
        world.service.changes("no-such-repository", "zebra")


def test_a_change_comes_with_its_pull_request_the_issues_it_names_and_its_link(
    world: World, repo: RepoBuilder
) -> None:
    first, second = world.commits
    repo.git("remote", "add", "origin", "https://github.com/acme/shop.git")
    rows = [
        {
            "number": number,
            "is_pull_request": number == 7,
            "title": title,
            "body": "",
            "state": "closed",
            "created_at": datetime(2024, 1, 1, tzinfo=UTC),
            "updated_at": datetime(2024, 1, 2, tzinfo=UTC),
            "closed_at": None,
            "url": f"https://github.com/acme/shop/issues/{number}",
        }
        for number, title in ((7, "Charge a fee for zebras"), (3, "Zebras ride for free"))
    ]
    with world.service._engine.begin() as connection:
        store.upsert_issues(connection, world.name, rows)
        store.replace_commit_issues(
            connection, world.name, [{"sha": second, "number": 7}, {"sha": second, "number": 3}]
        )

    found, _ = world.service.changes(world.name, "Shop.pay", mode="symbol")

    newest, oldest = found
    assert newest.pr_title == "Charge a fee for zebras"
    assert newest.issues == (
        IssueView(
            3, "Zebras ride for free", "https://github.com/acme/shop/issues/3", "closed", False
        ),
    )
    assert newest.url == f"https://github.com/acme/shop/commit/{second}"
    assert (oldest.pr_title, oldest.issues) == (None, ())
    assert oldest.url == f"https://github.com/acme/shop/commit/{first}"


def test_examples_are_made_from_the_repository_s_own_names_and_history(world: World) -> None:
    found = world.service.examples(world.name)

    assert found.impact[0] == "price"
    assert found.search[0] == "price"
    assert found.ask[0] == "How does nightly_report end up calling price?"
    assert "What is price for, and where is it used?" in found.ask
    assert found.history == ("Shop.pay", "shop.py", "Why was Shop.pay changed?")
    with pytest.raises(UnknownRepositoryError):
        world.service.examples("no-such-repository")


def test_the_real_service_answers_through_the_http_api(world: World) -> None:
    client = TestClient(create_app({}, backend=world.service))

    info = client.get("/api/info").json()
    assert world.name in [repo["name"] for repo in info["repositories"]]
    assert info["can_answer"] is True

    search = client.post("/api/search", json={"repo": world.name, "query": "pay", "mode": "symbol"})
    assert search.status_code == 200
    assert search.json()["results"][0]["path"] == "shop.py"

    impact = client.post("/api/impact", json={"repo": world.name, "symbol": "price"})
    assert [item["qualname"] for item in impact.json()["dependents"]] == [
        "Shop.pay",
        "checkout",
        "nightly_report",
    ]

    changes = client.post(
        "/api/changes", json={"repo": world.name, "query": "Shop.pay", "mode": "symbol"}
    )
    assert [commit["sha"] for commit in changes.json()["commits"]] == world.commits[::-1]

    ask = client.post("/api/ask", json={"repo": world.name, "question": "where is the fee?"})
    assert ask.json()["answer"] == "It is charged in pay [1]."
    assert ask.json()["cost_usd"] == 0.02

    missing = client.post("/api/search", json={"repo": "no-such-repository", "query": "pay"})
    assert missing.status_code == 404
