from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from codesearch import api
from codesearch.api import create_app
from codesearch.config import Settings
from codesearch.service import (
    AnswerError,
    AnswerResult,
    ChangeResult,
    CodeResult,
    DependentView,
    ImpactResult,
    Mode,
    NotConfiguredError,
    Repository,
    SourceView,
    UnknownRepositoryError,
    UnknownSymbolError,
)
from codesearch.timing import Stages


def ok() -> None:
    return None


def down() -> None:
    raise ConnectionError("connection to db.internal:5432 refused, password=hunter2")


def test_health_is_ok_when_every_service_answers() -> None:
    client = TestClient(create_app({"postgres": ok, "qdrant": ok, "redis": ok}))
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "services": {"postgres": "ok", "qdrant": "ok", "redis": "ok"},
    }


def test_health_is_503_and_names_the_service_that_is_down() -> None:
    client = TestClient(create_app({"postgres": ok, "qdrant": down, "redis": ok}))
    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "services": {"postgres": "ok", "qdrant": "unavailable", "redis": "ok"},
    }


def test_health_does_not_leak_error_details() -> None:
    client = TestClient(create_app({"postgres": down}))
    body = client.get("/health").text

    assert "hunter2" not in body
    assert "db.internal" not in body


@pytest.fixture
def clean_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run from an empty directory, so no .env file or variable supplies a value."""
    monkeypatch.chdir(tmp_path)
    for name in ("DATABASE_URL", "QDRANT_URL", "REDIS_URL"):
        monkeypatch.delenv(f"CODESEARCH_{name}", raising=False)


@pytest.mark.usefixtures("clean_environment")
def test_settings_default_to_the_compose_services() -> None:
    settings = Settings()

    assert settings.database_url.endswith("@127.0.0.1:5432/codesearch")
    assert settings.qdrant_url == "http://127.0.0.1:6333"
    assert settings.redis_url == "redis://127.0.0.1:6379/0"


@pytest.mark.usefixtures("clean_environment")
def test_settings_can_be_overridden_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODESEARCH_QDRANT_URL", "http://qdrant.example:6333")

    assert Settings().qdrant_url == "http://qdrant.example:6333"


# --- the calls the web page makes ---------------------------------------------------------


def timed(*names: str) -> Stages:
    stages = Stages()
    for name in names:
        with stages.measure(name):
            pass
    return stages


RESULT = CodeResult("pkg/a.py", 3, 9, "definition", "f", 0.9, "def f():\n    return 1\n")


class FakeBackend:
    """Stands in for the search service: records what it was asked and answers from memory."""

    answer_model = "claude-test"

    def __init__(self, can_answer: bool = True, answer_local: bool = False) -> None:
        self.can_answer = can_answer
        self.answer_local = answer_local
        self.calls: list[tuple[Any, ...]] = []

    def repositories(self) -> list[Repository]:
        return [Repository("httpx", "a" * 40, 89, 1512, 1499)]

    def search(
        self, repo: str, query: str, mode: Mode = "rerank", limit: int = 10
    ) -> tuple[list[CodeResult], Stages]:
        self.calls.append(("search", repo, query, mode, limit))
        if repo == "missing":
            raise UnknownRepositoryError("'missing' is not indexed")
        return [RESULT], timed("classify", "keyword search")

    def ask(self, repo: str, question: str, sources: int = 8) -> tuple[AnswerResult, Stages]:
        self.calls.append(("ask", repo, question))
        if not self.can_answer:
            raise NotConfiguredError("answers need ANTHROPIC_API_KEY to be set")
        if question == "fail":
            raise AnswerError("the Anthropic API returned an error (HTTP 529)")
        answer = AnswerResult(
            text="It returns one [1].",
            answered=True,
            sources=(SourceView(1, True, RESULT, True), SourceView(2, False, RESULT)),
            rejected=(7,),
            model="claude-test",
            input_tokens=5000,
            output_tokens=250,
            cost=0.025,
        )
        return answer, timed("rerank", "answer")

    def impact(self, repo: str, symbol: str, depth: int = 3) -> tuple[ImpactResult, Stages]:
        self.calls.append(("impact", repo, symbol, depth))
        if symbol == "Nope":
            raise UnknownSymbolError("no definition named 'Nope' in 'httpx'")
        found = ImpactResult(
            definitions=(("pkg/a.py", "f"),),
            dependents=(
                DependentView("pkg/b.py", "g", 1, "import", "f", 12),
                DependentView("pkg/c.py", "h", 2, "name", "g", 30),
            ),
        )
        return found, timed("load graph", "follow references")

    def changes(
        self, repo: str, query: str, mode: Mode = "rerank", limit: int = 10
    ) -> tuple[list[ChangeResult], Stages]:
        self.calls.append(("changes", repo, query, mode, limit))
        commit = ChangeResult(
            sha="b" * 40,
            authored_at=datetime(2024, 11, 28, 10, 30, tzinfo=UTC),
            author="Someone",
            subject="Fix f (#12)",
            pr_number=12,
            pr_url="https://github.com/acme/demo/pull/12",
            files=(("pkg/a.py", ("f",)), ("README.md", ())),
            score=0.7,
        )
        return [commit], timed("symbol search")


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def client(backend: FakeBackend) -> TestClient:
    return TestClient(create_app({}, backend=backend))


def test_info_lists_what_is_indexed_and_whether_questions_can_be_answered(
    client: TestClient,
) -> None:
    body = client.get("/api/info").json()

    assert body["repositories"] == [
        {"name": "httpx", "commit": "a" * 40, "files": 89, "chunks": 1512, "commits": 1499}
    ]
    assert body["can_answer"] is True
    assert body["answer_model"] == "claude-test"
    assert body["answer_local"] is False
    assert 0 < body["typical_answer_cost_usd"] < 1


def test_a_local_answer_model_is_announced_as_free() -> None:
    client = TestClient(create_app({}, backend=FakeBackend(answer_local=True)))
    body = client.get("/api/info").json()

    assert (body["can_answer"], body["answer_local"]) == (True, True)
    assert body["typical_answer_cost_usd"] == 0.0


def test_search_returns_results_with_their_text_and_the_time_of_each_stage(
    client: TestClient, backend: FakeBackend
) -> None:
    response = client.post("/api/search", json={"repo": "httpx", "query": "  send a request  "})
    body = response.json()

    assert response.status_code == 200
    assert backend.calls == [("search", "httpx", "send a request", "rerank", 10)]
    assert body["results"] == [
        {
            "path": "pkg/a.py",
            "start_line": 3,
            "end_line": 9,
            "kind": "definition",
            "symbol": "f",
            "score": 0.9,
            "text": "def f():\n    return 1\n",
        }
    ]
    assert [entry["stage"] for entry in body["timings"]] == ["classify", "keyword search"]
    assert all(entry["ms"] >= 0 for entry in body["timings"])
    assert body["total_ms"] == pytest.approx(sum(e["ms"] for e in body["timings"]), abs=0.02)
    assert body["tests_left_out"] is True


@pytest.mark.parametrize(
    ("query", "mode"),
    [
        ("AsyncClient", "rerank"),  # a bare name: its definition is wanted wherever it is
        ("which test covers sending a request", "rerank"),
        ("send a request", "semantic"),  # the single modes search everything
        ("send a request", "keyword"),
    ],
)
def test_search_says_when_test_files_were_not_left_out(
    client: TestClient, query: str, mode: str
) -> None:
    body = client.post("/api/search", json={"repo": "httpx", "query": query, "mode": mode}).json()

    assert body["tests_left_out"] is False


def test_search_passes_on_the_mode_and_the_limit(client: TestClient, backend: FakeBackend) -> None:
    client.post("/api/search", json={"repo": "httpx", "query": "f", "mode": "symbol", "limit": 3})

    assert backend.calls == [("search", "httpx", "f", "symbol", 3)]


@pytest.mark.parametrize(
    "payload",
    [
        {"repo": "httpx", "query": ""},
        {"repo": "httpx", "query": "   "},
        {"repo": "httpx", "query": "x" * 501},
        {"repo": "httpx", "query": "f", "limit": 0},
        {"repo": "httpx", "query": "f", "limit": 51},
        {"repo": "httpx", "query": "f", "mode": "telepathy"},
        {"repo": "../etc", "query": "f"},
        {"repo": "", "query": "f"},
        {"query": "f"},
    ],
)
def test_a_malformed_search_is_refused_before_it_reaches_the_service(
    client: TestClient, backend: FakeBackend, payload: dict[str, Any]
) -> None:
    assert client.post("/api/search", json=payload).status_code == 422
    assert backend.calls == []


def test_an_unknown_repository_is_a_404_with_a_plain_message(client: TestClient) -> None:
    response = client.post("/api/search", json={"repo": "missing", "query": "f"})

    assert response.status_code == 404
    assert response.json() == {"detail": "'missing' is not indexed"}


def test_an_answer_comes_with_its_sources_marked_as_cited_or_not(client: TestClient) -> None:
    body = client.post("/api/ask", json={"repo": "httpx", "question": "What does f do?"}).json()

    assert body["answer"] == "It returns one [1]."
    assert body["answered"] is True
    assert [(source["number"], source["cited"]) for source in body["sources"]] == [
        (1, True),
        (2, False),
    ]
    # Whether a source is a step of a chain of calls travels with it.
    assert [source["followed"] for source in body["sources"]] == [True, False]
    assert body["sources"][0]["path"] == "pkg/a.py"
    assert body["rejected"] == [7]
    assert (body["input_tokens"], body["output_tokens"], body["cost_usd"]) == (5000, 250, 0.025)
    assert [entry["stage"] for entry in body["timings"]] == ["rerank", "answer"]


def test_asking_without_an_api_key_is_a_503_and_info_says_so_beforehand() -> None:
    client = TestClient(create_app({}, backend=FakeBackend(can_answer=False)))

    assert client.get("/api/info").json()["can_answer"] is False
    response = client.post("/api/ask", json={"repo": "httpx", "question": "What does f do?"})
    assert response.status_code == 503
    assert response.json() == {"detail": "answers need ANTHROPIC_API_KEY to be set"}


def test_a_failure_of_the_model_api_is_a_502(client: TestClient) -> None:
    response = client.post("/api/ask", json={"repo": "httpx", "question": "fail"})

    assert response.status_code == 502
    assert response.json() == {"detail": "the Anthropic API returned an error (HTTP 529)"}


def test_impact_lists_dependents_and_counts_the_guesses(
    client: TestClient, backend: FakeBackend
) -> None:
    body = client.post("/api/impact", json={"repo": "httpx", "symbol": "f", "depth": 2}).json()

    assert backend.calls == [("impact", "httpx", "f", 2)]
    assert body["definitions"] == [{"path": "pkg/a.py", "qualname": "f"}]
    assert body["dependents"][0] == {
        "path": "pkg/b.py",
        "qualname": "g",
        "depth": 1,
        "confidence": "import",
        "via": "f",
        "line": 12,
    }
    assert body["guesses"] == 1
    missing = client.post("/api/impact", json={"repo": "httpx", "symbol": "Nope"})
    assert missing.status_code == 404
    too_deep = client.post("/api/impact", json={"repo": "httpx", "symbol": "f", "depth": 11})
    assert too_deep.status_code == 422


def test_changes_lists_commits_with_what_each_one_changed(
    client: TestClient, backend: FakeBackend
) -> None:
    request = {"repo": "httpx", "query": "f", "mode": "symbol"}
    body = client.post("/api/changes", json=request).json()

    assert backend.calls == [("changes", "httpx", "f", "symbol", 10)]
    assert body["commits"] == [
        {
            "sha": "b" * 40,
            "authored_at": "2024-11-28T10:30:00Z",
            "author": "Someone",
            "subject": "Fix f (#12)",
            "pr_number": 12,
            "pr_url": "https://github.com/acme/demo/pull/12",
            "files": [
                {"path": "pkg/a.py", "definitions": ["f"]},
                {"path": "README.md", "definitions": []},
            ],
            "score": 0.7,
        }
    ]
    assert [entry["stage"] for entry in body["timings"]] == ["symbol search"]


def test_the_built_page_is_served_next_to_the_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: FakeBackend
) -> None:
    (tmp_path / "index.html").write_text("<!doctype html><title>codesearch</title>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app.js").write_text("console.log('hi')")
    monkeypatch.setattr(api, "get_settings", lambda: Settings(web_dir=tmp_path))
    client = TestClient(create_app({}, backend=backend))

    assert "<title>codesearch</title>" in client.get("/").text
    assert client.get("/assets/app.js").text == "console.log('hi')"
    # A browser must ask for the entry page again each time, or it would keep
    # showing the page from before the last build. The files it names carry a
    # hash of their content and can be kept.
    assert client.get("/").headers["cache-control"] == "no-cache"
    assert client.get("/index.html").headers["cache-control"] == "no-cache"
    assert "immutable" in client.get("/assets/app.js").headers["cache-control"]
    # The page does not shadow the API, and the API does not answer for the page.
    assert client.get("/api/info").json()["answer_model"] == "claude-test"
    assert client.get("/health").status_code == 200
    assert client.get("/api/nothing-here").status_code == 404


def test_without_a_built_page_the_api_works_all_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: FakeBackend
) -> None:
    monkeypatch.setattr(api, "get_settings", lambda: Settings(web_dir=tmp_path / "not-built"))
    client = TestClient(create_app({}, backend=backend))

    assert client.get("/").status_code == 404
    assert client.get("/api/info").status_code == 200


def test_stages_add_up_and_keep_the_order_they_first_ran_in() -> None:
    stages = Stages()
    with stages.measure("vector search"):
        pass
    with stages.measure("fusion"):
        pass
    with stages.measure("vector search"):  # a second lookup counts towards the same stage
        pass
    with pytest.raises(ValueError, match="boom"), stages.measure("rerank"):
        raise ValueError("boom")

    names = [name for name, _ in stages.items()]
    assert names == ["vector search", "fusion", "rerank"]  # a stage that failed still took time
    assert stages.total == pytest.approx(sum(ms for _, ms in stages.items()))


def test_a_stage_inside_another_is_not_counted_twice() -> None:
    stages = Stages()
    started = time.perf_counter()
    with stages.measure("embed question"):
        time.sleep(0.02)
        with stages.measure("load models"):  # the model is loaded when first needed
            time.sleep(0.05)
    elapsed = 1000 * (time.perf_counter() - started)
    times = dict(stages.items())

    assert list(times) == ["load models", "embed question"]
    assert times["load models"] >= 50
    assert times["embed question"] < times["load models"]  # its own 20 ms, not 70
    assert stages.total == pytest.approx(elapsed, abs=5)
