from __future__ import annotations

import json
import threading
import time
from collections.abc import MutableMapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio
import pytest
from fastapi.testclient import TestClient

from codesearch import api
from codesearch.answering import Claim
from codesearch.api import create_app
from codesearch.config import PROJECT_DIR, Settings
from codesearch.repositories import (
    InvalidRepositoryError,
    Job,
    JobConflictError,
    NotIndexedError,
    RepositoryExistsError,
)
from codesearch.search import wants_code_only
from codesearch.service import (
    AnswerError,
    AnswerResult,
    AskListener,
    ChangeResult,
    CodeResult,
    DependentView,
    Examples,
    ImpactResult,
    IssueView,
    Mode,
    NotConfiguredError,
    Repository,
    SourceView,
    UnknownRepositoryError,
    UnknownSymbolError,
)
from codesearch.timing import Stages
from conftest import settings_alone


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
    """Run from an empty directory, with no variable that supplies a value."""
    monkeypatch.chdir(tmp_path)
    for name in ("DATABASE_URL", "QDRANT_URL", "REDIS_URL", "REPOS_DIR", "WEB_DIR"):
        monkeypatch.delenv(f"CODESEARCH_{name}", raising=False)


@pytest.mark.usefixtures("clean_environment")
def test_settings_default_to_the_compose_services() -> None:
    settings = settings_alone()  # and with no .env file either

    assert settings.database_url.endswith("@127.0.0.1:5432/codesearch")
    assert settings.qdrant_url == "http://127.0.0.1:6333"
    assert settings.redis_url == "redis://127.0.0.1:6379/0"


@pytest.mark.usefixtures("clean_environment")
def test_settings_can_be_overridden_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODESEARCH_QDRANT_URL", "http://qdrant.example:6333")

    assert settings_alone().qdrant_url == "http://qdrant.example:6333"


@pytest.mark.usefixtures("clean_environment")
def test_the_project_is_found_from_any_directory(tmp_path: Path) -> None:
    # Started from somewhere else, the server once served no page and read no .env.
    settings = settings_alone()

    assert (PROJECT_DIR / "pyproject.toml").is_file()
    assert settings.web_dir == PROJECT_DIR / "web" / "dist"
    assert settings.repos_dir == PROJECT_DIR / "repos"
    assert Settings.model_config["env_file"] == (PROJECT_DIR / ".env", ".env")
    # An absolute path is taken as it is.
    assert settings_alone(repos_dir=tmp_path).repos_dir == tmp_path
    assert settings_alone(repos_dir=Path("clones")).repos_dir == PROJECT_DIR / "clones"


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
    typical_answer_cost = 0.022

    def __init__(self, can_answer: bool = True, answer_local: bool = False) -> None:
        self.can_answer = can_answer
        self.answer_local = answer_local
        self.calls: list[tuple[Any, ...]] = []
        self.stopped = threading.Event()
        """Set when an answer in the making learnt that nobody reads it any more."""

    def repositories(self) -> list[Repository]:
        return [Repository("httpx", "a" * 40, 89, 1512, 1499)]

    def search(
        self, repo: str, query: str, mode: Mode = "rerank", limit: int = 10
    ) -> tuple[list[CodeResult], Stages]:
        self.calls.append(("search", repo, query, mode, limit))
        if repo == "missing":
            raise UnknownRepositoryError("'missing' is not indexed")
        return [RESULT], timed("classify", "keyword search")

    def leaves_tests_out(self, repo: str, query: str, mode: Mode) -> bool:
        return mode in ("hybrid", "rerank") and wants_code_only(query)

    def ask(
        self,
        repo: str,
        question: str,
        sources: int = 8,
        listener: AskListener | None = None,
    ) -> tuple[AnswerResult, Stages]:
        self.calls.append(("ask", repo, question))
        if not self.can_answer:
            raise NotConfiguredError("answers need ANTHROPIC_API_KEY to be set")
        if repo == "missing":
            raise UnknownRepositoryError("'missing' is not indexed")
        if question == "fail":
            raise AnswerError("the Anthropic API returned an error (HTTP 529)")
        stages = Stages(listener.stage if listener else None)
        with stages.measure("rerank"):
            pass
        if listener is not None:
            listener.sources([SourceView(1, False, RESULT, True), SourceView(2, False, RESULT)])
            listener.claim(Claim("It returns two [1].", 1))
            listener.restart()
            if question == "fail later":
                raise AnswerError("the Anthropic API returned an error (HTTP 529)")
            if question == "crash later":
                raise RuntimeError("password=hunter2 at db.internal")
            if question == "slow":
                # The model takes its time, telling nothing; then the reader leaves.
                time.sleep(0.3)
                try:
                    while True:
                        listener.claim(Claim("More.", None))
                        time.sleep(0.01)
                except Exception:
                    self.stopped.set()
                    raise
            if question == "pause":
                time.sleep(0.3)  # the model is quiet for a while
            listener.claim(Claim("It returns one [1].", 1))
        with stages.measure("answer"):
            pass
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
        return answer, stages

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
            pr_title="Fix f when it is given nothing",
            issues=(
                IssueView(
                    9, "f fails on None", "https://github.com/acme/demo/issues/9", "closed", False
                ),
            ),
            url="https://github.com/acme/demo/commit/" + "b" * 40,
        )
        return [commit], timed("symbol search")

    def _job(self, kind: Any, repo: str) -> Job:
        return Job(id=f"{kind}-1", kind=kind, repo=repo, created=1_700_000_000.0)

    def add_repository(self, url: str, name: str | None = None) -> Job:
        self.calls.append(("add", url, name))
        if not url.startswith("https://"):
            raise InvalidRepositoryError("Only https addresses can be added.")
        if name == "httpx":
            raise RepositoryExistsError("A repository named httpx is indexed already.")
        return self._job("add", name or url.rsplit("/", 1)[-1])

    def update_repository(self, repo: str) -> Job:
        self.calls.append(("update", repo))
        if repo == "missing":
            raise NotIndexedError("missing is not indexed.")
        if repo == "busy":
            raise JobConflictError("busy is busy: removing it is under way.")
        return self._job("update", repo)

    def read_history(self, repo: str) -> Job:
        self.calls.append(("history", repo))
        return self._job("history", repo)

    def remove_repository(self, repo: str) -> Job:
        self.calls.append(("remove", repo))
        return self._job("remove", repo)

    def jobs(self) -> list[Job]:
        running = Job(
            id="add-2",
            kind="add",
            repo="flask",
            state="running",
            stage="embedding code",
            done=64,
            total=900,
            created=1_700_000_000.0,
            started=1_700_000_001.0,
        )
        failed = Job(
            id="add-1",
            kind="add",
            repo="nope",
            state="failed",
            message="Could not clone https://github.com/acme/nope: repository not found",
            created=1_699_999_000.0,
            started=1_699_999_001.0,
            finished=1_699_999_002.0,
        )
        return [running, failed]

    def examples(self, repo: str) -> Examples:
        self.calls.append(("examples", repo))
        return Examples(("Client",), ("What does Client.send do, step by step?",), ("Client",), ())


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
        {
            "name": "httpx",
            "commit": "a" * 40,
            "files": 89,
            "chunks": 1512,
            "commits": 1499,
            "interrupted": False,
        }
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


def events(body: str) -> list[tuple[str, Any]]:
    """The server-sent events of a reply, as (event, data); comments left out."""
    found = []
    for block in body.split("\n\n"):
        lines = [line for line in block.splitlines() if line and not line.startswith(":")]
        if lines:
            fields = dict(line.split(": ", 1) for line in lines)
            found.append((fields["event"], json.loads(fields["data"])))
    return found


def test_an_answer_can_be_watched_as_it_comes_together(client: TestClient) -> None:
    response = client.post("/api/ask/stream", json={"repo": "httpx", "question": "What does f do?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    told = events(response.text)
    assert [kind for kind, _ in told] == [
        "stage",
        "sources",
        "claim",
        "restart",
        "claim",
        "stage",
        "done",
    ]
    assert told[0][1]["stage"] == "rerank"
    assert [source["followed"] for source in told[1][1]["sources"]] == [True, False]
    assert not any(source["cited"] for source in told[1][1]["sources"])  # not known yet
    assert told[2][1] == {"text": "It returns two [1].", "source": 1}
    # Last, exactly what /api/ask returns for the same question.
    whole = client.post("/api/ask", json={"repo": "httpx", "question": "What does f do?"}).json()
    done = told[-1][1]
    assert {key: value for key, value in done.items() if key not in ("timings", "total_ms")} == {
        key: value for key, value in whole.items() if key not in ("timings", "total_ms")
    }
    assert [entry["stage"] for entry in done["timings"]] == ["rerank", "answer"]


@pytest.mark.parametrize(
    ("question", "repo", "code"),
    [("fail", "httpx", 502), ("anything", "missing", 404)],
)
def test_a_question_that_cannot_be_asked_is_refused_before_any_event(
    client: TestClient, question: str, repo: str, code: int
) -> None:
    response = client.post("/api/ask/stream", json={"repo": repo, "question": question})

    assert response.status_code == code
    assert response.headers["content-type"] == "application/json"
    assert "detail" in response.json()
    unconfigured = TestClient(create_app({}, backend=FakeBackend(can_answer=False)))
    refused = unconfigured.post("/api/ask/stream", json={"repo": "httpx", "question": "q"})
    assert refused.status_code == 503


def test_a_failure_after_the_answer_started_is_the_last_event(client: TestClient) -> None:
    failed = events(
        client.post("/api/ask/stream", json={"repo": "httpx", "question": "fail later"}).text
    )
    assert failed[-1] == (
        "error",
        {"detail": "the Anthropic API returned an error (HTTP 529)", "status": 502},
    )

    crashed = client.post("/api/ask/stream", json={"repo": "httpx", "question": "crash later"})
    assert events(crashed.text)[-1] == ("error", {"detail": "Internal Server Error", "status": 500})
    assert "hunter2" not in crashed.text  # what an unexpected error says stays in the log


def test_a_quiet_model_does_not_let_the_connection_go_idle(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api, "_KEEP_ALIVE_SECONDS", 0.05)
    response = client.post("/api/ask/stream", json={"repo": "httpx", "question": "pause"})

    assert ": still working\n\n" in response.text
    assert events(response.text)[-1][0] == "done"


def test_a_reader_that_leaves_stops_the_answer(backend: FakeBackend) -> None:
    app = create_app({}, backend=backend)
    request = json.dumps({"repo": "httpx", "question": "slow"}).encode()
    status_codes: list[int] = []

    async def run() -> None:
        first_event = anyio.Event()
        delivered = False

        async def receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": request, "more_body": False}
            await first_event.wait()
            return {"type": "http.disconnect"}  # the page was closed

        async def send(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                status_codes.append(message["status"])
            if message["type"] == "http.response.body" and message.get("body"):
                first_event.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/ask/stream",
            "raw_path": b"/api/ask/stream",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 8000),
        }
        await app(scope, receive, send)

    anyio.run(run)

    assert status_codes == [200]
    # The answer was stopped where it was, not finished for nobody.
    assert backend.stopped.wait(timeout=5)


def test_a_report_after_the_reader_left_stops_the_work() -> None:
    relay = api._Relay()
    relay.stage("rerank", 1.0)
    relay.gone.set()

    with pytest.raises(api._ReaderGoneError):
        relay.claim(Claim("Too late.", None))
    assert relay.next() == ("stage", {"stage": "rerank", "ms": 1.0})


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
            "pr_title": "Fix f when it is given nothing",
            "issues": [
                {
                    "number": 9,
                    "title": "f fails on None",
                    "url": "https://github.com/acme/demo/issues/9",
                    "state": "closed",
                    "is_pull_request": False,
                }
            ],
            "url": "https://github.com/acme/demo/commit/" + "b" * 40,
            "files": [
                {"path": "pkg/a.py", "definitions": ["f"]},
                {"path": "README.md", "definitions": []},
            ],
            "score": 0.7,
        }
    ]
    assert [entry["stage"] for entry in body["timings"]] == ["symbol search"]


def test_adding_a_repository_answers_at_once_with_the_job(
    client: TestClient, backend: FakeBackend
) -> None:
    response = client.post(
        "/api/repositories", json={"url": " https://github.com/pallets/flask ", "name": ""}
    )

    assert response.status_code == 202
    assert backend.calls == [("add", "https://github.com/pallets/flask", None)]
    assert response.json() == {
        "id": "add-1",
        "kind": "add",
        "repo": "flask",
        "state": "queued",
        "stage": None,
        "done": 0,
        "total": None,
        "message": None,
        "created_at": "2023-11-14T22:13:20Z",
        "started_at": None,
        "finished_at": None,
    }


def test_a_repository_that_cannot_be_added_says_why(client: TestClient) -> None:
    wrong = client.post("/api/repositories", json={"url": "git@github.com:acme/demo.git"})
    taken = client.post(
        "/api/repositories", json={"url": "https://github.com/acme/httpx", "name": "httpx"}
    )
    empty = client.post("/api/repositories", json={"url": "  "})

    assert (wrong.status_code, wrong.json()) == (
        400,
        {"detail": "Only https addresses can be added."},
    )
    assert (taken.status_code, taken.json()) == (
        409,
        {"detail": "A repository named httpx is indexed already."},
    )
    assert empty.status_code == 422


def test_a_repository_is_updated_read_and_removed_through_jobs(
    client: TestClient, backend: FakeBackend
) -> None:
    updated = client.post("/api/repositories/httpx/update")
    read = client.post("/api/repositories/httpx/history")
    removed = client.delete("/api/repositories/httpx")

    assert [r.status_code for r in (updated, read, removed)] == [202, 202, 202]
    assert [r.json()["kind"] for r in (updated, read, removed)] == ["update", "history", "remove"]
    assert backend.calls == [("update", "httpx"), ("history", "httpx"), ("remove", "httpx")]


def test_a_job_on_a_repository_that_is_not_there_or_busy_is_refused(client: TestClient) -> None:
    missing = client.post("/api/repositories/missing/update")
    busy = client.post("/api/repositories/busy/update")

    assert (missing.status_code, missing.json()["detail"]) == (404, "missing is not indexed.")
    assert (busy.status_code, busy.json()["detail"]) == (
        409,
        "busy is busy: removing it is under way.",
    )


def test_a_name_in_the_address_must_be_a_plain_name(
    client: TestClient, backend: FakeBackend
) -> None:
    for name in ("..", ".hidden", "a b", "x" * 101):
        assert client.post(f"/api/repositories/{name}/update").status_code in (404, 405, 422)
    assert client.delete("/api/repositories/-rf").status_code == 422
    assert backend.calls == []


def test_jobs_tell_how_far_along_they_are_and_why_one_failed(client: TestClient) -> None:
    jobs = client.get("/api/jobs").json()["jobs"]

    assert [(job["repo"], job["state"]) for job in jobs] == [
        ("flask", "running"),
        ("nope", "failed"),
    ]
    assert (jobs[0]["stage"], jobs[0]["done"], jobs[0]["total"]) == ("embedding code", 64, 900)
    assert jobs[0]["started_at"] == "2023-11-14T22:13:21Z"
    assert jobs[1]["message"].startswith("Could not clone")


def test_examples_are_made_for_each_repository(client: TestClient, backend: FakeBackend) -> None:
    body = client.get("/api/repositories/httpx/examples").json()

    assert body == {
        "search": ["Client"],
        "ask": ["What does Client.send do, step by step?"],
        "impact": ["Client"],
        "history": [],
    }
    assert backend.calls == [("examples", "httpx")]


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


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Origin": "http://127.0.0.1.evil.example", "Host": "127.0.0.1:8000"},
    ],
)
def test_a_page_of_another_site_cannot_start_a_job(
    client: TestClient, backend: FakeBackend, headers: dict[str, str]
) -> None:
    for call in (
        client.post("/api/repositories/httpx/update", headers=headers),
        client.post("/api/repositories/httpx/history", headers=headers),
        client.delete("/api/repositories/httpx", headers=headers),
        client.post("/api/repositories", json={"url": "https://a.example/b"}, headers=headers),
    ):
        assert call.status_code == 403
    assert backend.calls == []


@pytest.mark.parametrize(
    "headers",
    [
        {},  # a command-line client
        {"Origin": "http://testserver"},
        {"Origin": "http://localhost:5173", "Host": "127.0.0.1:8000"},  # npm run dev
    ],
)
def test_the_page_itself_and_local_tools_are_let_through(
    client: TestClient, backend: FakeBackend, headers: dict[str, str]
) -> None:
    answer = client.post("/api/repositories/httpx/update", headers=headers)

    assert answer.status_code == 202
    assert backend.calls == [("update", "httpx")]


def test_a_site_that_points_its_name_at_this_machine_cannot_read_it(backend: FakeBackend) -> None:
    local = TestClient(create_app({}, backend=backend), client=("127.0.0.1", 50000))

    assert local.get("/api/info", headers={"Host": "evil.example:8000"}).status_code == 403
    assert local.get("/api/info", headers={"Host": "127.0.0.1:8000"}).status_code == 200
    assert local.get("/api/info", headers={"Host": "localhost:8000"}).status_code == 200
    assert local.get("/api/info", headers={"Host": "[::1]:8000"}).status_code == 200
    proxied = {"Host": "code.example", "X-Forwarded-For": "203.0.113.7"}
    assert local.get("/api/info", headers=proxied).status_code == 200
    assert local.get("/health", headers={"Host": "evil.example"}).status_code == 200  # no data
