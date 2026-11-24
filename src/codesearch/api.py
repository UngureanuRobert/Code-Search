"""HTTP API.

Under ``/api`` are the calls the web page makes: search, answers, impact and
history, and adding, updating and removing repositories. Each reply to a
question says how long every stage took. The page itself, once built
(``web/dist``), is served from ``/`` by the same process.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import queue
import re
import threading
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from datetime import UTC, datetime
from ipaddress import ip_address
from typing import Annotated, Any, Literal, Protocol
from urllib.parse import urlsplit

import anyio
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi import Path as PathPart
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from codesearch import __version__
from codesearch.answering import Claim
from codesearch.config import get_settings
from codesearch.health import Check, run_checks, service_checks
from codesearch.repositories import (
    InvalidRepositoryError,
    Job,
    JobConflictError,
    NotIndexedError,
    RepositoryError,
    RepositoryExistsError,
)
from codesearch.service import (
    AnswerError,
    AnswerResult,
    AskListener,
    ChangeResult,
    CodeResult,
    Examples,
    ImpactResult,
    Mode,
    NotConfiguredError,
    Repository,
    Service,
    SourceView,
    UnknownRepositoryError,
    UnknownSymbolError,
)
from codesearch.timing import Stages

logger = logging.getLogger(__name__)

# Queues the indexing of (repository name, pushed commit, branch) and returns the job's id.
Enqueue = Callable[[str, str, str], str]

_REPO_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_BRANCH = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*")

# Anchored: a pattern on a field only has to match somewhere in the value.
RepoName = Annotated[str, StringConstraints(pattern=f"^{_REPO_NAME.pattern}$", max_length=100)]
NameInPath = Annotated[str, PathPart(pattern=f"^{_REPO_NAME.pattern}$", max_length=100)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Limit = Annotated[int, Field(ge=1, le=50)]

# The errors whose messages are written for the person asking and carry no
# internals, so they can be passed on as they are, with the status each one means.
_PLAIN_ERRORS: Mapping[type[Exception], int] = {
    UnknownRepositoryError: status.HTTP_404_NOT_FOUND,
    UnknownSymbolError: status.HTTP_404_NOT_FOUND,
    NotConfiguredError: status.HTTP_503_SERVICE_UNAVAILABLE,
    AnswerError: status.HTTP_502_BAD_GATEWAY,
    NotIndexedError: status.HTTP_404_NOT_FOUND,
    InvalidRepositoryError: status.HTTP_400_BAD_REQUEST,
    RepositoryExistsError: status.HTTP_409_CONFLICT,
    JobConflictError: status.HTTP_409_CONFLICT,
    # The rest: a request about a repository that cannot be done as things are.
    RepositoryError: status.HTTP_409_CONFLICT,
}
# A streamed answer says something at least this often, in seconds, even while the
# model is silent (loading, or reading a long prompt). Proxies close a connection
# that stays quiet for a minute.
_KEEP_ALIVE_SECONDS = 15.0


class Backend(Protocol):
    """What the API needs from the application; `Service` is the real one."""

    @property
    def can_answer(self) -> bool: ...

    @property
    def answer_local(self) -> bool: ...
    @property
    def answer_model(self) -> str: ...
    @property
    def typical_answer_cost(self) -> float: ...
    def repositories(self) -> list[Repository]: ...
    def search(
        self, repo: str, query: str, mode: Mode = ..., limit: int = ...
    ) -> tuple[list[CodeResult], Stages]: ...
    def leaves_tests_out(self, repo: str, query: str, mode: Mode) -> bool: ...
    def ask(
        self,
        repo: str,
        question: str,
        sources: int = ...,
        listener: AskListener | None = ...,
    ) -> tuple[AnswerResult, Stages]: ...
    def impact(self, repo: str, symbol: str, depth: int = ...) -> tuple[ImpactResult, Stages]: ...
    def changes(
        self, repo: str, query: str, mode: Mode = ..., limit: int = ...
    ) -> tuple[list[ChangeResult], Stages]: ...
    def add_repository(self, url: str, name: str | None = ...) -> Job: ...
    def update_repository(self, repo: str) -> Job: ...
    def read_history(self, repo: str) -> Job: ...
    def remove_repository(self, repo: str) -> Job: ...
    def jobs(self) -> list[Job]: ...
    def examples(self, repo: str) -> Examples: ...


class HealthReport(BaseModel):
    status: Literal["ok", "degraded"]
    services: dict[str, Literal["ok", "unavailable"]]


class WebhookResult(BaseModel):
    status: Literal["queued", "ignored", "pong"]
    detail: str | None = None


class StageTime(BaseModel):
    stage: str
    ms: float


class Timed(BaseModel):
    timings: list[StageTime]
    """How long each stage took, in the order the stages ran."""
    total_ms: float


class RepositoryInfo(BaseModel):
    name: str
    commit: str
    files: int
    chunks: int
    commits: int
    interrupted: bool = False
    """An update stopped half way; what is searched is the commit before it."""


class Info(BaseModel):
    version: str
    repositories: list[RepositoryInfo]
    can_answer: bool
    """False when no API key is set: the page then disables asking."""
    answer_model: str
    answer_local: bool
    """The model runs on hardware of ours: an answer is free, and takes minutes on a CPU."""
    typical_answer_cost_usd: float


class SearchRequest(BaseModel):
    repo: RepoName
    query: Text
    mode: Mode = "rerank"
    limit: Limit = 10


class CodeHit(BaseModel):
    path: str
    start_line: int
    end_line: int
    kind: str
    symbol: str | None
    score: float
    text: str


class SearchResponse(Timed):
    results: list[CodeHit]
    tests_left_out: bool
    """Whether test files were kept out of the candidates, so the page can say so."""


class AskRequest(BaseModel):
    repo: RepoName
    question: Text


class SourceOut(CodeHit):
    number: int
    cited: bool
    followed: bool
    """A step of the chain of calls the question asks about, rather than a search result."""


class AskResponse(Timed):
    answer: str
    answered: bool
    """False when the model said its sources were not enough, or cited nothing checkable."""
    sources: list[SourceOut]
    rejected: list[int]
    """Citation numbers in the answer that match no source; they were dropped."""
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


class ImpactRequest(BaseModel):
    repo: RepoName
    symbol: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    depth: Annotated[int, Field(ge=1, le=10)] = 3


class DefinitionOut(BaseModel):
    path: str
    qualname: str


class DependentOut(DefinitionOut):
    depth: int
    confidence: str
    via: str
    line: int


class ImpactResponse(Timed):
    definitions: list[DefinitionOut]
    dependents: list[DependentOut]
    guesses: int
    """How many dependents rest on a name match alone and may be wrong."""


class ChangedFile(BaseModel):
    path: str
    definitions: list[str]


class IssueOut(BaseModel):
    number: int
    title: str
    url: str
    state: str
    is_pull_request: bool


class CommitOut(BaseModel):
    sha: str
    authored_at: datetime
    author: str
    subject: str
    pr_number: int | None
    pr_url: str | None
    pr_title: str | None = None
    issues: list[IssueOut] = []
    """Issues and pull requests the commit refers to, besides its own pull request."""
    url: str | None = None
    """The commit on GitHub."""
    files: list[ChangedFile]
    score: float


class ChangesResponse(Timed):
    commits: list[CommitOut]


class AddRequest(BaseModel):
    url: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    """The repository's https address."""
    name: Annotated[str, StringConstraints(strip_whitespace=True, max_length=100)] | None = None
    """What to call it; the last part of its address if left out."""


class JobOut(BaseModel):
    id: str
    kind: Literal["add", "update", "history", "remove"]
    repo: str
    state: Literal["queued", "running", "done", "failed"]
    stage: str | None
    done: int
    total: int | None
    message: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class JobsResponse(BaseModel):
    jobs: list[JobOut]


class ExamplesResponse(BaseModel):
    search: list[str]
    ask: list[str]
    impact: list[str]
    history: list[str]


def _job(job: Job) -> JobOut:
    def when(seconds: float | None) -> datetime | None:
        return None if seconds is None else datetime.fromtimestamp(seconds, UTC)

    return JobOut(
        id=job.id,
        kind=job.kind,
        repo=job.repo,
        state=job.state,
        stage=job.stage,
        done=job.done,
        total=job.total,
        message=job.message,
        created_at=datetime.fromtimestamp(job.created, UTC),
        started_at=when(job.started),
        finished_at=when(job.finished),
    )


def _timed(stages: Stages) -> dict[str, object]:
    return {
        "timings": [StageTime(stage=name, ms=round(ms, 2)) for name, ms in stages.items()],
        "total_ms": round(stages.total, 2),
    }


def _code_hit(result: CodeResult) -> dict[str, object]:
    return {
        "path": result.path,
        "start_line": result.start_line,
        "end_line": result.end_line,
        "kind": result.kind,
        "symbol": result.symbol,
        "score": result.score,
        "text": result.text,
    }


def _source(view: SourceView) -> dict[str, object]:
    return {
        **_code_hit(view.result),
        "number": view.number,
        "cited": view.cited,
        "followed": view.followed,
    }


def _ask_reply(answer: AnswerResult, stages: Stages) -> AskResponse:
    return AskResponse.model_validate(
        {
            "answer": answer.text,
            "answered": answer.answered,
            "sources": [_source(view) for view in answer.sources],
            "rejected": list(answer.rejected),
            "model": answer.model,
            "input_tokens": answer.input_tokens,
            "output_tokens": answer.output_tokens,
            "cost_usd": round(answer.cost, 4),
            **_timed(stages),
        }
    )


def _plain_status(error: Exception) -> int | None:
    """The status a plain error stands for; None for anything unexpected."""
    for kind, code in _PLAIN_ERRORS.items():
        if isinstance(error, kind):
            return code
    return None


class _ReaderGoneError(Exception):
    """Nobody is reading the answer any more: stop making it."""


class _Relay:
    """Carries what an answer in the making reports, from the thread making it to the reply.

    Once the reader has gone, the next report raises `_ReaderGoneError` in that thread,
    which stops the search or the model where it is instead of finishing an
    answer nobody will see.
    """

    def __init__(self) -> None:
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.gone = threading.Event()

    def put(self, kind: str, data: Any) -> None:
        if self.gone.is_set():
            raise _ReaderGoneError
        self.events.put((kind, data))

    def stage(self, name: str, milliseconds: float) -> None:
        self.put("stage", {"stage": name, "ms": round(milliseconds, 2)})

    def sources(self, sources: Sequence[SourceView]) -> None:
        self.put("sources", {"sources": [_source(view) for view in sources]})

    def claim(self, claim: Claim) -> None:
        self.put("claim", {"text": claim.text, "source": claim.source})

    def restart(self) -> None:
        self.put("restart", {})

    def next(self) -> tuple[str, Any] | None:
        """The next report, or None if there was none for a while."""
        try:
            return self.events.get(timeout=_KEEP_ALIVE_SECONDS)
        except queue.Empty:
            return None


def _event(kind: str, data: Any) -> str:
    """One server-sent event."""
    return f"event: {kind}\ndata: {json.dumps(data)}\n\n"


def _error_event(error: Exception) -> tuple[int, dict[str, str]]:
    code = _plain_status(error)
    if code is None:
        return status.HTTP_500_INTERNAL_SERVER_ERROR, {"detail": "Internal Server Error"}
    return code, {"detail": str(error)}


def _is_loopback(host: str | None) -> bool:
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _from_another_site(scope: Scope) -> bool:
    """Whether a request to the API was made by a web page that is not this application.

    The server listens on this machine, and any site open in a browser on it can
    send requests here. Two ways of doing that are refused. A form or a script
    of another site can start a job without being able to read the reply. And a
    site can point its own name at 127.0.0.1, which makes this server look like
    its own to the browser: such a request comes from this machine with a name
    that is not this machine's. A proxy in front says who it forwards for.
    """
    headers = Headers(scope=scope)
    named = headers.get("host", "")
    host = urlsplit(f"//{named}").hostname
    client = scope["client"][0] if scope.get("client") else None
    if (
        named
        and _is_loopback(client)
        and not _is_loopback(host)
        and ("x-forwarded-for" not in headers)
    ):
        return True
    if scope["method"] in ("GET", "HEAD", "OPTIONS"):
        return False
    origin = headers.get("origin")
    if origin is None:
        return headers.get("sec-fetch-site") == "cross-site"
    parts = urlsplit(origin)
    if parts.netloc.lower() == named.lower():
        return False
    return not (_is_loopback(parts.hostname) and _is_loopback(host))  # `npm run dev` proxies


class _OwnPageOnly:
    """Refuses API requests from other sites. Not a BaseHTTPMiddleware: it would buffer streams."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] == "http"
            and scope["path"].startswith("/api/")
            and _from_another_site(scope)
        ):
            refused = JSONResponse(
                {
                    "detail": "Requests from another site are refused. "
                    "Open the page at the address `codesearch serve` prints."
                },
                status_code=status.HTTP_403_FORBIDDEN,
            )
            await refused(scope, receive, send)
            return
        await self.app(scope, receive, send)


def _enqueue_with_celery(repo_name: str, commit: str, branch: str) -> str:
    # Imported on first use: the web process should not connect to the queue
    # at import time, and most requests never need it.
    from codesearch.worker import index_commit

    return str(index_commit.delay(repo_name, commit, branch).id)


def create_app(
    checks: Mapping[str, Check] | None = None,
    enqueue: Enqueue | None = None,
    backend: Backend | None = None,
) -> FastAPI:
    """Build the application.

    ``checks`` replaces the real service checks, ``enqueue`` the real job
    queue and ``backend`` the real search service; tests pass fakes so they
    can run without any service.
    """
    app = FastAPI(title="Code Search", version=__version__)
    app.add_middleware(_OwnPageOnly)
    created: list[Backend] = []

    def service() -> Backend:
        # Built on the first request that needs it: importing this module
        # must not connect to a database.
        if backend is not None:
            return backend
        if not created:
            created.append(Service(get_settings()))
        return created[0]

    def failure(code: int) -> Callable[[Request, Exception], JSONResponse]:
        def handle(request: Request, error: Exception) -> JSONResponse:
            return JSONResponse({"detail": str(error)}, status_code=code)

        return handle

    for kind, code in _PLAIN_ERRORS.items():
        app.add_exception_handler(kind, failure(code))

    @app.get("/health")
    def health(response: Response) -> HealthReport:
        """Report whether every service the application depends on is reachable."""
        active = service_checks(get_settings()) if checks is None else checks
        results = run_checks(active)
        healthy = all(results.values())
        if not healthy:
            # 503 lets load balancers and orchestrators act on it without parsing the body.
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthReport(
            status="ok" if healthy else "degraded",
            services={name: "ok" if ok else "unavailable" for name, ok in results.items()},
        )

    @app.get("/api/info")
    def info() -> Info:
        """What is indexed, and whether questions can be answered."""
        current = service()
        return Info(
            version=__version__,
            repositories=[
                RepositoryInfo(
                    name=repo.name,
                    commit=repo.commit,
                    files=repo.files,
                    chunks=repo.chunks,
                    commits=repo.commits,
                    interrupted=repo.interrupted,
                )
                for repo in current.repositories()
            ],
            can_answer=current.can_answer,
            answer_model=current.answer_model,
            answer_local=current.answer_local,
            typical_answer_cost_usd=0.0 if current.answer_local else current.typical_answer_cost,
        )

    @app.post("/api/search")
    def search(request: SearchRequest) -> SearchResponse:
        """Search the code of an indexed repository."""
        current = service()
        results, stages = current.search(request.repo, request.query, request.mode, request.limit)
        return SearchResponse.model_validate(
            {
                "results": [_code_hit(result) for result in results],
                "tests_left_out": current.leaves_tests_out(
                    request.repo, request.query, request.mode
                ),
                **_timed(stages),
            }
        )

    @app.post("/api/ask")
    def ask(request: AskRequest) -> AskResponse:
        """Answer a question from the code, citing file and lines."""
        answer, stages = service().ask(request.repo, request.question)
        return _ask_reply(answer, stages)

    @app.post(
        "/api/ask/stream",
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    async def ask_stream(request: AskRequest) -> Response:
        """The same answer as `/api/ask`, told as it comes together, as server-sent events.

        ``stage`` when a stage finishes, ``sources`` once they are found,
        ``claim`` as the model writes each one (not checked yet), ``restart``
        when the model starts its answer again, and last ``done`` with what
        `/api/ask` returns, or ``error``. A question that cannot be asked at all
        is refused with the same status `/api/ask` would give, before any event.
        """
        relay = _Relay()
        current = service()

        def work() -> None:
            try:
                answer, stages = current.ask(request.repo, request.question, listener=relay)
                relay.events.put(("done", _ask_reply(answer, stages).model_dump(mode="json")))
            except _ReaderGoneError:
                pass
            except Exception as error:
                if _plain_status(error) is None:
                    logger.exception("answering %r failed", request.question)
                relay.events.put(("error", error))

        threading.Thread(target=work, name="answer", daemon=True).start()
        first = await anyio.to_thread.run_sync(relay.events.get)
        if first[0] == "error":
            code, body = _error_event(first[1])
            return JSONResponse(body, status_code=code)

        async def frames() -> AsyncIterator[str]:
            event: tuple[str, Any] | None = first
            try:
                while True:
                    if event is None:
                        yield ": still working\n\n"  # a comment: keeps the connection open
                    elif event[0] == "error":
                        code, body = _error_event(event[1])
                        yield _event("error", {**body, "status": code})
                        return
                    else:
                        yield _event(*event)
                        if event[0] == "done":
                            return
                    event = await anyio.to_thread.run_sync(relay.next)
            finally:
                relay.gone.set()

        return StreamingResponse(
            frames(),
            media_type="text/event-stream",
            # Not kept, and not held back by a proxy until it is complete.
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/impact")
    def impact(request: ImpactRequest) -> ImpactResponse:
        """List what uses a definition, directly or through other definitions."""
        found, stages = service().impact(request.repo, request.symbol, request.depth)
        return ImpactResponse.model_validate(
            {
                "definitions": [
                    {"path": path, "qualname": qualname} for path, qualname in found.definitions
                ],
                "dependents": [
                    {
                        "path": item.path,
                        "qualname": item.qualname,
                        "depth": item.depth,
                        "confidence": item.confidence,
                        "via": item.via,
                        "line": item.line,
                    }
                    for item in found.dependents
                ],
                "guesses": sum(item.confidence == "name" for item in found.dependents),
                **_timed(stages),
            }
        )

    @app.post("/api/changes")
    def changes(request: SearchRequest) -> ChangesResponse:
        """Find the commits and pull requests behind a change."""
        found, stages = service().changes(request.repo, request.query, request.mode, request.limit)
        return ChangesResponse.model_validate(
            {
                "commits": [
                    {
                        "sha": commit.sha,
                        "authored_at": commit.authored_at,
                        "author": commit.author,
                        "subject": commit.subject,
                        "pr_number": commit.pr_number,
                        "pr_url": commit.pr_url,
                        "pr_title": commit.pr_title,
                        "issues": [
                            {
                                "number": issue.number,
                                "title": issue.title,
                                "url": issue.url,
                                "state": issue.state,
                                "is_pull_request": issue.is_pull_request,
                            }
                            for issue in commit.issues
                        ],
                        "url": commit.url,
                        "files": [
                            {"path": path, "definitions": list(names)}
                            for path, names in commit.files
                        ],
                        "score": commit.score,
                    }
                    for commit in found
                ],
                **_timed(stages),
            }
        )

    @app.get("/api/jobs")
    def jobs() -> JobsResponse:
        """Adding, updating and removing repositories: what is waiting, running or recently over."""
        return JobsResponse(jobs=[_job(job) for job in service().jobs()])

    @app.post("/api/repositories", status_code=status.HTTP_202_ACCEPTED)
    def add_repository(request: AddRequest) -> JobOut:
        """Clone a repository from its https address, index its code and read its history.

        Answers at once with the job; ``/api/jobs`` tells how it goes.
        """
        return _job(service().add_repository(request.url, request.name or None))

    @app.post("/api/repositories/{name}/update", status_code=status.HTTP_202_ACCEPTED)
    def update_repository(name: NameInPath) -> JobOut:
        """Fetch what is new in a repository and bring its index and history up to it."""
        return _job(service().update_repository(name))

    @app.post("/api/repositories/{name}/history", status_code=status.HTTP_202_ACCEPTED)
    def read_history(name: NameInPath) -> JobOut:
        """Read a repository's commits, issues and pull requests, up to its indexed commit."""
        return _job(service().read_history(name))

    @app.delete("/api/repositories/{name}", status_code=status.HTTP_202_ACCEPTED)
    def remove_repository(name: NameInPath) -> JobOut:
        """Delete a repository's index and history, and the clone the page made of it."""
        return _job(service().remove_repository(name))

    @app.get("/api/repositories/{name}/examples")
    def examples(name: NameInPath) -> ExamplesResponse:
        """Things to try on a repository, made from its own names and history."""
        found = service().examples(name)
        return ExamplesResponse(
            search=list(found.search),
            ask=list(found.ask),
            impact=list(found.impact),
            history=list(found.history),
        )

    @app.post("/webhooks/github", status_code=status.HTTP_202_ACCEPTED)
    async def github_webhook(request: Request) -> WebhookResult:
        """Queue a re-index when GitHub reports a push to a repository's default branch.

        The request must carry GitHub's HMAC signature of the body, made with
        the shared secret. Without it anyone who can reach this URL could make
        the server fetch and index on demand.
        """
        settings = get_settings()
        secret = settings.github_webhook_secret
        # An empty secret counts as none: a signature made with an empty key is
        # one anybody can compute, and an empty variable is easy to end up with.
        if secret is None or not secret.get_secret_value():
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "webhooks are not configured")
        body = await request.body()
        expected = hmac.new(secret.get_secret_value().encode(), body, hashlib.sha256).hexdigest()
        received = request.headers.get("X-Hub-Signature-256", "")
        # compare_digest takes the same time whether the first or the last
        # character differs, so the signature cannot be guessed byte by byte.
        if not hmac.compare_digest(received, f"sha256={expected}"):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid signature")

        event = request.headers.get("X-GitHub-Event", "")
        if event == "ping":
            return WebhookResult(status="pong")
        if event != "push":
            return WebhookResult(status="ignored", detail=f"event {event!r} is not handled")
        try:
            payload = json.loads(body)
            name = str(payload["repository"]["name"])
            branch = str(payload["repository"]["default_branch"])
            ref, commit = str(payload["ref"]), str(payload["after"])
        except (ValueError, KeyError, TypeError):
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "not a push payload") from None

        if ref != f"refs/heads/{branch}":
            return WebhookResult(status="ignored", detail="not the default branch")
        # The branch name ends up in a git revision, so it must look like one.
        if not _BRANCH.fullmatch(branch) or ".." in branch:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "not a push payload")
        if not _COMMIT.fullmatch(commit) or set(commit) == {"0"}:
            return WebhookResult(status="ignored", detail="no commit to index")
        # The name becomes a directory under repos_dir, so it must be a plain
        # name. Only repositories that were set up beforehand are accepted.
        if not _REPO_NAME.fullmatch(name) or not (settings.repos_dir / name).is_dir():
            raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown repository")

        # The worker indexes where the branch is when it gets to the job, so a
        # message that arrives late or twice cannot move the index backwards.
        job = (enqueue or _enqueue_with_celery)(name, commit, branch)
        return WebhookResult(status="queued", detail=job)

    # Last, so that it only answers what no route above did. The page is a
    # build product: without it the API works all the same.
    web = get_settings().web_dir
    if web.is_dir():
        app.mount("/", _Page(directory=web, html=True), name="web")

    return app


class _Page(StaticFiles):
    """The built page, with what a browser may keep and what it must ask for again.

    The build puts a hash of the content in the name of every file under
    ``assets/``, so such a file never changes and can be kept for good.
    ``index.html`` keeps its name and is what points at them: a browser that
    kept it would go on showing the page from before the last build. That is
    what happened here, and how this was found.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        hashed = path.replace("\\", "/").startswith("assets/")
        response.headers["Cache-Control"] = (
            "public, max-age=31536000, immutable" if hashed else "no-cache"
        )
        return response


app = create_app()
