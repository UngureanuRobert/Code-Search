"""HTTP API.

Under ``/api`` are the calls the web page makes: search, answers, impact and
history. Each reply says how long every stage took. The page itself, once
built (``web/dist``), is served from ``/`` by the same process.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Annotated, Literal, Protocol

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints
from starlette.types import Scope

from codesearch import __version__, llm
from codesearch.config import get_settings
from codesearch.health import Check, run_checks, service_checks
from codesearch.search import wants_code_only
from codesearch.service import (
    AnswerError,
    AnswerResult,
    ChangeResult,
    CodeResult,
    ImpactResult,
    Mode,
    NotConfiguredError,
    Repository,
    Service,
    UnknownRepositoryError,
    UnknownSymbolError,
)
from codesearch.timing import Stages

# Queues the indexing of (repository name, pushed commit, branch) and returns the job's id.
Enqueue = Callable[[str, str, str], str]

_REPO_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_BRANCH = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*")

# Anchored: a pattern on a field only has to match somewhere in the value.
RepoName = Annotated[str, StringConstraints(pattern=f"^{_REPO_NAME.pattern}$", max_length=100)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Limit = Annotated[int, Field(ge=1, le=50)]


class Backend(Protocol):
    """What the API needs from the application; `Service` is the real one."""

    @property
    def can_answer(self) -> bool: ...

    @property
    def answer_local(self) -> bool: ...
    @property
    def answer_model(self) -> str: ...
    def repositories(self) -> list[Repository]: ...
    def search(
        self, repo: str, query: str, mode: Mode = ..., limit: int = ...
    ) -> tuple[list[CodeResult], Stages]: ...
    def ask(self, repo: str, question: str, sources: int = ...) -> tuple[AnswerResult, Stages]: ...
    def impact(self, repo: str, symbol: str, depth: int = ...) -> tuple[ImpactResult, Stages]: ...
    def changes(
        self, repo: str, query: str, mode: Mode = ..., limit: int = ...
    ) -> tuple[list[ChangeResult], Stages]: ...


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


class CommitOut(BaseModel):
    sha: str
    authored_at: datetime
    author: str
    subject: str
    pr_number: int | None
    pr_url: str | None
    files: list[ChangedFile]
    score: float


class ChangesResponse(Timed):
    commits: list[CommitOut]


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
    app = FastAPI(title="codesearch", version=__version__)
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

    # The messages of these errors are written for the person asking and
    # carry no internals, so they can be passed on as they are.
    app.add_exception_handler(UnknownRepositoryError, failure(status.HTTP_404_NOT_FOUND))
    app.add_exception_handler(UnknownSymbolError, failure(status.HTTP_404_NOT_FOUND))
    app.add_exception_handler(NotConfiguredError, failure(status.HTTP_503_SERVICE_UNAVAILABLE))
    app.add_exception_handler(AnswerError, failure(status.HTTP_502_BAD_GATEWAY))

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
                )
                for repo in current.repositories()
            ],
            can_answer=current.can_answer,
            answer_model=current.answer_model,
            answer_local=current.answer_local,
            typical_answer_cost_usd=0.0 if current.answer_local else llm.CLAUDE_TYPICAL_COST,
        )

    @app.post("/api/search")
    def search(request: SearchRequest) -> SearchResponse:
        """Search the code of an indexed repository."""
        results, stages = service().search(request.repo, request.query, request.mode, request.limit)
        return SearchResponse.model_validate(
            {
                "results": [_code_hit(result) for result in results],
                "tests_left_out": request.mode in ("hybrid", "rerank")
                and wants_code_only(request.query),
                **_timed(stages),
            }
        )

    @app.post("/api/ask")
    def ask(request: AskRequest) -> AskResponse:
        """Answer a question from the code, citing file and lines. Calls the paid model API."""
        answer, stages = service().ask(request.repo, request.question)
        return AskResponse.model_validate(
            {
                "answer": answer.text,
                "answered": answer.answered,
                "sources": [
                    {
                        **_code_hit(source.result),
                        "number": source.number,
                        "cited": source.cited,
                        "followed": source.followed,
                    }
                    for source in answer.sources
                ],
                "rejected": list(answer.rejected),
                "model": answer.model,
                "input_tokens": answer.input_tokens,
                "output_tokens": answer.output_tokens,
                "cost_usd": round(answer.cost, 4),
                **_timed(stages),
            }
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
