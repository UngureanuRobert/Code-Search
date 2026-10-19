"""What the application can do, behind one object.

The HTTP API is a thin layer over this: it validates a request, calls one
method here and shapes the result. Everything that needs a database, the
models or the language model is in this module, so the API can be tested
with a stand-in and this module against the real services.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

from qdrant_client import QdrantClient
from sqlalchemy import Engine

from codesearch import llm, store
from codesearch.answering import (
    Answer,
    ClaimListener,
    Source,
    answer_question,
    number_sources,
)
from codesearch.config import Settings
from codesearch.graph import Edge, dependents
from codesearch.models import (
    Embedder,
    LazyEmbedder,
    LazyReranker,
    LocalEmbedder,
    LocalReranker,
    Reranker,
)
from codesearch.search import CommitHit, Followed, HistorySearcher, Hit, Searcher
from codesearch.timing import Stages

Mode = Literal["symbol", "keyword", "semantic", "hybrid", "rerank"]
# (question, sources, which of the first sources came from following calls, who is
# told each claim as it is written)
Answerer = Callable[[str, Sequence[Source], Followed, ClaimListener | None], Answer]

_LOADING = "load models"
_WAITING = "wait for models"


class UnknownRepositoryError(LookupError):
    """Nothing is indexed, or no history is stored, under that name."""


class UnknownSymbolError(LookupError):
    """The repository has no definition with that name."""


class NotConfiguredError(RuntimeError):
    """The feature needs something that is not there: the model that writes answers."""


_NO_KEY = (
    "answers are set to come from the paid API (CODESEARCH_ANSWER_PROVIDER=anthropic), which "
    "needs ANTHROPIC_API_KEY; without that setting a free local model is used"
)


class AnswerError(RuntimeError):
    """The language model could not be reached or refused the call."""


@dataclass(frozen=True, slots=True)
class Repository:
    name: str
    commit: str
    files: int
    chunks: int
    commits: int
    """Commits in the stored history; 0 if `codesearch history` was never run for it."""


@dataclass(frozen=True, slots=True)
class CodeResult:
    path: str
    start_line: int
    end_line: int
    kind: str
    symbol: str | None
    score: float
    text: str


@dataclass(frozen=True, slots=True)
class SourceView:
    """A source the model was shown, and whether its answer cites it."""

    number: int
    cited: bool
    result: CodeResult
    followed: bool = False
    """Found by following the calls between two definitions the question names, not by search."""


@dataclass(frozen=True, slots=True)
class AnswerResult:
    text: str
    answered: bool
    sources: tuple[SourceView, ...]
    rejected: tuple[int, ...]
    model: str
    input_tokens: int
    output_tokens: int
    cost: float
    """Dollars spent on this answer."""


class AskListener(ClaimListener, Protocol):
    """Told how an answer is coming along, before it is complete."""

    def stage(self, name: str, milliseconds: float) -> None:
        """A stage finished, and took this long."""
        ...

    def sources(self, sources: Sequence[SourceView]) -> None:
        """What the model will be given; none of it is marked as cited yet."""
        ...


@dataclass(frozen=True, slots=True)
class DependentView:
    path: str
    qualname: str
    depth: int
    confidence: str
    via: str
    line: int


@dataclass(frozen=True, slots=True)
class ImpactResult:
    definitions: tuple[tuple[str, str], ...]
    """(path, qualified name) of everything the name refers to, members included."""
    dependents: tuple[DependentView, ...]


@dataclass(frozen=True, slots=True)
class ChangeResult:
    sha: str
    authored_at: datetime
    author: str
    subject: str
    pr_number: int | None
    pr_url: str | None
    files: tuple[tuple[str, tuple[str, ...]], ...]
    """Each file the commit changed, with the definitions it changed in it."""
    score: float


class Service:
    def __init__(
        self,
        settings: Settings,
        *,
        engine: Engine | None = None,
        qdrant: QdrantClient | None = None,
        load_embedder: Callable[[str], Embedder] = LocalEmbedder,
        load_reranker: Callable[[str], Reranker] = LocalReranker,
        answerer: Answerer | None = None,
    ) -> None:
        self._settings = settings
        self._engine = engine or store.get_engine()
        self._qdrant = qdrant or QdrantClient(url=settings.qdrant_url)
        self._load_embedder = load_embedder
        self._embedders: dict[str, LazyEmbedder] = {}
        self._reranker = LazyReranker(settings.reranker_model, load_reranker)
        # A stand-in answerer, as tests pass, comes without a model to describe.
        self._model = None if answerer else llm.from_settings(settings)
        self._answerer = answerer or _answerer_for(self._model)
        # The models use every core, or all of a small GPU, and a lot of memory: one
        # request uses them at a time. Everything else (the database, the vectors, the
        # model that writes answers) serves many at once, so a search by name never
        # waits behind someone else's reranking.
        self._models = threading.Lock()

    @property
    def can_answer(self) -> bool:
        """Whether a model is set up to answer: the paid one needs a key, a local one does not."""
        return self._answerer is not None

    @property
    def answer_model(self) -> str:
        return self._model.name if self._model else self._settings.answer_model

    @property
    def answer_local(self) -> bool:
        """Whether answers come from a model on hardware of ours: free, and slower."""
        return self._model.local if self._model else False

    @property
    def typical_answer_cost(self) -> float:
        """Dollars a question usually costs, to say before it is asked; 0 for a local model."""
        if self._model is None or self._model.local:
            return 0.0
        return llm.typical_cost(self._model)

    def repositories(self) -> list[Repository]:
        with self._engine.connect() as connection:
            return [Repository(**row) for row in store.list_repositories(connection)]

    def search(
        self, repo: str, query: str, mode: Mode = "rerank", limit: int = 10
    ) -> tuple[list[CodeResult], Stages]:
        """Search the code of an indexed repository."""
        stages = Stages()
        hits = self._code_hits(repo, query, mode, limit, stages)
        return [result for _, result in self._with_text(hits, stages)], stages

    def ask(
        self,
        repo: str,
        question: str,
        sources: int = 8,
        listener: AskListener | None = None,
    ) -> tuple[AnswerResult, Stages]:
        """Answer a question from the best search results, with checked citations.

        When the question names two definitions that calls lead between, or
        one function that calls others, that code comes first among the sources.

        ``listener`` is told each stage as it finishes, the sources once they are
        found and each claim as the model writes it, so that someone can watch
        an answer that takes a minute come together.
        """
        if self._answerer is None:
            raise NotConfiguredError(_NO_KEY)
        # Before the search, which takes a while and would be for nothing.
        problem = self._model.unavailable() if self._model is not None else None
        if problem is not None:
            raise NotConfiguredError(problem)
        stages = Stages(listener.stage if listener is not None else None)
        hits, followed = self._searcher(repo, "rerank", stages).sources(question, sources, stages)
        found = self._with_text(hits, stages)
        numbered = number_sources([hit for hit, _ in found], [result.text for _, result in found])
        results = [result for _, result in found]
        if listener is not None:
            listener.sources(
                [
                    SourceView(source.number, False, result, source.number <= followed.count)
                    for source, result in zip(numbered, results, strict=True)
                ]
            )
        with stages.measure("answer"):
            try:
                answer = self._answerer(question, numbered, followed, listener)
            except llm.ModelError as error:
                raise AnswerError(str(error)) from error
        cited = {source.number for source in answer.citations}
        views = tuple(
            SourceView(
                source.number, source.number in cited, result, source.number <= followed.count
            )
            for source, result in zip(numbered, results, strict=True)
        )
        result = AnswerResult(
            text=answer.text,
            answered=answer.answered,
            sources=views,
            rejected=answer.rejected,
            model=answer.model,
            input_tokens=answer.input_tokens,
            output_tokens=answer.output_tokens,
            cost=answer.cost,
        )
        return result, stages

    def impact(self, repo: str, symbol: str, depth: int = 3) -> tuple[ImpactResult, Stages]:
        """What uses a definition, directly or through other definitions."""
        stages = Stages()
        snapshot = self._snapshot(repo)
        with stages.measure("load graph"), self._engine.connect() as connection:
            targets = store.find_definitions(connection, snapshot.id, symbol)
            rows = store.load_edges(connection, snapshot.id)
        if not targets:
            raise UnknownSymbolError(f"no definition named {symbol!r} in {repo!r}")
        with stages.measure("follow references"):
            edges = [
                Edge(
                    (row["source_path"], row["source_qualname"]),
                    (row["target_path"], row["target_qualname"]),
                    row["kind"],
                    row["confidence"],
                    row["line"],
                )
                for row in rows
            ]
            found = dependents(edges, targets, depth)
        views = tuple(
            DependentView(
                item.node[0], item.node[1], item.depth, item.confidence, item.via[1], item.line
            )
            for item in found
        )
        return ImpactResult(tuple(targets), views), stages

    def changes(
        self, repo: str, query: str, mode: Mode = "rerank", limit: int = 10
    ) -> tuple[list[ChangeResult], Stages]:
        """Find the commits and pull requests behind a change."""
        stages = Stages()
        with self._engine.connect() as connection:
            state = store.history_state(connection, repo)
        if state is None:
            raise UnknownRepositoryError(f"no history is stored for {repo!r}")
        searcher = HistorySearcher(
            engine=self._engine,
            qdrant=self._qdrant,
            collection=self._settings.qdrant_history_collection,
            repo=repo,
            embedder=self._embedder(state.embedding_model, stages),
            reranker=self._reranker_for(mode, stages),
        )
        hits: list[CommitHit]
        if mode in ("hybrid", "rerank"):
            hits = searcher.hybrid(query, limit, rerank=mode == "rerank", stages=stages)
        else:
            with stages.measure(f"{mode} search"):
                hits = getattr(searcher, mode)(query, limit)
        with stages.measure("load text"), self._engine.connect() as connection:
            shas = [hit.sha for hit in hits]
            rows = store.fetch_commits(connection, repo, shas)
            changed = store.load_commit_changes(connection, repo, shas)
        results = [
            ChangeResult(
                sha=hit.sha,
                authored_at=rows[hit.sha]["authored_at"],
                author=rows[hit.sha]["author"],
                subject=rows[hit.sha]["subject"],
                pr_number=rows[hit.sha]["pr_number"],
                pr_url=rows[hit.sha]["pr_url"],
                files=tuple(
                    (path, tuple(names)) for path, names in changed.get(hit.sha, {}).items()
                ),
                score=hit.score,
            )
            for hit in hits
            if hit.sha in rows  # as for code: a point whose row is gone is left out
        ]
        return results, stages

    def _snapshot(self, repo: str) -> store.Snapshot:
        with self._engine.connect() as connection:
            snapshot = store.find_snapshot(connection, repo)
        if snapshot is None:
            raise UnknownRepositoryError(f"{repo!r} is not indexed")
        return snapshot

    def _code_hits(
        self, repo: str, query: str, mode: Mode, limit: int, stages: Stages
    ) -> list[Hit]:
        searcher = self._searcher(repo, mode, stages)
        if mode in ("hybrid", "rerank"):
            return searcher.hybrid(query, limit, rerank=mode == "rerank", stages=stages)
        with stages.measure(f"{mode} search"):
            hits: list[Hit] = getattr(searcher, mode)(query, limit)
        return hits

    def _searcher(self, repo: str, mode: Mode, stages: Stages) -> Searcher:
        snapshot = self._snapshot(repo)
        return Searcher(
            engine=self._engine,
            qdrant=self._qdrant,
            collection=self._settings.qdrant_collection,
            snapshot_id=snapshot.id,
            embedder=self._embedder(snapshot.embedding_model, stages),
            reranker=self._reranker_for(mode, stages),
        )

    def _with_text(self, hits: Sequence[Hit], stages: Stages) -> list[tuple[Hit, CodeResult]]:
        """Each hit with its text. A hit whose row is gone is left out (see Searcher._rerank)."""
        with stages.measure("load text"), self._engine.connect() as connection:
            rows = store.fetch_chunks(connection, [hit.chunk_id for hit in hits])
        return [
            (
                hit,
                CodeResult(
                    hit.path,
                    hit.start_line,
                    hit.end_line,
                    hit.kind,
                    hit.symbol,
                    hit.score,
                    str(rows[hit.chunk_id]["text"]),
                ),
            )
            for hit in hits
            if hit.chunk_id in rows
        ]

    def _embedder(self, name: str, stages: Stages) -> Embedder:
        lazy = self._embedders.setdefault(name, LazyEmbedder(name, self._load_embedder))
        return _TimedEmbedder(lazy, stages, self._models)

    def _reranker_for(self, mode: Mode, stages: Stages) -> Reranker | None:
        return _TimedReranker(self._reranker, stages, self._models) if mode == "rerank" else None


@contextmanager
def _turn(lock: threading.Lock, stages: Stages) -> Iterator[None]:
    """Hold the models for one step of one request.

    Time spent waiting while another request uses them is a stage of its own,
    so that a slow search says it was slow because it queued.
    """
    if not lock.acquire(blocking=False):
        with stages.measure(_WAITING):
            lock.acquire()
    try:
        yield
    finally:
        lock.release()


class _TimedEmbedder:
    """The embedder as one request sees it.

    The model is loaded the first time a request needs it, and that time is
    reported as a stage of its own. A search by name never gets here, so it
    never waits for a model.
    """

    def __init__(self, lazy: LazyEmbedder, stages: Stages, lock: threading.Lock) -> None:
        self._lazy = lazy
        self._stages = stages
        self._lock = lock

    @property
    def name(self) -> str:
        return self._lazy.name

    @property
    def dimension(self) -> int:
        with _turn(self._lock, self._stages):
            return self._model().dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        with _turn(self._lock, self._stages):
            return self._model().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        with _turn(self._lock, self._stages):
            return self._model().embed_query(text)

    def _model(self) -> Embedder:
        if not self._lazy.loaded:
            with self._stages.measure(_LOADING):
                self._lazy.model()
        return self._lazy.model()


class _TimedReranker:
    """The reranker as one request sees it; see `_TimedEmbedder`."""

    def __init__(self, lazy: LazyReranker, stages: Stages, lock: threading.Lock) -> None:
        self._lazy = lazy
        self._stages = stages
        self._lock = lock

    @property
    def name(self) -> str:
        return self._lazy.name

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        with _turn(self._lock, self._stages):
            if not self._lazy.loaded:
                with self._stages.measure(_LOADING):
                    self._lazy.model()
            return self._lazy.score(query, texts)


def _answerer_for(model: llm.ChatModel | None) -> Answerer | None:
    if model is None:
        return None

    def answer(
        question: str,
        sources: Sequence[Source],
        followed: Followed,
        listener: ClaimListener | None,
    ) -> Answer:
        return answer_question(question, sources, model=model, followed=followed, listener=listener)

    return answer
