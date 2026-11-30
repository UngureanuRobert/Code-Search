"""Search over an indexed snapshot, and over the history of a repository.

Both work the same way: single modes, and their combination by rank fusion.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import permutations
from typing import Any, Literal

from qdrant_client import QdrantClient, models
from sqlalchemy import Connection, Engine

from codesearch import store
from codesearch.graph import Node, Step, call_chains
from codesearch.indexer import DENSE, SPARSE, keyword_query, searchable_text
from codesearch.languages import is_test_path
from codesearch.lexical import query_vector
from codesearch.models import Embedder, Reranker
from codesearch.timing import Stages

QueryKind = Literal["name", "mixed", "text"]

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")
_QUOTED = re.compile(r"`([^`]+)`")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*[A-Za-z0-9_]|[A-Za-z_]")
_TEST_WORD = re.compile(r"\b(tests?|tested|testing|pytest|unittest|fixtures?|conftest)\b", re.I)
# In a project about testing those words are its subject. There a question is
# about its own tests only if it says so in one of these ways. Test files and
# test modules are what such a project finds and imports, so they name its own
# tests only as "the test files for" something.
_TEST_SUITE = re.compile(
    r"""
    \b(?:unit|integration|regression|functional|end[-\ ]to[-\ ]end)[-\ ]tests?\b
    | \btest[-\ ](?:suites?|coverage)\b
    | \btest[-\ ](?:files?|modules?)\ (?:for|of)\b
    | \b(?:which|what|any|are\ there|is\ there(?:\ a|\ any)?|where\ (?:is|are)(?:\ the)?
         |find|show(?:\ me)?|list)
      (?:\ the|\ a|\ all)?\ tests?\ (?:for|of|that|which|checks?|covers?|verify|verifies
         |exercises?|asserts?)\b
    | \btested\b
    | \b(?:tests?|testing)/
    """,
    re.IGNORECASE | re.VERBOSE,
)

# How many results each mode contributes before fusion, and how many of the
# fused results the reranker reads. Conventional values, not tuned on the benchmark.
_POOL = 30
_RERANK_POOL = 30
_RRF_K = 60
# A symbol match at or above this score is an exact name, not a lookalike.
_EXACT = 0.7
# Following calls between two named definitions: how many calls a chain may
# have, how many alternative chains are shown, and how many of the sources are
# always left to the search itself.
_MAX_CALLS = 4
_MAX_CHAINS = 2
_KEPT_FOR_SEARCH = 2
# A name in a question may fit several definitions; more than this and it names nothing.
_MAX_NAMED = 3
# A project is about testing when this much of its own code, outside its tests, is named so.
_TESTING_SHARE = 0.05
_TESTING_NAMES = 20


@dataclass(frozen=True, slots=True)
class Hit:
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    kind: str
    symbol: str | None
    score: float


# How the sources that came from following calls are laid out: as a chain,
# each calling the next, or as one function followed by what it calls.
Layout = Literal["", "chain", "calls"]


@dataclass(frozen=True, slots=True)
class Followed:
    """How many of the first sources of an answer came from the call graph, and in what layout."""

    count: int = 0
    layout: Layout = ""
    calls: tuple[tuple[str, ...], ...] = ()
    """The names the graph gave. For a chain, each way from one end to the other,
    in call order. Otherwise one list: the function, then everything it calls,
    whether or not there was room for it among the sources."""


def code_names(query: str) -> list[str]:
    """Words in a question that look like names from code rather than English."""
    names = _QUOTED.findall(query)
    for position, word in enumerate(_WORD.findall(_QUOTED.sub(" ", query))):
        if _looks_like_code(word, first=position == 0):
            names.append(word)
    return list(dict.fromkeys(names))


def _looks_like_code(word: str, first: bool) -> bool:
    if "_" in word or "." in word:
        return True  # snake_case, CONSTANT_CASE, dotted.name
    if word.isupper():
        return False  # HTTP, URL, TLS are acronyms in a sentence
    if any(character.isupper() for character in word[1:]):
        return True  # AsyncClient, getUser, HTTPTransport
    # English does not capitalize a word mid-sentence; a class name does.
    return word[0].isupper() and not first


def classify(query: str) -> QueryKind:
    """``name``: only an identifier; ``mixed``: a sentence naming one; ``text``: plain words."""
    stripped = query.strip()
    if _IDENTIFIER.fullmatch(stripped):
        return "name"
    return "mixed" if code_names(stripped) else "text"


def about_tests(
    query: str,
    *,
    testing_project: bool = False,
    is_code: Callable[[str], bool] = lambda name: False,
) -> bool:
    """Whether a question is about the tests themselves: it says so, or names one.

    In a ``testing_project`` the plain words for tests are what its code is
    about, so they say nothing. ``is_code`` tells a name that only looks like a
    test (``TestClient``, ``TestReport``) because it is defined in the code.
    """
    if (_TEST_SUITE if testing_project else _TEST_WORD).search(query):
        return True
    return any(
        name.rpartition(".")[2].lower().startswith("test") and not is_code(name)
        for name in code_names(query)
    )


def wants_code_only(
    query: str,
    *,
    testing_project: bool = False,
    is_code: Callable[[str], bool] = lambda name: False,
) -> bool:
    """Whether the combined search leaves test files out for this query.

    Someone asking how something works wants the code that does it. The tests
    of that code read much like it and there are often more of them: on the
    benchmark repository they took a quarter of the places the reranker reads.
    They stay in when the question is about tests, and when it is only a
    name: that definition is wanted wherever it lives.
    """
    return classify(query) != "name" and not about_tests(
        query, testing_project=testing_project, is_code=is_code
    )


def fuse(result_lists: Sequence[Sequence[Hit]], k: int = _RRF_K) -> list[Hit]:
    """Reciprocal rank fusion.

    Each list contributes ``1 / (k + rank)`` per result. Only positions are
    used, because a BM25 score, a cosine similarity and a name-match score
    are not on comparable scales.
    """
    first_seen: dict[str, Hit] = {}
    for hits in result_lists:
        for hit in hits:
            first_seen.setdefault(hit.chunk_id, hit)
    ranked = fuse_ranks([[hit.chunk_id for hit in hits] for hits in result_lists], k)
    return [replace(first_seen[chunk_id], score=score) for chunk_id, score in ranked]


def fuse_ranks(ranked_ids: Sequence[Sequence[str]], k: int = _RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion over lists of ids; returns (id, score), best first."""
    scores: dict[str, float] = {}
    for ids in ranked_ids:
        for rank, key in enumerate(ids, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class Searcher:
    def __init__(
        self,
        *,
        engine: Engine,
        qdrant: QdrantClient,
        collection: str,
        snapshot_id: int,
        embedder: Embedder,
        reranker: Reranker | None = None,
    ) -> None:
        self._engine = engine
        self._qdrant = qdrant
        self._collection = collection
        self._snapshot_id = snapshot_id
        self._embedder = embedder
        self._reranker = reranker
        in_snapshot = models.FieldCondition(
            key="snapshot_id", match=models.MatchValue(value=snapshot_id)
        )
        self._filter = models.Filter(must=[in_snapshot])
        self._code_only = models.Filter(
            must=[in_snapshot],
            must_not=[models.FieldCondition(key="test", match=models.MatchValue(value=True))],
        )
        self._testing_project: bool | None = None

    def wants_code_only(self, query: str) -> bool:
        """Whether the combined search leaves test files out of this repository for ``query``."""
        if classify(query) == "name":
            return False
        with self._engine.connect() as connection:
            if self._testing_project is None:
                total, about_testing = store.testing_vocabulary(connection, self._snapshot_id)
                self._testing_project = (
                    about_testing >= _TESTING_NAMES and about_testing >= _TESTING_SHARE * total
                )
            return wants_code_only(
                query,
                testing_project=self._testing_project,
                is_code=lambda name: store.defined_outside_tests(
                    connection, self._snapshot_id, name
                ),
            )

    def symbol(self, query: str, limit: int = 10) -> list[Hit]:
        """Definitions whose name is, or resembles, a name in the query."""
        stripped = query.strip()
        names = [stripped] if classify(stripped) == "name" else code_names(stripped)
        best: dict[str, Hit] = {}
        with self._engine.connect() as connection:
            for name in names:
                for row in store.search_symbols(connection, self._snapshot_id, name, limit):
                    hit = _hit(row, float(row["score"]))
                    if hit.chunk_id not in best or hit.score > best[hit.chunk_id].score:
                        best[hit.chunk_id] = hit
        return sorted(best.values(), key=lambda hit: hit.score, reverse=True)[:limit]

    def keyword(self, query: str, limit: int = 10, *, code_only: bool = False) -> list[Hit]:
        """BM25 over code-aware tokens. ``code_only`` leaves test files out."""
        terms, _ = query_vector(query)
        if not terms:
            return []
        vector = keyword_query(
            self._engine, self._qdrant, self._collection, "code", self._snapshot_id, terms
        )
        return self._query(vector, SPARSE, limit, code_only)

    def semantic(self, query: str, limit: int = 10) -> list[Hit]:
        """Nearest chunks by embedding."""
        return self._query(self._embedder.embed_query(query), DENSE, limit)

    def hybrid(
        self, query: str, limit: int = 10, rerank: bool = False, stages: Stages | None = None
    ) -> list[Hit]:
        """All three modes fused, optionally reordered by the reranker.

        ``stages``, when given, receives how long each step took.
        """
        stages = stages or Stages()
        with stages.measure("classify"):
            kind = classify(query)
            code_only = self.wants_code_only(query)
        with stages.measure("symbol search"):
            symbol_hits = self.symbol(query, _POOL)
        if kind != "name":
            # A lookalike match forgives a typo when the whole query is a name.
            # Inside a sentence it would let any word that resembles some
            # symbol vote in the fusion, so there only exact names count.
            symbol_hits = [hit for hit in symbol_hits if hit.score >= _EXACT]
        if code_only:
            symbol_hits = [hit for hit in symbol_hits if not is_test_path(hit.path)]
        with stages.measure("keyword search"):
            keyword_hits = self.keyword(query, _POOL, code_only=code_only)
        with stages.measure("embed question"):
            vector = self._embedder.embed_query(query)
        with stages.measure("vector search"):
            semantic_hits = self._query(vector, DENSE, _POOL, code_only)
        with stages.measure("fusion"):
            fused = fuse([symbol_hits, keyword_hits, semantic_hits])

        if kind == "name":
            # Someone who types exactly a name wants its definition. No model
            # is better at that than the symbol table, so exact matches lead.
            exact = [hit for hit in symbol_hits if hit.score >= _EXACT]
            # With no exact match the query is most likely a misspelt name, and
            # the single nearest name is the best guess.
            leading = exact or symbol_hits[:1]
            pinned = {hit.chunk_id for hit in leading}
            return (leading + [hit for hit in fused if hit.chunk_id not in pinned])[:limit]

        if rerank and self._reranker is not None:
            with stages.measure("rerank"):
                fused = self._rerank(query, fused[:_RERANK_POOL]) + fused[_RERANK_POOL:]
        return fused[:limit]

    def sources(
        self, query: str, limit: int = 8, stages: Stages | None = None
    ) -> tuple[list[Hit], Followed]:
        """What an answer is written from, and which of it came from following calls.

        The reranked search finds what resembles the question. A question such
        as "how does `Client.get` end up in `HTTPTransport.handle_request`"
        needs the functions in between, which it does not name and which need
        not resemble it; "what happens when `Client.send` is called" needs the
        functions it calls. The reference graph knows both, so they are put
        first, in call order.
        """
        stages = stages or Stages()
        hits = self.hybrid(query, limit, rerank=True, stages=stages)
        with stages.measure("follow calls"):
            return self.with_calls(query, hits, limit)

    def with_calls(self, query: str, hits: Sequence[Hit], limit: int) -> tuple[list[Hit], Followed]:
        """Search results with the calls the query asks about put first, if it asks about any."""
        room = limit - _KEPT_FOR_SEARCH
        followed, names = self._chain(query, room)
        layout: Layout = "chain"
        if not followed:
            (followed, names), layout = self._callees(query, room), "calls"
        if not followed:
            return list(hits)[:limit], Followed()
        placed = {hit.chunk_id for hit in followed}
        rest = [hit for hit in hits if hit.chunk_id not in placed]
        return (followed + rest)[:limit], Followed(len(followed), layout, names)

    def chain(self, query: str, limit: int) -> list[Hit]:
        """The code along the calls that join two definitions the query names, in call order."""
        return self._chain(query, limit)[0]

    def callees(self, query: str, limit: int) -> list[Hit]:
        """The one function a query names and, after it, what it calls, in the order of the calls.

        Only when the query names exactly one definition and it is clear which:
        a question about two things is not a question about what one of them does.
        """
        return self._callees(query, limit)[0]

    def _chain(self, query: str, limit: int) -> tuple[list[Hit], tuple[tuple[str, ...], ...]]:
        """The chunks of `chain`, and the names along each of the chains they show."""
        if limit < 1:
            return [], ()
        with self._engine.connect() as connection:
            named = self._named(connection, query)
            if len(named) < 2:
                return [], ()

            calls: dict[Node, dict[Node, int]] = defaultdict(dict)
            for row in store.load_calls(connection, self._snapshot_id):
                caller = (row["source_path"], row["source_qualname"])
                # The first place a function calls another is enough to show that it does.
                calls[caller].setdefault((row["target_path"], row["target_qualname"]), row["line"])
            reachable = {caller: list(callees.items()) for caller, callees in calls.items()}
            chains: list[tuple[list[Step], Node]] = []
            for first, second in permutations(named, 2):
                for start in named[first]:
                    for end in named[second]:
                        found_chains = call_chains(reachable, start, end, _MAX_CALLS)
                        chains += [(steps, end) for steps in found_chains]
            # The shortest explanation first; `sorted` keeps the order stable.
            chains.sort(key=lambda chain: len(chain[0]))

            places: list[tuple[str, int]] = []
            names = []
            for steps, end in chains[:_MAX_CHAINS]:
                span = store.find_symbol_span(connection, self._snapshot_id, *end)
                places += [(node[0], line) for node, line in steps]
                places += [(end[0], span[0])] if span else []
                names.append((*(node[1] for node, _ in steps), end[1]))
            found = self._chunks_at(connection, places, limit)
            return found, tuple(names) if found else ()

    def _callees(self, query: str, limit: int) -> tuple[list[Hit], tuple[tuple[str, ...], ...]]:
        """The chunks of `callees`, and the names of the function and of all it calls."""
        if limit < 2:
            return [], ()
        with self._engine.connect() as connection:
            named = list(self._named(connection, query).values())
            if len(named) != 1 or len(named[0]) != 1:
                return [], ()
            start = named[0][0]
            called = store.calls_of(connection, self._snapshot_id, *start)
            span = store.find_symbol_span(connection, self._snapshot_id, *start)
            if not called or span is None:
                return [], ()
            places = [(start[0], span[0])]
            for row in called:
                target = store.find_symbol_span(
                    connection, self._snapshot_id, row["target_path"], row["target_qualname"]
                )
                places += [(row["target_path"], target[0])] if target else []
            names = (start[1], *(str(row["target_qualname"]) for row in called))
            return self._chunks_at(connection, places, limit), (names,)

    def _named(self, connection: Connection, query: str) -> dict[str, list[Node]]:
        """Per name in the query that is exactly the name of a definition: which definitions."""
        code_only = self.wants_code_only(query)
        named: dict[str, list[Node]] = {}
        for name in code_names(query):
            rows = store.search_symbols(connection, self._snapshot_id, name, _MAX_NAMED + 1)
            best = [row for row in rows if row["score"] == rows[0]["score"]]
            found = [
                (str(row["path"]), str(row["matched"]))
                for row in best
                if row["score"] >= _EXACT and not (code_only and is_test_path(row["path"]))
            ]
            if 0 < len(found) <= _MAX_NAMED:
                named[name] = found
        return named

    def _chunks_at(
        self, connection: Connection, places: Sequence[tuple[str, int]], limit: int
    ) -> list[Hit]:
        """The chunks that hold these lines, in order, each once."""
        hits: dict[str, Hit] = {}
        for path, line in places:
            chunk = store.chunk_at(connection, self._snapshot_id, path, line)
            if chunk is not None and len(hits) < limit:
                hits.setdefault(chunk["chunk_id"], _hit(chunk, 1.0))
        return list(hits.values())

    def _rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        assert self._reranker is not None
        with self._engine.connect() as connection:
            rows = store.fetch_chunks(connection, [hit.chunk_id for hit in hits])
        # The order of writes keeps points and rows together. Should the two
        # stores disagree anyway, a result without its text is left out
        # rather than failing the whole search; `codesearch verify` finds it.
        hits = [hit for hit in hits if hit.chunk_id in rows]
        texts = [
            searchable_text(
                hit.path,
                hit.symbol,
                str(rows[hit.chunk_id]["text"]),
                section=hit.kind == "section",
            )
            for hit in hits
        ]
        scores = self._reranker.score(query, texts)
        ranked = sorted(zip(hits, scores, strict=True), key=lambda pair: pair[1], reverse=True)
        return [replace(hit, score=score) for hit, score in ranked]

    def _query(self, vector: Any, using: str, limit: int, code_only: bool = False) -> list[Hit]:
        response = self._qdrant.query_points(
            collection_name=self._collection,
            query=vector,
            using=using,
            query_filter=self._code_only if code_only else self._filter,
            limit=limit,
            with_payload=True,
        )
        return [
            _hit({"chunk_id": str(point.id), **(point.payload or {})}, point.score)
            for point in response.points
        ]


@dataclass(frozen=True, slots=True)
class CommitHit:
    sha: str
    score: float


class HistorySearcher:
    """Search over the commits of a repository: which change did this?"""

    def __init__(
        self,
        *,
        engine: Engine,
        qdrant: QdrantClient,
        collection: str,
        repo: str,
        embedder: Embedder,
        reranker: Reranker | None = None,
    ) -> None:
        self._engine = engine
        self._qdrant = qdrant
        self._collection = collection
        self._repo = repo
        self._embedder = embedder
        self._reranker = reranker

    def symbol(self, query: str, limit: int = 10) -> list[CommitHit]:
        """Commits that changed a definition or a file named in the query, newest first."""
        names = [single] if (single := _single_name(query)) else code_names(query)
        with self._engine.connect() as connection:
            found = [store.commits_changing(connection, self._repo, name, limit) for name in names]
        # With several names, a commit that changed more of them comes first.
        return [CommitHit(sha, score) for sha, score in fuse_ranks(found)][:limit]

    def keyword(self, query: str, limit: int = 10) -> list[CommitHit]:
        """BM25 over commit messages, pull request text and the names of what changed."""
        terms, _ = query_vector(query, versions=True)
        if not terms:
            return []
        vector = keyword_query(
            self._engine, self._qdrant, self._collection, "history", self._repo, terms
        )
        return self._query(vector, SPARSE, limit)

    def semantic(self, query: str, limit: int = 10) -> list[CommitHit]:
        """Nearest commits by embedding."""
        return self._query(self._embedder.embed_query(query), DENSE, limit)

    def hybrid(
        self, query: str, limit: int = 10, rerank: bool = False, stages: Stages | None = None
    ) -> list[CommitHit]:
        """Keyword and semantic search fused, optionally reordered by the reranker.

        ``stages``, when given, receives how long each step took.
        """
        stages = stages or Stages()
        if _single_name(query):
            # Someone who types exactly a name wants that definition's own
            # history, and the table of what each commit changed has it.
            with stages.measure("symbol search"):
                history = self.symbol(query, limit)
            if history:
                return history

        with stages.measure("keyword search"):
            lists = [self.keyword(query, _POOL)]
        with stages.measure("embed question"):
            vector = self._embedder.embed_query(query)
        with stages.measure("vector search"):
            lists.append(self._query(vector, DENSE, _POOL))
        with stages.measure("symbol search"), self._engine.connect() as connection:
            named = [
                qualname
                for name in code_names(query)
                for qualname in store.changed_qualnames(connection, self._repo, name)
            ]
        if named:
            # The question names code. Among the commits that changed that
            # code, the ones closest in meaning get a third vote.
            with stages.measure("vector search"):
                lists.append(self._query(vector, DENSE, _POOL, touched=named))
        with stages.measure("fusion"):
            fused = [
                CommitHit(sha, score)
                for sha, score in fuse_ranks([[h.sha for h in hits] for hits in lists])
            ]

        if rerank and self._reranker is not None:
            with stages.measure("rerank"):
                head = fused[:_RERANK_POOL]
                with self._engine.connect() as connection:
                    rows = store.fetch_commits(connection, self._repo, [hit.sha for hit in head])
                scores = self._reranker.score(
                    query, [str(rows[hit.sha]["search_text"]) for hit in head]
                )
                ranked = sorted(
                    zip(head, scores, strict=True), key=lambda pair: pair[1], reverse=True
                )
                fused = [replace(hit, score=score) for hit, score in ranked] + fused[_RERANK_POOL:]
        return fused[:limit]

    def _query(
        self, vector: Any, using: str, limit: int, touched: Sequence[str] | None = None
    ) -> list[CommitHit]:
        conditions: list[Any] = [
            models.FieldCondition(key="repo", match=models.MatchValue(value=self._repo))
        ]
        if touched is not None:
            conditions.append(
                models.FieldCondition(key="touched", match=models.MatchAny(any=list(touched)))
            )
        response = self._qdrant.query_points(
            collection_name=self._collection,
            query=vector,
            using=using,
            query_filter=models.Filter(must=conditions),
            limit=limit,
            with_payload=["sha"],
        )
        return [
            CommitHit(str((point.payload or {})["sha"]), point.score) for point in response.points
        ]


def _single_name(query: str) -> str | None:
    """The query itself, if it is one name or one file path with nothing around it."""
    stripped = query.strip()
    is_path = "/" in stripped and not any(character.isspace() for character in stripped)
    return stripped if stripped and (is_path or classify(stripped) == "name") else None


def _hit(row: store.Row, score: float) -> Hit:
    return Hit(
        chunk_id=str(row["chunk_id"]),
        path=str(row["path"]),
        start_line=int(row["start_line"]),
        end_line=int(row["end_line"]),
        kind=str(row["kind"]),
        symbol=row["symbol"],
        score=score,
    )
