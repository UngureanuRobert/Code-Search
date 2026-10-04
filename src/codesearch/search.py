"""Search over an indexed snapshot: three single modes and their combination."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from qdrant_client import QdrantClient, models
from sqlalchemy import Engine

from codesearch import store
from codesearch.indexer import DENSE, SPARSE, searchable_text
from codesearch.lexical import query_vector
from codesearch.models import Embedder, Reranker

QueryKind = Literal["name", "mixed", "text"]

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")
_QUOTED = re.compile(r"`([^`]+)`")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*[A-Za-z0-9_]|[A-Za-z_]")

# How many results each mode contributes before fusion, and how many of the
# fused results the reranker reads. Conventional values, not tuned on the benchmark.
_POOL = 30
_RERANK_POOL = 30
_RRF_K = 60
# A symbol match at or above this score is an exact name, not a lookalike.
_EXACT = 0.7


@dataclass(frozen=True, slots=True)
class Hit:
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    kind: str
    symbol: str | None
    score: float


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


def fuse(result_lists: Sequence[Sequence[Hit]], k: int = _RRF_K) -> list[Hit]:
    """Reciprocal rank fusion.

    Each list contributes ``1 / (k + rank)`` per result. Only positions are
    used, because a BM25 score, a cosine similarity and a name-match score
    are not on comparable scales.
    """
    scores: dict[str, float] = {}
    first_seen: dict[str, Hit] = {}
    for hits in result_lists:
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(hit.chunk_id, hit)
    ordered = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)
    return [replace(first_seen[chunk_id], score=scores[chunk_id]) for chunk_id in ordered]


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
        self._filter = models.Filter(
            must=[
                models.FieldCondition(key="snapshot_id", match=models.MatchValue(value=snapshot_id))
            ]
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

    def keyword(self, query: str, limit: int = 10) -> list[Hit]:
        """BM25 over code-aware tokens."""
        indices, values = query_vector(query)
        if not indices:
            return []
        return self._query(models.SparseVector(indices=indices, values=values), SPARSE, limit)

    def semantic(self, query: str, limit: int = 10) -> list[Hit]:
        """Nearest chunks by embedding."""
        return self._query(self._embedder.embed_query(query), DENSE, limit)

    def hybrid(self, query: str, limit: int = 10, rerank: bool = False) -> list[Hit]:
        """All three modes fused, optionally reordered by the reranker."""
        kind = classify(query)
        symbol_hits = self.symbol(query, _POOL)
        if kind != "name":
            # A lookalike match forgives a typo when the whole query is a name.
            # Inside a sentence it would let any word that resembles some
            # symbol vote in the fusion, so there only exact names count.
            symbol_hits = [hit for hit in symbol_hits if hit.score >= _EXACT]
        fused = fuse([symbol_hits, self.keyword(query, _POOL), self.semantic(query, _POOL)])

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
            fused = self._rerank(query, fused[:_RERANK_POOL]) + fused[_RERANK_POOL:]
        return fused[:limit]

    def _rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        assert self._reranker is not None
        with self._engine.connect() as connection:
            rows = store.fetch_chunks(connection, [hit.chunk_id for hit in hits])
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

    def _query(self, vector: Any, using: str, limit: int) -> list[Hit]:
        response = self._qdrant.query_points(
            collection_name=self._collection,
            query=vector,
            using=using,
            query_filter=self._filter,
            limit=limit,
            with_payload=True,
        )
        return [
            _hit({"chunk_id": str(point.id), **(point.payload or {})}, point.score)
            for point in response.points
        ]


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
