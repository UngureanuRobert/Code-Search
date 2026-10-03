"""Embedding and reranking models.

The rest of the code depends only on the two protocols, so where a model runs
(this machine, a rented GPU behind an HTTP endpoint) is a detail of one class.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

# Chunks are capped by size at chunking time; this is a safety net for the
# occasional very long line. It also bounds the cost of a batch on a CPU.
_MAX_TOKENS = 1024


class Embedder(Protocol):
    name: str
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class LocalEmbedder:
    """A sentence-transformers model run in this process."""

    def __init__(self, model_name: str, batch_size: int = 8) -> None:
        # Imported here: loading PyTorch takes seconds, and most commands never need it.
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        self._model.max_seq_length = _MAX_TOKENS
        self._batch_size = batch_size
        # One short encode is the version-independent way to learn the vector size.
        self.dimension = len(self._model.encode(["dimension probe"])[0])

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class LocalReranker:
    """A cross-encoder run in this process.

    Unlike an embedder it reads the query and a candidate together, which is
    more accurate and far slower, so it only sees the first few dozen results.
    """

    def __init__(self, model_name: str, batch_size: int = 8, max_tokens: int = 512) -> None:
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self._model = CrossEncoder(model_name, device="cpu", max_length=max_tokens)
        self._batch_size = batch_size

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self._model.predict(
            [(query, text) for text in texts],
            batch_size=self._batch_size,
            show_progress_bar=False,
        )
        return [float(score) for score in scores]
