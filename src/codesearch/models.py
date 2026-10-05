"""Embedding and reranking models.

The rest of the code depends only on the two protocols, so where a model runs
(this machine, a rented GPU behind an HTTP endpoint) is a detail of one class.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from codesearch.config import get_settings

# Chunks are capped by size at chunking time; this is a safety net for the
# occasional very long line. It also bounds the cost of a batch on a CPU.
_MAX_TOKENS = 1024


# A rough figure for code and prose alike; only used to size batches.
_CHARACTERS_PER_TOKEN = 3
# Up to this length a batch is as large as asked for; beyond it, it shrinks.
_FULL_BATCH_TOKENS = 384


def batch_size_for(longest_characters: int, limit: int) -> int:
    """How many texts to run through the model at once, given the longest of them.

    Attention compares every token with every other, so the memory a batch
    needs grows with the square of its longest text. Keeping the count times
    that square constant means a batch of long texts costs no more than a
    batch of short ones. Without this, eight 1,000-token texts need about
    seven times the memory of eight 384-token ones, which is what a 16 GB
    machine ran out of.
    """
    tokens = min(_MAX_TOKENS, longest_characters // _CHARACTERS_PER_TOKEN + 1)
    return max(1, min(limit, limit * _FULL_BATCH_TOKENS**2 // tokens**2))


class DeviceUnavailableError(RuntimeError):
    """A GPU was asked for by name and PyTorch cannot use one here."""


# How many texts go through a model at once. A GPU has the memory for large
# batches and is mostly idle on small ones; a CPU gains nothing past a few.
_BATCH_SIZE = {"cpu": 8, "cuda": 64}


def resolve_device(wanted: str, gpu_available: Callable[[], bool] | None = None) -> str:
    """Where the models run: ``cpu``, or ``cuda`` for an NVIDIA GPU.

    ``auto`` uses a GPU when PyTorch can see one. Asking for ``cuda`` by name
    where there is none is an error and not a quiet fall back to the CPU: on a
    rented GPU that fallback would cost hours of paid time before anyone
    noticed that the GPU sat idle.
    """
    if wanted == "cpu":
        return "cpu"
    if gpu_available is None:
        import torch

        gpu_available = torch.cuda.is_available
    if gpu_available():
        return "cuda"
    if wanted == "cuda":
        raise DeviceUnavailableError(
            "CODESEARCH_DEVICE is 'cuda' but PyTorch cannot use a GPU here: either this "
            "build of PyTorch has no GPU support or the NVIDIA driver is older than it "
            "needs. Check with `codesearch device`."
        )
    return "cpu"


class Embedder(Protocol):
    # Read-only on purpose: an implementation may compute them, as the lazy one does.
    @property
    def name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class LocalEmbedder:
    """A sentence-transformers model run in this process."""

    def __init__(
        self, model_name: str, batch_size: int | None = None, device: str | None = None
    ) -> None:
        # Imported here: loading PyTorch takes seconds, and most commands never need it.
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.device = resolve_device(device or get_settings().device)
        self._model = SentenceTransformer(model_name, device=self.device)
        self._model.max_seq_length = _MAX_TOKENS
        self._batch_size = batch_size or _BATCH_SIZE[self.device]
        # One short encode is the version-independent way to learn the vector size.
        self.dimension = len(self._model.encode(["dimension probe"])[0])

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            batch_size=batch_size_for(max(len(text) for text in texts), self._batch_size),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class LazyEmbedder:
    """An embedder that loads its model the first time it is needed.

    A server answers many requests that never embed anything (a search by
    name, a health check). Loading takes about a minute and over a gigabyte
    of memory, so it waits for the first request that needs it.
    """

    def __init__(self, name: str, load: Callable[[str], Embedder] = LocalEmbedder) -> None:
        self.name = name
        self._load = load
        self._model: Embedder | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def model(self) -> Embedder:
        if self._model is None:
            self._model = self._load(self.name)
        return self._model

    @property
    def dimension(self) -> int:
        return self.model().dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self.model().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.model().embed_query(text)


class LocalReranker:
    """A cross-encoder run in this process.

    Unlike an embedder it reads the query and a candidate together, which is
    more accurate and far slower, so it only sees the first few dozen results.
    """

    def __init__(
        self,
        model_name: str,
        batch_size: int | None = None,
        max_tokens: int = 512,
        device: str | None = None,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.device = resolve_device(device or get_settings().device)
        self._model = CrossEncoder(model_name, device=self.device, max_length=max_tokens)
        self._batch_size = batch_size or _BATCH_SIZE[self.device]

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self._model.predict(
            [(query, text) for text in texts],
            batch_size=self._batch_size,
            show_progress_bar=False,
        )
        return [float(score) for score in scores]


class LazyReranker:
    """A reranker that loads its model the first time it is asked to score."""

    def __init__(self, name: str, load: Callable[[str], Reranker] = LocalReranker) -> None:
        self.name = name
        self._load = load
        self._model: Reranker | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def model(self) -> Reranker:
        if self._model is None:
            self._model = self._load(self.name)
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return self.model().score(query, texts)
