"""How long each stage of answering one request took.

A search is several steps in a row (find names, match keywords, embed the
question, look up vectors, fuse, rerank), and only one of them is slow. A
single total would not say which.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager


class Stages:
    """Collects the duration of named stages, in the order they first finished.

    Stages can nest. A stage's time is then its own: what its inner stages
    took is taken off, so the stages always add up to the time that passed.
    Loading a model the first time it is needed is such an inner stage; without
    this it would be counted again in whichever step happened to trigger it.
    """

    def __init__(self) -> None:
        self._milliseconds: dict[str, float] = {}
        self._inner: list[float] = []  # per stage still open: time spent in stages inside it

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        """Time the enclosed block. A stage that runs more than once is added up."""
        started = time.perf_counter()
        self._inner.append(0.0)
        try:
            yield
        finally:
            elapsed = 1000 * (time.perf_counter() - started)
            own = elapsed - self._inner.pop()
            self._milliseconds[name] = self._milliseconds.get(name, 0.0) + own
            if self._inner:
                self._inner[-1] += elapsed

    def items(self) -> list[tuple[str, float]]:
        """(stage, milliseconds) for every stage that ran."""
        return list(self._milliseconds.items())

    @property
    def total(self) -> float:
        return sum(self._milliseconds.values())
