"""Keyword search for code: tokenization and BM25 weights.

A general-purpose tokenizer treats ``get_user_by_id`` or ``AsyncClient`` as
one opaque word, so a search for "user" or "client" misses them. Here each
identifier is indexed whole and also by its parts.
"""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from collections.abc import Iterable

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
# 3.7, 0.28.1, v2.0 (without the v). Not 1.2.x, and not the digits inside a name.
_VERSION = re.compile(r"(?<![\w.])v?(\d+(?:\.\d+)+)(?![\w.]*\w)")
# HTTPStatusError -> HTTP, Status, Error; parse2xx -> parse, 2, xx
_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")

# The usual BM25 constants: K1 caps the effect of repetition, B scales the
# penalty for long documents.
_K1 = 1.2
_B = 0.75


def tokenize(text: str, versions: bool = False) -> list[str]:
    """Lowercase tokens: every identifier whole, plus its camelCase and snake_case parts.

    With ``versions``, dotted numbers such as ``3.7`` or ``0.28.1`` are tokens
    too. Otherwise they fall apart into single digits, which are dropped as
    noise. Commit messages are full of them ("Drop support for Python 3.7"),
    so history is searched with this on. Code is not: its index and the
    measurements made on it predate the option.
    """
    tokens: list[str] = _VERSION.findall(text) if versions else []
    for word in _WORD.findall(text):
        whole = word.strip("_").lower()
        if len(whole) < 2:
            continue
        tokens.append(whole)
        parts = [part.lower() for part in _PART.findall(word)]
        if len(parts) > 1:
            tokens.extend(part for part in parts if len(part) > 1)
    return tokens


def _index(token: str) -> int:
    # Qdrant addresses sparse dimensions by integer. A stable hash avoids
    # keeping a vocabulary; collisions among 2^32 values are negligible here.
    return zlib.crc32(token.encode())


# BM25 compares a document's length with the average length. Using the real
# average would make every stored vector depend on every other document, so
# changing one file would silently change the weights of all the others. A
# fixed reference keeps a chunk's vector a function of that chunk alone.
REFERENCE_LENGTH = 256.0


def document_vector(
    tokens: Iterable[str], average_length: float = REFERENCE_LENGTH
) -> tuple[list[int], list[float]]:
    """BM25 term weights for one document, without the IDF factor.

    The rarity of a term comes with the query (see `rarity`), so a document's
    vector stays a function of that document alone.
    """
    counts = Counter(tokens)
    length = sum(counts.values())
    norm = _K1 * (1 - _B + _B * length / average_length) if average_length else _K1
    weights: dict[int, float] = {}
    for token, count in counts.items():
        index = _index(token)
        weights[index] = weights.get(index, 0.0) + count * (_K1 + 1) / (count + norm)
    return list(weights), list(weights.values())


def query_vector(text: str, versions: bool = False) -> tuple[list[int], list[float]]:
    indices = sorted({_index(token) for token in tokenize(text, versions)})
    return indices, [1.0] * len(indices)


def rarity(documents: int, total: int) -> float:
    """The IDF of a term that ``documents`` of ``total`` documents hold.

    Always counted within one repository. Repositories share a collection, and
    a word common in one says nothing about how telling it is in another.
    """
    return math.log((total - documents + 0.5) / (documents + 0.5) + 1)
