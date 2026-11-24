"""Compare what PostgreSQL says is searchable with what Qdrant holds, and repair differences.

Indexing writes its two stores in an order that lets an interrupted run be
repaired by the next one. This is the check that the two do agree, and the
way back if they do not for a reason indexing cannot know about: a point
deleted by hand, a collection restored from an older backup.

Repairing never guesses content. A row without its point is marked to be
written again; a point without its row is deleted. The next `index` or
`history` run then does the writing.
"""

from __future__ import annotations

from dataclasses import dataclass

from qdrant_client import QdrantClient, models
from sqlalchemy import Engine

from codesearch import store
from codesearch.history import point_id

_PAGE = 1000


@dataclass(frozen=True, slots=True)
class Comparison:
    """How the two stores compare for one kind of thing in one repository."""

    what: str
    expected: int
    """Rows PostgreSQL says are searchable."""
    points: int
    missing: tuple[str, ...]
    """Ids PostgreSQL has and Qdrant does not."""
    orphans: tuple[str, ...]
    """Ids Qdrant has and PostgreSQL does not."""
    pending: tuple[str, ...] = ()
    """Files an interrupted run left half written; the next index run does them again."""
    updating_to: str | None = None
    """The commit an unfinished update was moving the index to."""

    @property
    def consistent(self) -> bool:
        return not (self.missing or self.orphans or self.pending or self.updating_to)


def check_index(
    repo: str, engine: Engine, qdrant: QdrantClient, collection: str
) -> Comparison | None:
    """Compare the chunks of an indexed repository with its points; None if it is not indexed."""
    with engine.connect() as connection:
        snapshot = store.find_snapshot(connection, repo)
        if snapshot is None:
            return None
        expected = set(store.searchable_chunks(connection, snapshot.id))
        pending = store.pending_files(connection, snapshot.id)
    # The chunks of pending files are left out on both sides: their points
    # may or may not be there, and that is exactly what pending means.
    points = _point_ids(qdrant, collection, repo, skip_paths=frozenset(pending))
    return Comparison(
        what="code index",
        expected=len(expected),
        points=len(points),
        missing=tuple(sorted(expected - points)),
        orphans=tuple(sorted(points - expected)),
        pending=tuple(pending),
        updating_to=snapshot.updating_to,
    )


def check_history(
    repo: str, engine: Engine, qdrant: QdrantClient, collection: str
) -> Comparison | None:
    """Compare the searchable commits of a repository with its points; None if it has no history."""
    with engine.connect() as connection:
        if store.history_state(connection, repo) is None:
            return None
        shas = store.searchable_commits(connection, repo)
    expected = {point_id(repo, sha) for sha in shas}
    points = _point_ids(qdrant, collection, repo)
    return Comparison(
        what="history",
        expected=len(expected),
        points=len(points),
        missing=tuple(sorted(expected - points)),
        orphans=tuple(sorted(points - expected)),
    )


def repair_index(repo: str, engine: Engine, qdrant: QdrantClient, collection: str) -> None:
    """Make the next `index` run rewrite what is missing, and delete what should not be there."""
    found = check_index(repo, engine, qdrant, collection)
    if found is None:
        return
    with engine.begin() as connection:
        snapshot = store.find_snapshot(connection, repo)
        assert snapshot is not None
        owners = store.searchable_chunks(connection, snapshot.id)
        paths = sorted({owners[chunk_id] for chunk_id in found.missing})
        if paths:
            store.mark_pending(connection, snapshot.id, paths)
    _delete(qdrant, collection, found.orphans)
    with engine.begin() as connection:
        store.forget_term_counts(connection, "code", snapshot.id)


def repair_history(repo: str, engine: Engine, qdrant: QdrantClient, collection: str) -> None:
    """Make the next `history` run rewrite what is missing, and delete what should not be there."""
    found = check_history(repo, engine, qdrant, collection)
    if found is None:
        return
    missing = set(found.missing)
    with engine.begin() as connection:
        shas = [
            sha
            for sha in store.searchable_commits(connection, repo)
            if point_id(repo, sha) in missing
        ]
        if shas:
            store.clear_search_texts(connection, repo, shas)
    _delete(qdrant, collection, found.orphans)
    with engine.begin() as connection:
        store.forget_term_counts(connection, "history", repo)


def _point_ids(
    qdrant: QdrantClient, collection: str, repo: str, skip_paths: frozenset[str] = frozenset()
) -> set[str]:
    """The id of every point of ``repo``, read a page at a time."""
    if not qdrant.collection_exists(collection):
        return set()
    of_repo = models.Filter(
        must=[models.FieldCondition(key="repo", match=models.MatchValue(value=repo))]
    )
    ids: set[str] = set()
    offset = None
    while True:
        points, offset = qdrant.scroll(
            collection,
            scroll_filter=of_repo,
            limit=_PAGE,
            offset=offset,
            with_payload=["path"] if skip_paths else False,
            with_vectors=False,
        )
        ids.update(
            str(point.id) for point in points if (point.payload or {}).get("path") not in skip_paths
        )
        if offset is None:
            return ids


def _delete(qdrant: QdrantClient, collection: str, ids: tuple[str, ...]) -> None:
    for start in range(0, len(ids), _PAGE):
        page: list[models.ExtendedPointId] = list(ids[start : start + _PAGE])
        qdrant.delete(collection, points_selector=models.PointIdsList(points=page))
