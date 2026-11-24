"""A word's weight in keyword search is counted within one repository.

Repositories share a Qdrant collection. If rarity were measured over the
collection, adding one repository would reorder the results of every other.
Runs against the real PostgreSQL and Qdrant from compose.yaml.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models
from sqlalchemy import text

from codesearch import store
from codesearch.config import get_settings
from codesearch.history import update_history
from codesearch.indexer import SPARSE, index_repository
from codesearch.lexical import rarity
from codesearch.search import HistorySearcher, Searcher
from codesearch.verify import repair_history
from conftest import CountingEmbedder, RepoBuilder, require_services

pytestmark = pytest.mark.integration


class World:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.tag = uuid.uuid4().hex[:8]
        self.engine = store.get_engine()
        self.qdrant = QdrantClient(url=get_settings().qdrant_url)
        self.code = f"test_terms_code_{self.tag}"
        self.history = f"test_terms_history_{self.tag}"
        self.embedder = CountingEmbedder(f"fake-{self.tag}")

    def name(self, name: str) -> str:
        return f"{name}-{self.tag}"

    def repo(self, name: str) -> RepoBuilder:
        folder = self.root / name
        folder.mkdir()
        return RepoBuilder(folder)

    def read_history(self, repo: RepoBuilder, name: str) -> HistorySearcher:
        update_history(
            repo.root,
            "HEAD",
            self.name(name),
            embedder=self.embedder,
            engine=self.engine,
            qdrant=self.qdrant,
            collection=self.history,
        )
        return HistorySearcher(
            engine=self.engine,
            qdrant=self.qdrant,
            collection=self.history,
            repo=self.name(name),
            embedder=self.embedder,
        )

    def index(self, repo: RepoBuilder, name: str) -> Searcher:
        report = index_repository(
            repo.root,
            "HEAD",
            self.name(name),
            embedder=self.embedder,
            engine=self.engine,
            qdrant=self.qdrant,
            collection=self.code,
        )
        return Searcher(
            engine=self.engine,
            qdrant=self.qdrant,
            collection=self.code,
            snapshot_id=report.snapshot_id,
            embedder=self.embedder,
        )

    def modifier(self, collection: str) -> models.Modifier | None:
        sparse = self.qdrant.get_collection(collection).config.params.sparse_vectors
        assert sparse is not None
        return sparse[SPARSE].modifier

    def close(self) -> None:
        with self.engine.begin() as connection:
            for table in ("snapshots", "commits", "issues", "histories"):
                connection.execute(
                    text(f"DELETE FROM {table} WHERE repo LIKE :tag"), {"tag": f"%-{self.tag}"}
                )
            connection.execute(
                text("DELETE FROM embeddings WHERE model LIKE :tag"), {"tag": f"%-{self.tag}"}
            )
        for collection in (self.code, self.history):
            if self.qdrant.collection_exists(collection):
                self.qdrant.delete_collection(collection)


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    require_services()
    made = World(tmp_path)
    try:
        yield made
    finally:
        made.close()


def _rare_word_history(world: World) -> tuple[RepoBuilder, str]:
    """`beta` is rare here and `alpha` common; returns the repository and the `beta` commit."""
    repo = world.repo("first")
    repo.commit({"a.py": "x = 1\n"}, "alpha one")
    repo.commit({"a.py": "x = 2\n"}, "alpha two")
    rare = repo.commit({"a.py": "x = 3\n"}, "beta three")
    return repo, rare


def test_history_ranks_the_same_whatever_else_is_indexed(world: World) -> None:
    repo, rare = _rare_word_history(world)
    searcher = world.read_history(repo, "first")
    assert searcher.keyword("alpha beta")[0].sha == rare

    # In this one `beta` is everywhere. Over the whole collection it would now
    # count as the common word, and `alpha` would come first in the repository above.
    other = world.repo("other")
    for number in range(12):
        other.commit({"b.py": f"y = {number}\n"}, f"beta {number}")
    world.read_history(other, "other")

    assert searcher.keyword("alpha beta")[0].sha == rare


def test_code_ranks_the_same_whatever_else_is_indexed(world: World) -> None:
    repo = world.repo("first")
    repo.commit(
        {
            "one.py": "# alpha\nvalue = 1\n",
            "two.py": "# alpha\nvalue = 2\n",
            "six.py": "# beta\nvalue = 3\n",
        }
    )
    searcher = world.index(repo, "first")
    assert searcher.keyword("alpha beta")[0].path == "six.py"

    other = world.repo("other")
    other.commit({f"f{n}.py": f"# beta\nvalue = {n}\n" for n in range(12)})
    world.index(other, "other")

    assert searcher.keyword("alpha beta")[0].path == "six.py"


def test_an_update_counts_the_new_text(world: World) -> None:
    repo = world.repo("first")
    repo.commit({"one.py": "# alpha\nvalue = 1\n", "two.py": "# gamma\nvalue = 2\n"})
    first = world.index(repo, "first")
    assert first.keyword("zebra") == []

    repo.commit({"two.py": "# zebra\nvalue = 2\n"})
    searcher = world.index(repo, "first")

    assert [hit.path for hit in searcher.keyword("zebra")] == ["two.py"]
    with world.engine.connect() as connection:
        snapshot = store.find_snapshot(connection, world.name("first"))
        assert snapshot is not None
        rows = connection.execute(
            text("SELECT count(*) FROM code_terms WHERE snapshot_id = :s"), {"s": snapshot.id}
        ).scalar_one()
    assert rows > 0


def test_an_index_from_before_is_counted_when_first_searched(world: World) -> None:
    repo, rare = _rare_word_history(world)
    searcher = world.read_history(repo, "first")
    # As an older version left it: IDF over the collection, and no counts.
    world.qdrant.update_collection(
        world.history,
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    with world.engine.begin() as connection:
        store.forget_term_counts(connection, "history", world.name("first"))

    assert searcher.keyword("alpha beta")[0].sha == rare

    assert world.modifier(world.history) == models.Modifier.NONE
    with world.engine.connect() as connection:
        found = store.term_counts(connection, "history", world.name("first"), [])
    assert found is not None
    assert found[0] == 3


def test_removing_a_repository_removes_its_counts(world: World) -> None:
    repo, _ = _rare_word_history(world)
    world.read_history(repo, "first")
    query = text("SELECT count(*) FROM history_terms WHERE repo = :repo")
    with world.engine.begin() as connection:
        assert connection.execute(query, {"repo": world.name("first")}).scalar_one() > 0
        store.delete_repository(connection, world.name("first"))
        assert connection.execute(query, {"repo": world.name("first")}).scalar_one() == 0


def test_a_repair_has_the_terms_counted_again(world: World) -> None:
    repo, rare = _rare_word_history(world)
    searcher = world.read_history(repo, "first")

    repair_history(world.name("first"), world.engine, world.qdrant, world.history)

    with world.engine.connect() as connection:
        assert store.term_counts(connection, "history", world.name("first"), []) is None
    assert searcher.keyword("alpha beta")[0].sha == rare


def test_a_rarer_word_weighs_more() -> None:
    assert rarity(1, 100) > rarity(50, 100) > rarity(100, 100) > 0
