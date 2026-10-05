"""The background job, run in this process against the real PostgreSQL and Qdrant.

The job is what a GitHub push ends in: fetch the new commits, bring the index
and the history to where the branch is. Here the "remote" is a second
repository on disk and the embedder is a stand-in.
"""

from __future__ import annotations

import subprocess
import uuid
from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import Engine, text

from codesearch import store, worker
from codesearch.config import Settings, get_settings
from codesearch.search import HistorySearcher, Searcher
from codesearch.verify import check_history, check_index
from conftest import CountingEmbedder, RepoBuilder, require_services

pytestmark = pytest.mark.integration

SHOP = """\
class Shop:
    def pay(self, amount):
        return amount

    def refund(self, amount):
        return -amount
"""
CHARGED = SHOP.replace("return amount\n", "return amount + 1\n")


@dataclass
class Deployment:
    """A remote repository, a clone the worker fetches into, and where the worker writes."""

    name: str
    origin: RepoBuilder
    first: str
    settings: Settings
    engine: Engine
    qdrant: QdrantClient
    embedder: CountingEmbedder

    def indexed_commit(self) -> str:
        with self.engine.connect() as connection:
            snapshot = store.find_snapshot(connection, self.name)
        assert snapshot is not None
        return snapshot.commit_sha

    def history(self) -> list[str]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                text("SELECT sha FROM commits WHERE repo = :repo ORDER BY position"),
                {"repo": self.name},
            )
            return [row.sha for row in rows]

    def consistent(self) -> bool:
        code = check_index(self.name, self.engine, self.qdrant, self.settings.qdrant_collection)
        past = check_history(
            self.name, self.engine, self.qdrant, self.settings.qdrant_history_collection
        )
        return code is not None and code.consistent and past is not None and past.consistent


@pytest.fixture
def deployment(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Deployment]:
    require_services()
    tag = uuid.uuid4().hex[:8]
    name = f"pushed-{tag}"
    origin = RepoBuilder(tmp_path_factory.mktemp("origin"))
    first = origin.commit({"shop.py": SHOP, "README.md": "# Shop\n"}, "Add the shop")
    repos = tmp_path_factory.mktemp("repos")
    subprocess.run(["git", "clone", "--quiet", str(origin.root), str(repos / name)], check=True)

    embedder = CountingEmbedder(f"fake-{tag}")
    settings = get_settings().model_copy(
        update={
            "repos_dir": repos,
            "qdrant_collection": f"test_chunks_{tag}",
            "qdrant_history_collection": f"test_history_{tag}",
            "embedding_model": embedder.name,
            "github_token": None,
        }
    )
    monkeypatch.setattr(worker, "get_settings", lambda: settings)
    monkeypatch.setattr(worker, "_embedder", lambda model: embedder)
    engine = store.get_engine()
    qdrant = QdrantClient(url=settings.qdrant_url)
    try:
        yield Deployment(name, origin, first, settings, engine, qdrant, embedder)
    finally:
        with engine.begin() as connection:
            for table in ("snapshots", "commits", "issues", "histories"):
                connection.execute(text(f"DELETE FROM {table} WHERE repo = :repo"), {"repo": name})
            connection.execute(
                text("DELETE FROM embeddings WHERE model = :model"), {"model": embedder.name}
            )
        for collection in (settings.qdrant_collection, settings.qdrant_history_collection):
            if qdrant.collection_exists(collection):
                qdrant.delete_collection(collection)


def test_a_pushed_commit_updates_the_index_and_the_history(deployment: Deployment) -> None:
    name, first = deployment.name, deployment.first
    started = worker.index_commit(name, first, "main")

    assert (started["files"], started["analyzed"]) == (2, 2)
    assert (started["history"]["commits"], started["history"]["added"]) == (1, 1)
    assert started["history"]["github"] == "the origin of the repository is not on GitHub"

    # A push the clone has not seen: the job has to fetch it before it can index it.
    second = deployment.origin.commit({"shop.py": CHARGED}, "Charge a zebra fee (#7)")
    pushed = worker.index_commit(name, second, "main")

    assert (pushed["commit_sha"], pushed["requested"]) == (second, second)
    assert (pushed["files"], pushed["analyzed"], pushed["removed"]) == (2, 1, 0)
    assert (pushed["history"]["commits"], pushed["history"]["added"]) == (2, 1)
    assert pushed["history"]["written"] == 1
    assert deployment.indexed_commit() == second

    with deployment.engine.connect() as connection:
        snapshot = store.find_snapshot(connection, name)
    assert snapshot is not None
    code = Searcher(
        engine=deployment.engine,
        qdrant=deployment.qdrant,
        collection=deployment.settings.qdrant_collection,
        snapshot_id=snapshot.id,
        embedder=deployment.embedder,
    )
    changes = HistorySearcher(
        engine=deployment.engine,
        qdrant=deployment.qdrant,
        collection=deployment.settings.qdrant_history_collection,
        repo=name,
        embedder=deployment.embedder,
    )
    # The same push is visible in both: the code as it is now, and the commit that made it so.
    assert code.symbol("Shop.pay")[0].path == "shop.py"
    assert [hit.sha for hit in changes.symbol("Shop.pay")] == [second, first]
    assert [hit.sha for hit in changes.keyword("zebra")] == [second]

    # Delivering the same push twice changes nothing, which is what makes retries safe.
    again = worker.index_commit(name, second, "main")
    assert (again["analyzed"], again["chunks"], again["embedded"]) == (0, 0, 0)
    assert (again["history"]["added"], again["history"]["written"]) == (0, 0)
    assert deployment.consistent()


def test_messages_that_arrive_late_or_out_of_order_lead_to_where_the_branch_is(
    deployment: Deployment,
) -> None:
    name, first, origin = deployment.name, deployment.first, deployment.origin
    worker.index_commit(name, first, "main")
    second = origin.commit({"shop.py": CHARGED}, "Charge a fee")
    third = origin.commit({"shop.py": CHARGED, "notes.md": "# Notes\n"}, "Add notes")

    # The message about the third push is handled before the one about the second.
    newest = worker.index_commit(name, third, "main")
    late = worker.index_commit(name, second, "main")

    assert newest["commit_sha"] == third
    assert (late["requested"], late["commit_sha"]) == (second, third)  # not moved backwards
    assert (late["analyzed"], late["removed"]) == (0, 0)
    assert deployment.indexed_commit() == third
    assert deployment.history() == [first, second, third]

    # The branch is rewritten on the remote: back to the first commit and on from there.
    origin.git("reset", "--quiet", "--hard", first)
    replacement = origin.commit({"shop.py": SHOP.replace("-amount", "0")}, "No refunds")
    replayed = worker.index_commit(name, third, "main")  # even an old message leads to the new tip

    assert replayed["commit_sha"] == replacement
    assert deployment.indexed_commit() == replacement
    assert deployment.history() == [first, replacement]  # what was rewritten away is gone
    assert deployment.consistent()

    # Without a branch, the commit that is named is the one indexed.
    exact = worker.index_commit(name, first)
    assert exact["commit_sha"] == first
    assert deployment.indexed_commit() == first
