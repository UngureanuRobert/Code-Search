"""The background job, run in this process against the real PostgreSQL and Qdrant.

The job is what a GitHub push ends in: fetch the new commits, bring the index
to the pushed commit, bring the history to it. Here the "remote" is a second
repository on disk and the embedder is a stand-in.
"""

from __future__ import annotations

import subprocess
import uuid

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import text

from codesearch import store, worker
from codesearch.config import get_settings
from codesearch.search import HistorySearcher, Searcher
from conftest import CountingEmbedder, RepoBuilder, require_services

pytestmark = pytest.mark.integration

SHOP = """\
class Shop:
    def pay(self, amount):
        return amount

    def refund(self, amount):
        return -amount
"""


def test_a_pushed_commit_updates_the_index_and_the_history(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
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
        started = worker.index_commit(name, first)

        assert (started["files"], started["analyzed"]) == (2, 2)
        assert (started["history"]["commits"], started["history"]["added"]) == (1, 1)
        assert started["history"]["github"] == "the origin of the repository is not on GitHub"

        # A push the clone has not seen: the job has to fetch it before it can index it.
        second = origin.commit(
            {"shop.py": SHOP.replace("return amount\n", "return amount + 1\n")},
            "Charge a zebra fee (#7)",
        )
        pushed = worker.index_commit(name, second)

        assert pushed["commit_sha"] == second
        assert (pushed["files"], pushed["analyzed"], pushed["removed"]) == (2, 1, 0)
        assert (pushed["history"]["commits"], pushed["history"]["added"]) == (2, 1)
        assert pushed["history"]["written"] == 1

        with engine.connect() as connection:
            snapshot = store.find_snapshot(connection, name)
        assert snapshot is not None
        assert snapshot.commit_sha == second
        code = Searcher(
            engine=engine,
            qdrant=qdrant,
            collection=settings.qdrant_collection,
            snapshot_id=snapshot.id,
            embedder=embedder,
        )
        changes = HistorySearcher(
            engine=engine,
            qdrant=qdrant,
            collection=settings.qdrant_history_collection,
            repo=name,
            embedder=embedder,
        )
        # The same push is visible in both: the code as it is now, and the commit that made it so.
        assert code.symbol("Shop.pay")[0].path == "shop.py"
        assert [hit.sha for hit in changes.symbol("Shop.pay")] == [second, first]
        assert [hit.sha for hit in changes.keyword("zebra")] == [second]

        # Delivering the same push twice changes nothing, which is what makes retries safe.
        again = worker.index_commit(name, second)
        assert (again["analyzed"], again["chunks"], again["embedded"]) == (0, 0, 0)
        assert (again["history"]["added"], again["history"]["written"]) == (0, 0)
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
