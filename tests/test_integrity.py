"""Keeping PostgreSQL and Qdrant in agreement when things go wrong.

The two stores cannot be written in one transaction. These tests stop an
index update at each point between them, and check three things: a search
still works, the damage is visible, and the next run repairs it whatever
commit it is asked for.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from typing import Any, cast

import pytest
from qdrant_client import QdrantClient, models
from sqlalchemy import text
from typer.testing import CliRunner

from codesearch import cli, store
from codesearch.history import point_id, update_history
from codesearch.indexer import DENSE, SPARSE
from codesearch.search import Searcher
from codesearch.verify import (
    check_history,
    check_index,
    repair_history,
    repair_index,
)
from conftest import CountingEmbedder, RepoBuilder, require_services
from test_incremental import Sandbox
from test_incremental import history as four_commits

pytestmark = pytest.mark.integration


class InjectedError(Exception):
    """The failure a test injects."""


class FaultyQdrant:
    """The real client, except that one method fails the first time it is called."""

    def __init__(self, real: QdrantClient, method: str) -> None:
        self._real = real
        self._method = method
        self._armed = True

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._real, name)
        if name != self._method or not self._armed:
            return attribute

        def fail(*args: Any, **kwargs: Any) -> Any:
            self._armed = False
            raise InjectedError(f"qdrant.{name} failed")

        return fail


class FailingEmbedder(CountingEmbedder):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise InjectedError("the embedding model failed")


@pytest.fixture
def sandbox() -> Iterator[Sandbox]:
    require_services()
    box = Sandbox()
    try:
        yield box
    finally:
        box.close()
        with box.engine.begin() as connection:
            for table in ("commits", "issues", "histories"):
                connection.execute(
                    text(f"DELETE FROM {table} WHERE repo LIKE :tag"), {"tag": f"%-{box.tag}"}
                )
        history_collection = f"{box.collection}_history"
        if box.qdrant.collection_exists(history_collection):
            box.qdrant.delete_collection(history_collection)


def points_of(sandbox: Sandbox, name: str) -> set[str]:
    repo = f"{name}-{sandbox.tag}"
    points, _ = sandbox.qdrant.scroll(
        sandbox.collection,
        scroll_filter=models.Filter(
            must=[models.FieldCondition(key="repo", match=models.MatchValue(value=repo))]
        ),
        limit=10_000,
        with_payload=False,
    )
    return {str(point.id) for point in points}


def chunk_rows_of(sandbox: Sandbox, name: str) -> set[str]:
    with sandbox.engine.connect() as connection:
        snapshot = store.find_snapshot(connection, f"{name}-{sandbox.tag}")
        assert snapshot is not None
        rows = connection.execute(
            text("SELECT id::text FROM chunks WHERE snapshot_id = :snapshot"),
            {"snapshot": snapshot.id},
        )
        return {row[0] for row in rows}


def searcher(sandbox: Sandbox, name: str) -> Searcher:
    with sandbox.engine.connect() as connection:
        snapshot = store.find_snapshot(connection, f"{name}-{sandbox.tag}")
    assert snapshot is not None
    return Searcher(
        engine=sandbox.engine,
        qdrant=sandbox.qdrant,
        collection=sandbox.collection,
        snapshot_id=snapshot.id,
        embedder=sandbox.embedder,
    )


def check(sandbox: Sandbox, name: str) -> Any:
    found = check_index(f"{name}-{sandbox.tag}", sandbox.engine, sandbox.qdrant, sandbox.collection)
    assert found is not None
    return found


# Where an update can stop, in the order the steps run.
FAULTS = ["deleting old points", "writing rows", "embedding", "writing points", "marking it done"]


def break_at(
    step: str, sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> Callable[[], dict[str, Any]]:
    """Arrange for the next update to fail at ``step``; returns the overrides to index with."""
    if step == "deleting old points":
        return lambda: {"qdrant": cast(QdrantClient, FaultyQdrant(sandbox.qdrant, "delete"))}
    if step == "writing points":
        return lambda: {"qdrant": cast(QdrantClient, FaultyQdrant(sandbox.qdrant, "upsert"))}
    if step == "embedding":
        return lambda: {"embedder": FailingEmbedder(sandbox.embedder.name)}

    def fail(*args: Any, **kwargs: Any) -> None:
        raise InjectedError(f"PostgreSQL failed while {step}")

    target = "add_rows" if step == "writing rows" else "finish_update"
    monkeypatch.setattr(store, target, fail)
    return dict


@pytest.mark.parametrize("step", FAULTS)
@pytest.mark.parametrize("then", ["the same commit", "an older commit", "a newer commit"])
def test_an_update_stopped_at_any_step_is_repaired_by_the_next_run(
    repo: RepoBuilder, sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch, step: str, then: str
) -> None:
    commits = four_commits(repo)
    sandbox.index(repo, commits[0], "steps")
    before = sandbox.state("steps")

    # From the first commit to the third: files change, appear, move and vanish.
    overrides = break_at(step, sandbox, monkeypatch)()
    with pytest.raises(InjectedError):
        sandbox.index(repo, commits[2], "steps", **overrides)
    monkeypatch.undo()

    # 1. The index still says it is at the commit it was completely brought to.
    damaged = sandbox.state("steps")
    assert damaged["commit"] == before["commit"] == commits[0]
    # 2. A search works, and nothing it can find lacks its text.
    assert points_of(sandbox, "steps") <= chunk_rows_of(sandbox, "steps")
    for query in ("save", "how is a user renamed", "User"):
        searcher(sandbox, "steps").hybrid(query)
    # 3. The damage is visible.
    found = check(sandbox, "steps")
    assert not found.consistent
    assert found.updating_to == commits[2]
    assert found.pending
    assert not found.orphans

    # 4. The next run repairs it, wherever it is asked to go.
    target = {
        "the same commit": commits[2],
        "an older commit": commits[0],
        "a newer commit": commits[3],
    }[then]
    sandbox.index(repo, target, "steps")
    sandbox.index(repo, target, "scratch", full=True)

    assert sandbox.state("steps") == sandbox.state("scratch")
    assert check(sandbox, "steps").consistent
    assert check(sandbox, "steps").updating_to is None


def test_a_healthy_index_is_reported_as_consistent(repo: RepoBuilder, sandbox: Sandbox) -> None:
    commits = four_commits(repo)
    sandbox.index(repo, commits[1], "steps")

    found = check(sandbox, "steps")

    assert found.consistent
    assert found.expected == found.points == len(chunk_rows_of(sandbox, "steps")) > 0
    assert check_index("nothing-here", sandbox.engine, sandbox.qdrant, sandbox.collection) is None


def test_a_missing_point_is_found_and_written_again(repo: RepoBuilder, sandbox: Sandbox) -> None:
    commits = four_commits(repo)
    sandbox.index(repo, commits[1], "steps")
    whole = sandbox.state("steps")
    name = f"steps-{sandbox.tag}"
    lost = sorted(points_of(sandbox, "steps"))[0]
    sandbox.qdrant.delete(sandbox.collection, points_selector=models.PointIdsList(points=[lost]))

    found = check(sandbox, "steps")
    assert (found.missing, found.orphans, found.pending) == ((lost,), (), ())

    repair_index(name, sandbox.engine, sandbox.qdrant, sandbox.collection)
    prepared = check(sandbox, "steps")
    assert len(prepared.pending) == 1  # the file the chunk belongs to
    assert prepared.missing == ()  # its chunks are no longer expected to be there

    asked_before = len(sandbox.embedder.embedded)
    report = sandbox.index(repo, commits[1], "steps")

    assert (report.analyzed, report.embedded) == (1, 0)  # one file redone, nothing embedded again
    assert len(sandbox.embedder.embedded) == asked_before
    assert check(sandbox, "steps").consistent
    assert sandbox.state("steps") == whole


def test_a_point_without_a_row_is_found_and_deleted(repo: RepoBuilder, sandbox: Sandbox) -> None:
    commits = four_commits(repo)
    sandbox.index(repo, commits[1], "steps")
    whole = sandbox.state("steps")
    name = f"steps-{sandbox.tag}"
    stray = str(uuid.uuid4())
    sandbox.qdrant.upsert(
        sandbox.collection,
        points=[
            models.PointStruct(
                id=stray,
                vector={
                    DENSE: [0.5] * 8,
                    SPARSE: models.SparseVector(indices=[1], values=[1.0]),
                },
                payload={"repo": name, "path": "gone.py", "snapshot_id": 0},
            )
        ],
    )

    assert check(sandbox, "steps").orphans == (stray,)

    repair_index(name, sandbox.engine, sandbox.qdrant, sandbox.collection)

    assert check(sandbox, "steps").consistent
    assert sandbox.state("steps") == whole


def test_the_history_is_checked_and_repaired_the_same_way(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    commits = four_commits(repo)
    name = f"steps-{sandbox.tag}"
    collection = f"{sandbox.collection}_history"

    def update() -> Any:
        return update_history(
            repo.root,
            "HEAD",
            name,
            embedder=sandbox.embedder,
            engine=sandbox.engine,
            qdrant=sandbox.qdrant,
            collection=collection,
        )

    update()
    healthy = check_history(name, sandbox.engine, sandbox.qdrant, collection)
    assert healthy is not None
    assert healthy.consistent
    assert healthy.expected == healthy.points == 4

    lost = point_id(name, commits[1])
    stray = str(uuid.uuid4())
    sandbox.qdrant.delete(collection, points_selector=models.PointIdsList(points=[lost]))
    sandbox.qdrant.upsert(
        collection,
        points=[
            models.PointStruct(
                id=stray,
                vector={DENSE: [0.5] * 8, SPARSE: models.SparseVector(indices=[1], values=[1.0])},
                payload={"repo": name, "sha": "0" * 40},
            )
        ],
    )
    damaged = check_history(name, sandbox.engine, sandbox.qdrant, collection)
    assert damaged is not None
    assert (damaged.missing, damaged.orphans) == ((lost,), (stray,))

    repair_history(name, sandbox.engine, sandbox.qdrant, collection)
    report = update()

    assert (report.added, report.written, report.embedded) == (0, 1, 0)
    repaired = check_history(name, sandbox.engine, sandbox.qdrant, collection)
    assert repaired is not None
    assert repaired.consistent
    assert check_history("nothing-here", sandbox.engine, sandbox.qdrant, collection) is None


def test_two_processes_cannot_index_one_repository_at_once(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    commits = four_commits(repo)
    name = f"steps-{sandbox.tag}"

    with store.repo_lock(sandbox.engine, f"index:{name}"):
        with pytest.raises(store.RepositoryBusyError, match="another process holds the lock"):
            sandbox.index(repo, commits[0], "steps")
        with sandbox.engine.connect() as connection:
            assert store.find_snapshot(connection, name) is None  # the second one did nothing
        # Another repository, and the history of this one, are separate locks.
        sandbox.index(repo, commits[0], "other")
        with store.repo_lock(sandbox.engine, f"history:{name}"):
            pass

    sandbox.index(repo, commits[0], "steps")  # released: now it goes through
    assert check(sandbox, "steps").consistent


def test_a_job_that_waits_gets_the_lock_when_the_other_is_done(sandbox: Sandbox) -> None:
    name = f"index:waits-{sandbox.tag}"
    held = threading.Event()
    release = threading.Event()

    def holder() -> None:
        with store.repo_lock(sandbox.engine, name):
            held.set()
            release.wait(timeout=10)

    thread = threading.Thread(target=holder)
    thread.start()
    assert held.wait(timeout=10)
    started = time.perf_counter()
    threading.Timer(0.4, release.set).start()

    with store.repo_lock(sandbox.engine, name, wait=True):
        waited = time.perf_counter() - started
    thread.join(timeout=10)

    assert waited >= 0.3  # it did wait for the holder, and then got in


def test_the_verify_command_reports_and_prepares_repairs(
    repo: RepoBuilder, sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codesearch import config

    commits = four_commits(repo)
    sandbox.index(repo, commits[1], "steps")
    name = f"steps-{sandbox.tag}"
    settings = config.get_settings().model_copy(
        update={
            "qdrant_collection": sandbox.collection,
            "qdrant_history_collection": f"{sandbox.collection}_history",
        }
    )
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    runner = CliRunner()

    healthy = runner.invoke(cli.app, ["verify", "--repo", name])
    assert healthy.exit_code == 0, healthy.output
    assert "code index:" in healthy.output
    assert "NOT consistent" not in healthy.output

    lost = sorted(points_of(sandbox, "steps"))[0]
    sandbox.qdrant.delete(sandbox.collection, points_selector=models.PointIdsList(points=[lost]))

    damaged = runner.invoke(cli.app, ["verify", "--repo", name])
    assert damaged.exit_code == 1
    assert "NOT consistent" in damaged.output
    assert f"1 rows have no point: {lost}" in damaged.output

    repaired = runner.invoke(cli.app, ["verify", "--repo", name, "--repair"])
    assert repaired.exit_code == 1  # it was not consistent when it was checked
    assert "prepared for repair; run `codesearch index` to finish it" in repaired.output
    assert len(check(sandbox, "steps").pending) == 1

    unknown = runner.invoke(cli.app, ["verify", "--repo", "nothing-here"])
    assert unknown.exit_code == 1
    assert "nothing is stored for 'nothing-here'" in unknown.output
