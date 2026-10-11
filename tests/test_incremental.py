"""Incremental indexing must end in the same state as indexing from scratch.

These tests use the real PostgreSQL and Qdrant from compose.yaml, with a
throwaway collection and repository names, and a stand-in embedder.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Sequence
from typing import Any

import pytest
from qdrant_client import QdrantClient, models
from sqlalchemy import Connection, text

from codesearch import indexer, store
from codesearch.analysis import ANALYZER_VERSION, analyze
from codesearch.config import get_settings
from codesearch.graph import FileFacts, resolve
from codesearch.indexer import DENSE, SPARSE, IndexReport, index_repository
from conftest import CountingEmbedder, RepoBuilder, require_services

pytestmark = pytest.mark.integration


class Sandbox:
    def __init__(self) -> None:
        settings = get_settings()
        self.tag = uuid.uuid4().hex[:8]
        self.engine = store.get_engine()
        self.qdrant = QdrantClient(url=settings.qdrant_url)
        self.collection = f"test_{self.tag}"
        self.embedder = CountingEmbedder(f"fake-{self.tag}")

    def index(
        self, repo: RepoBuilder, rev: str, name: str, full: bool = False, **overrides: Any
    ) -> IndexReport:
        """Index with the sandbox's own embedder and client, unless a test swaps one in."""
        options = {"embedder": self.embedder, "qdrant": self.qdrant, **overrides}
        return index_repository(
            repo.root,
            rev,
            f"{name}-{self.tag}",
            engine=self.engine,
            collection=self.collection,
            full=full,
            **options,
        )

    def state(self, name: str) -> dict[str, Any]:
        """Everything stored for a repository, in a form two repositories can be compared by."""
        repo = f"{name}-{self.tag}"
        queries = {
            "files": "SELECT path, blob_sha, language, state FROM files",
            "symbols": "SELECT path, qualname, fullname, kind, start_line, end_line, signature, "
            "docstring, bases, decorators FROM symbols",
            "chunks": "SELECT path, start_line, end_line, kind, symbol, text FROM chunks",
            "imports": "SELECT path, module, name, alias, level, line, scope FROM imports",
            "refs": "SELECT path, name, kind, line, scope, receiver FROM refs",
            "attributes": "SELECT path, owner, name, holds FROM attributes",
            "edges": "SELECT source_path, source_qualname, target_path, target_qualname, kind, "
            "confidence, line FROM edges",
        }
        state: dict[str, Any] = {}
        with self.engine.connect() as connection:
            snapshot = store.find_snapshot(connection, repo)
            assert snapshot is not None
            state["commit"] = snapshot.commit_sha
            for table, query in queries.items():
                rows = connection.execute(
                    text(f"{query} WHERE snapshot_id = :snapshot"), {"snapshot": snapshot.id}
                )
                state[table] = sorted(repr(tuple(row)) for row in rows)
        points, _ = self.qdrant.scroll(
            self.collection,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="repo", match=models.MatchValue(value=repo))]
            ),
            limit=10_000,
            with_payload=True,
            with_vectors=True,
        )
        state["points"] = sorted(
            repr(
                (
                    {
                        k: v
                        for k, v in (p.payload or {}).items()
                        if k not in ("repo", "snapshot_id")
                    },
                    p.vector[DENSE],  # type: ignore[index, call-overload]
                    sorted(zip(p.vector[SPARSE].indices, p.vector[SPARSE].values, strict=True)),  # type: ignore[index, call-overload, union-attr]
                )
            )
            for p in points
        )
        return state

    def close(self) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                text("DELETE FROM snapshots WHERE repo LIKE :tag"), {"tag": f"%-{self.tag}"}
            )
            connection.execute(
                text("DELETE FROM embeddings WHERE model = :model"), {"model": self.embedder.name}
            )
        if self.qdrant.collection_exists(self.collection):
            self.qdrant.delete_collection(self.collection)


@pytest.fixture
def sandbox() -> Iterator[Sandbox]:
    require_services()
    box = Sandbox()
    try:
        yield box
    finally:
        box.close()


BASE = "class Base:\n    def save(self):\n        return True\n"
MODELS = (
    "from .base import Base\n\n\n"
    "class User(Base):\n    def rename(self):\n        return self.save()\n"
)
APP = "from pkg.models import User\n\n\ndef main():\n    return User().rename()\n"


def history(repo: RepoBuilder) -> list[str]:
    """Four commits that add, change, rename and delete files."""
    first = repo.commit(
        {
            "pkg/base.py": BASE,
            "pkg/models.py": MODELS,
            "app.py": APP,
            "README.md": "# Demo\n\nText.\n",
        }
    )
    second = repo.commit(
        {
            "pkg/base.py": BASE.replace("save", "store"),  # the method other files call is renamed
            "pkg/extra.py": "def helper():\n    return 1\n",
            "README.md": "# Demo\n\nText.\n\n## Usage\n\nRun it.\n",
        }
    )
    third = repo.commit(
        {
            "pkg/models.py": None,
            "pkg/people.py": MODELS.replace("self.save()", "self.store()"),  # moved and fixed
            "app.py": APP.replace("pkg.models", "pkg.people"),
        }
    )
    fourth = repo.commit({"pkg/extra.py": None, "README.md": None})
    return [first, second, third, fourth]


def test_commits_applied_one_by_one_give_the_same_index_as_indexing_the_last_one(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    commits = history(repo)
    for commit in commits:
        sandbox.index(repo, commit, "steps")
        sandbox.index(repo, commit, "scratch", full=True)
        # Equal after every commit, not only at the end.
        assert sandbox.state("steps") == sandbox.state("scratch"), f"diverged at {commit[:8]}"

    final = sandbox.state("steps")
    assert final["commit"] == commits[-1]
    assert [row for row in final["files"] if "extra" in row or "README" in row] == []
    assert any("User.rename" in row and "Base.store" in row for row in final["edges"])


def test_vectors_are_read_a_batch_at_a_time_however_many_chunks_there_are(
    repo: RepoBuilder, sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A vector is about 25 kB as a Python list. All of them at once is nothing
    # for a small repository and gigabytes for one of a few thousand files.
    files: dict[str, str | bytes | None] = {
        f"pkg/part{n}.py": f"def step{n}():\n    return {n}\n" for n in range(80)
    }
    asked: list[int] = []
    load = store.load_embeddings

    def counting(connection: Connection, model: str, hashes: Sequence[str]) -> dict[str, Any]:
        asked.append(len(hashes))
        return load(connection, model, hashes)

    monkeypatch.setattr(store, "load_embeddings", counting)
    first = sandbox.index(repo, repo.commit(files), "many")
    again = sandbox.index(repo, "HEAD", "many", full=True)

    assert first.chunks == again.chunks == 80
    assert (first.embedded, again.embedded) == (80, 0)  # the second run finds them all stored
    assert max(asked) <= indexer._BATCH
    assert sum(asked) == first.chunks + again.chunks


def test_only_changed_files_are_processed(repo: RepoBuilder, sandbox: Sandbox) -> None:
    commits = history(repo)
    first = sandbox.index(repo, commits[0], "steps")
    assert (first.analyzed, first.removed, first.files) == (4, 0, 4)

    asked_before = len(sandbox.embedder.embedded)
    second = sandbox.index(repo, commits[1], "steps")
    assert (second.analyzed, second.removed, second.files) == (3, 0, 5)
    newly_embedded = sandbox.embedder.embedded[asked_before:]
    assert second.embedded == len(newly_embedded)
    assert not any("pkg/models.py" in text or "app.py" in text for text in newly_embedded)

    third = sandbox.index(repo, commits[2], "steps")
    assert (third.analyzed, third.removed, third.files) == (2, 1, 5)

    again = sandbox.index(repo, commits[2], "steps")
    assert (again.analyzed, again.removed, again.chunks, again.embedded) == (0, 0, 0, 0)


def test_the_stored_graph_is_the_one_the_files_themselves_give(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    # The graph is worked out from what the index stores for each file, not
    # from the files. Anything the resolver reads and the index does not keep
    # (here: that `jar` is a property) would quietly make the two differ.
    files: dict[str, str | bytes | None] = {
        "pkg/__init__.py": "",
        "pkg/models.py": (
            "class Jar:\n    def extract(self, reply):\n        return reply\n\n\n"
            "class Tin:\n    def extract(self, reply):\n        return reply\n"
        ),
        "pkg/client.py": (
            "from .models import Jar\n\n\n"
            "class Client:\n"
            "    def __init__(self, first: 'Jar | None' = None):\n"
            "        self._jar = first if first is not None else Jar()\n\n"
            "    @property\n"
            "    def jar(self) -> Jar:\n"
            "        return self._jar\n\n"
            "    def send(self, reply):\n"
            "        self.jar.extract(reply)\n"
            "        kept, other = self._jar, reply\n"
            "        kept.extract(other)\n"
        ),
    }
    sandbox.index(repo, repo.commit(files), "graph")

    facts = []
    for path, content in files.items():
        found = analyze(str(content).encode(), "python")
        facts.append(
            FileFacts(path, found.symbols, found.imports, found.references, found.attributes)
        )
    expected = sorted(
        (*edge.source, *edge.target, edge.kind, edge.confidence, edge.line)
        for edge in resolve(facts)
    )
    with sandbox.engine.connect() as connection:
        snapshot = store.find_snapshot(connection, f"graph-{sandbox.tag}")
        assert snapshot is not None
        stored = sorted(
            tuple(row)
            for row in connection.execute(
                text(
                    "SELECT source_path, source_qualname, target_path, target_qualname, kind, "
                    "confidence, line FROM edges WHERE snapshot_id = :snapshot"
                ),
                {"snapshot": snapshot.id},
            )
        )

    through_a_property = ("pkg/client.py", "Client.send", "pkg/models.py", "Jar.extract")
    assert (*through_a_property, "call", "typed", 13) in stored
    assert (*through_a_property, "call", "typed", 15) in stored
    assert stored == expected


def test_an_index_written_by_another_analyzer_is_rebuilt(
    repo: RepoBuilder, sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    commits = history(repo)
    first = sandbox.index(repo, commits[0], "analyzer")
    assert sandbox.index(repo, commits[0], "analyzer").analyzed == 0  # nothing changed

    # What is stored is what the analyzer of its day made of each file. A newer
    # one would read those rows with another meaning, so it starts again.
    monkeypatch.setattr("codesearch.indexer.ANALYZER_VERSION", ANALYZER_VERSION + 1)
    rebuilt = sandbox.index(repo, commits[0], "analyzer")
    assert rebuilt.analyzed == first.analyzed == 4
    assert rebuilt.embedded == 0  # the text of the chunks is the same: its vectors are kept
    assert sandbox.index(repo, commits[0], "analyzer").analyzed == 0


def test_an_edge_into_an_unchanged_file_follows_a_rename_elsewhere(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    # pkg/models.py calls self.save(), defined in pkg/base.py. The second commit
    # renames save in base.py only: the edge from the unchanged models.py must go.
    commits = history(repo)
    sandbox.index(repo, commits[0], "steps")
    assert any(
        "User.rename" in row and "Base.save" in row for row in sandbox.state("steps")["edges"]
    )

    sandbox.index(repo, commits[1], "steps")
    edges = sandbox.state("steps")["edges"]
    assert not any("Base.save" in row for row in edges)
