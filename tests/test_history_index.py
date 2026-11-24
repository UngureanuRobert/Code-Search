"""Storing and searching history, against the real PostgreSQL and Qdrant from compose.yaml.

Repository names and the collection are throwaway, the embedder is a stand-in,
and GitHub is replaced by a function that returns prepared pages.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pytest
from qdrant_client import QdrantClient, models
from sqlalchemy import text
from typer.testing import CliRunner

from codesearch import cli, github, history, store
from codesearch.config import get_settings
from codesearch.evaluation import Question, resolve_commit_targets
from codesearch.history import HistoryReport, update_history
from codesearch.indexer import DENSE, SPARSE
from codesearch.models import Reranker
from codesearch.search import HistorySearcher
from conftest import CountingEmbedder, RepoBuilder, require_services

pytestmark = pytest.mark.integration

SHOP = """\
class Shop:
    def pay(self, amount):
        return amount

    def refund(self, amount):
        return -amount
"""


class Sandbox:
    def __init__(self) -> None:
        settings = get_settings()
        self.tag = uuid.uuid4().hex[:8]
        self.engine = store.get_engine()
        self.qdrant = QdrantClient(url=settings.qdrant_url)
        self.collection = f"test_history_{self.tag}"
        self.embedder = CountingEmbedder(f"fake-{self.tag}")

    def name(self, name: str) -> str:
        return f"{name}-{self.tag}"

    def update(self, repo: RepoBuilder, rev: str, name: str, **options: Any) -> HistoryReport:
        options.setdefault("embedder", self.embedder)
        return update_history(
            repo.root,
            rev,
            self.name(name),
            engine=self.engine,
            qdrant=self.qdrant,
            collection=self.collection,
            **options,
        )

    def searcher(self, name: str, reranker: Reranker | None = None) -> HistorySearcher:
        return HistorySearcher(
            engine=self.engine,
            qdrant=self.qdrant,
            collection=self.collection,
            repo=self.name(name),
            embedder=self.embedder,
            reranker=reranker,
        )

    def rows(self, query: str, name: str) -> list[tuple[Any, ...]]:
        with self.engine.connect() as connection:
            return [
                tuple(row) for row in connection.execute(text(query), {"repo": self.name(name)})
            ]

    def order(self, name: str) -> list[str]:
        """The stored commits, in the order they are kept in."""
        query = "SELECT sha FROM commits WHERE repo = :repo ORDER BY position"
        return [sha for (sha,) in self.rows(query, name)]

    def state(self, name: str) -> dict[str, Any]:
        """Everything stored for a repository's history, comparable across repositories.

        Positions are left out: a history with branches has more than one
        order that puts parents first, and which one comes out depends on
        the steps it was read in.
        """
        queries = {
            "commits": "SELECT sha, authored_at, author, subject, body, pr_number, search_text "
            "FROM commits WHERE repo = :repo",
            "changes": "SELECT sha, path, qualname FROM commit_changes WHERE repo = :repo",
            "links": "SELECT sha, number FROM commit_issues WHERE repo = :repo",
            "head": "SELECT head_sha, embedding_model FROM histories WHERE repo = :repo",
        }
        state: dict[str, Any] = {
            table: sorted(repr(row) for row in self.rows(query, name))
            for table, query in queries.items()
        }
        points, _ = self.qdrant.scroll(
            self.collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="repo", match=models.MatchValue(value=self.name(name))
                    )
                ]
            ),
            limit=10_000,
            with_payload=True,
            with_vectors=True,
        )
        state["points"] = sorted(
            repr(
                (
                    {k: v for k, v in (p.payload or {}).items() if k != "repo"},
                    p.vector[DENSE],  # type: ignore[index, call-overload]
                    sorted(zip(p.vector[SPARSE].indices, p.vector[SPARSE].values, strict=True)),  # type: ignore[index, call-overload, union-attr]
                )
            )
            for p in points
        )
        return state

    def close(self) -> None:
        with self.engine.begin() as connection:
            for table in ("commits", "issues", "histories"):
                connection.execute(
                    text(f"DELETE FROM {table} WHERE repo LIKE :tag"), {"tag": f"%-{self.tag}"}
                )
            connection.execute(
                text("DELETE FROM embeddings WHERE model LIKE :tag"), {"tag": f"%-{self.tag}"}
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


def three_commits(repo: RepoBuilder) -> list[str]:
    charged = SHOP.replace("return amount\n", "return amount + 1\n")
    first = repo.commit({"shop.py": SHOP, "README.md": "# Shop\n"}, "Add the shop")
    second = repo.commit({"shop.py": charged}, "Charge a zebra fee (#7)")
    third = repo.commit(
        {"shop.py": charged.replace("return -amount", "return -amount + 1")},
        "Keep the fee on refunds\n\nFollows #7; asked for in #3.",
    )
    return [first, second, third]


def merged_branch(repo: RepoBuilder) -> tuple[str, str, str, str]:
    """A branch changes ``f`` while main adds ``h``; returns base, feature, main and the merge."""
    two = "def f():\n    return 1\n\n\ndef g():\n    return 1\n"
    base = repo.commit({"a.py": two}, "base")
    repo.git("checkout", "--quiet", "-b", "feature")
    feature = repo.commit({"a.py": two.replace("def f():\n    return 1", "def f():\n    return 2")})
    repo.git("checkout", "--quiet", "main")
    main = repo.commit({"b.py": "def h():\n    return 1\n"}, "add h")
    repo.git(
        "merge", "--quiet", "--no-ff", "-m", "Merge pull request #12 from me/feature", "feature"
    )
    return base, feature, main, repo.git("rev-parse", "HEAD").strip()


def parents_come_first(repo: RepoBuilder, order: Sequence[str]) -> bool:
    position = {sha: index for index, sha in enumerate(order)}
    for line in repo.git("rev-list", "--parents", "HEAD").splitlines():
        child, *parents = line.split()
        if any(position[parent] > position[child] for parent in parents):
            return False
    return True


def issue(number: int, title: str, body: str = "", pull_request: bool = False) -> dict[str, Any]:
    found: dict[str, Any] = {
        "number": number,
        "title": title,
        "body": body,
        "state": "closed",
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": f"2024-01-{number:02d}T00:00:00Z",
        "closed_at": None,
        "html_url": f"https://github.com/acme/demo/issues/{number}",
    }
    if pull_request:
        found["pull_request"] = {}
    return found


class FailingEmbedder(CountingEmbedder):
    """Runs out of memory on one of its calls, as the development laptop did on real data."""

    def __init__(self, name: str, fail_on_call: int) -> None:
        super().__init__(name)
        self.calls = 0
        self.fail_on_call = fail_on_call

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise MemoryError("not enough memory")
        return super().embed_documents(texts)


class WordReranker:
    """Prefers texts that contain one word, and remembers what it was given to read."""

    name = "word"

    def __init__(self, word: str) -> None:
        self.word = word
        self.read: list[str] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.read = list(texts)
        return [float(self.word in text) for text in texts]


def shas(hits: Sequence[Any]) -> list[str]:
    return [hit.sha for hit in hits]


def test_a_name_finds_the_commits_that_changed_that_definition(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    first, second, third = three_commits(repo)
    report = sandbox.update(repo, "HEAD", "shop")
    searcher = sandbox.searcher("shop")

    assert (report.commits, report.added, report.written, report.embedded) == (3, 3, 3, 3)
    assert report.github == "the origin of the repository is not on GitHub"
    assert shas(searcher.symbol("Shop.pay")) == [second, first]
    assert shas(searcher.symbol("refund")) == [third, first]
    # A class is changed by whatever changes one of its members; a file, by any commit to it.
    assert shas(searcher.symbol("Shop")) == [third, second, first]
    assert shas(searcher.symbol("shop.py")) == [third, second, first]
    assert shas(searcher.symbol("README.md")) == [first]
    assert searcher.symbol("Missing") == []
    assert searcher.symbol("pay_") == []  # an underscore is a character, not a wildcard
    assert shas(searcher.symbol("Shop.pay", limit=1)) == [second]
    # A bare name is answered from the table, by every mode that combines.
    assert shas(searcher.hybrid("Shop.pay")) == [second, first]


def test_words_find_a_commit_through_its_message(repo: RepoBuilder, sandbox: Sandbox) -> None:
    _, second, _ = three_commits(repo)
    sandbox.update(repo, "HEAD", "shop")
    searcher = sandbox.searcher("shop")

    assert shas(searcher.keyword("zebra")) == [second]
    assert searcher.hybrid("which change added the zebra fee")[0].sha == second
    assert searcher.keyword("!!") == []


def test_a_question_naming_code_favours_the_commits_that_changed_it(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    first, second, third = three_commits(repo)
    sandbox.update(repo, "HEAD", "shop")

    hits = sandbox.searcher("shop").hybrid("why does Shop.refund behave differently now")

    # The two commits that changed the method get a vote the third commit cannot get,
    # whatever the stand-in embedder thinks of the three texts.
    assert {hit.sha for hit in hits[:2]} == {first, third}
    assert hits[2].sha == second


def test_the_reranker_reorders_results_by_reading_the_text_of_each_commit(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    first, second, third = three_commits(repo)
    sandbox.update(repo, "HEAD", "shop")
    reranker = WordReranker("Keep the fee")
    searcher = sandbox.searcher("shop", reranker=reranker)

    plain = searcher.hybrid("what happened to the shop")
    reranked = searcher.hybrid("what happened to the shop", rerank=True)

    assert reranked[0].sha == third
    assert set(shas(reranked)) == set(shas(plain)) == {first, second, third}
    assert len(reranker.read) == 3
    assert all(document.startswith("commit: ") for document in reranker.read)
    # A bare name is answered from the table and never reaches the reranker.
    reranker.read = []
    assert shas(searcher.hybrid("Shop.pay", rerank=True)) == [second, first]
    assert reranker.read == []


def test_reading_again_processes_only_what_is_new(repo: RepoBuilder, sandbox: Sandbox) -> None:
    _, second, third = three_commits(repo)

    start = sandbox.update(repo, second, "shop")
    assert (start.commits, start.added, start.written, start.embedded) == (2, 2, 2, 2)

    asked_before = len(sandbox.embedder.embedded)
    again = sandbox.update(repo, second, "shop")
    assert (again.commits, again.added, again.written, again.embedded) == (2, 0, 0, 0)
    assert len(sandbox.embedder.embedded) == asked_before

    later = sandbox.update(repo, third, "shop")
    assert (later.commits, later.added, later.written, later.embedded) == (3, 1, 1, 1)
    assert sandbox.embedder.embedded[asked_before:] == [
        "commit: Keep the fee on refunds\nchanged: Shop.refund\nfiles: shop.py\n"
        "Follows #7; asked for in #3."
    ]


def test_history_read_in_steps_equals_history_read_at_once(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    commits = three_commits(repo)
    for commit in commits:
        sandbox.update(repo, commit, "steps")
    sandbox.update(repo, commits[-1], "once")
    sandbox.update(repo, commits[0], "rebuilt")
    sandbox.update(repo, commits[-1], "rebuilt", full=True)

    steps = sandbox.state("steps")
    assert len(steps["commits"]) == 3
    assert len(steps["points"]) == 3
    assert steps == sandbox.state("once") == sandbox.state("rebuilt")
    assert sandbox.order("steps") == sandbox.order("once") == sandbox.order("rebuilt") == commits


def test_a_merge_keeps_parents_before_children_however_it_was_read(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    base, feature, main, merge = merged_branch(repo)
    for commit in (base, main, merge):
        sandbox.update(repo, commit, "steps")
    sandbox.update(repo, merge, "once")

    assert sandbox.state("steps") == sandbox.state("once")
    for name in ("steps", "once"):
        order = sandbox.order(name)
        assert set(order) == {base, feature, main, merge}
        assert parents_come_first(repo, order)
        assert shas(sandbox.searcher(name).symbol("f")) == [feature, base]
    # Read in steps, the branch arrives after the commit on main that was already stored.
    assert sandbox.order("steps") == [base, main, feature, merge]
    links = sandbox.rows("SELECT sha, number FROM commit_issues WHERE repo = :repo", "steps")
    assert links == [(merge, 12)]


def test_an_interrupted_run_is_finished_by_the_next_one(
    repo: RepoBuilder, sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(history, "_EMBED_BATCH", 2)  # three commits then take two calls
    three_commits(repo)
    flaky = FailingEmbedder(sandbox.embedder.name, fail_on_call=2)

    with pytest.raises(MemoryError):
        sandbox.update(repo, "HEAD", "shop", embedder=flaky)

    # The commits are stored and answer by name; nothing is searchable by words yet.
    searcher = sandbox.searcher("shop")
    indexed = "SELECT count(*) FROM commits WHERE repo = :repo AND search_text IS NOT NULL"
    assert len(sandbox.order("shop")) == 3
    assert sandbox.rows(indexed, "shop") == [(0,)]
    assert len(searcher.symbol("Shop.pay")) == 2
    assert searcher.keyword("zebra") == []

    # The two texts embedded before the failure were kept; only the third is computed.
    report = sandbox.update(repo, "HEAD", "shop")
    assert (report.added, report.written, report.embedded) == (0, 3, 1)
    assert len(sandbox.embedder.embedded) == 1

    sandbox.update(repo, "HEAD", "clean")
    assert sandbox.state("shop") == sandbox.state("clean")


@pytest.mark.parametrize(
    "collected", [False, True], ids=["old-commits-still-present", "old-commits-collected"]
)
def test_a_rewritten_branch_drops_the_commits_that_are_gone(
    repo: RepoBuilder, sandbox: Sandbox, collected: bool
) -> None:
    first, _, _ = three_commits(repo)
    sandbox.update(repo, "HEAD", "shop")

    # A force push: the last two commits are replaced by a different one.
    repo.git("reset", "--quiet", "--hard", first)
    replacement = repo.commit(
        {"shop.py": SHOP.replace("return -amount", "return 0")}, "No refunds at all"
    )
    if collected:
        repo.git("reflog", "expire", "--expire=now", "--all")
        repo.git("gc", "--quiet", "--prune=now")
    report = sandbox.update(repo, "HEAD", "shop")

    assert (report.commits, report.added, report.written) == (2, 1, 1)
    assert sandbox.order("shop") == [first, replacement]
    searcher = sandbox.searcher("shop")
    assert shas(searcher.symbol("Shop.pay")) == [first]
    assert shas(searcher.symbol("refund")) == [replacement, first]
    assert searcher.keyword("zebra") == []
    assert set(shas(searcher.semantic("anything at all"))) == {first, replacement}

    sandbox.update(repo, "HEAD", "fresh")
    assert sandbox.state("shop") == sandbox.state("fresh")


def test_moving_back_to_an_older_commit_keeps_what_is_stored(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    first, _, third = three_commits(repo)
    sandbox.update(repo, third, "shop")

    back = sandbox.update(repo, first, "shop")
    assert (back.head_sha, back.commits, back.added, back.written) == (first, 3, 0, 0)

    forward = sandbox.update(repo, third, "shop")
    assert (forward.head_sha, forward.commits, forward.added, forward.written) == (third, 3, 0, 0)


def test_another_embedding_model_indexes_every_commit_again(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    three_commits(repo)
    sandbox.update(repo, "HEAD", "shop")
    other = CountingEmbedder(f"other-{sandbox.tag}")

    report = sandbox.update(repo, "HEAD", "shop", embedder=other)

    assert (report.added, report.written, report.embedded) == (0, 3, 3)
    assert len(other.embedded) == 3
    model = "SELECT embedding_model FROM histories WHERE repo = :repo"
    assert sandbox.rows(model, "shop") == [(other.name,)]
    assert len(sandbox.state("shop")["points"]) == 3
    again = sandbox.update(repo, "HEAD", "shop", embedder=other)
    assert (again.written, again.embedded) == (0, 0)


def test_repositories_in_one_collection_do_not_see_each_other(
    repo: RepoBuilder, sandbox: Sandbox, tmp_path_factory: pytest.TempPathFactory
) -> None:
    _, second, _ = three_commits(repo)
    zoo = RepoBuilder(tmp_path_factory.mktemp("zoo"))
    enclosure = zoo.commit({"zoo.py": "def zebra():\n    return 1\n"}, "Build the zebra enclosure")
    sandbox.update(repo, "HEAD", "shop")
    sandbox.update(zoo, "HEAD", "zoo")

    assert shas(sandbox.searcher("zoo").keyword("zebra")) == [enclosure]
    assert shas(sandbox.searcher("shop").keyword("zebra")) == [second]
    assert shas(sandbox.searcher("zoo").semantic("anything at all")) == [enclosure]
    assert shas(sandbox.searcher("zoo").symbol("zebra")) == [enclosure]
    assert sandbox.searcher("zoo").symbol("Shop.pay") == []
    # Rebuilding one leaves the other alone.
    sandbox.update(zoo, "HEAD", "zoo", full=True)
    assert shas(sandbox.searcher("shop").keyword("zebra")) == [second]
    assert len(sandbox.order("shop")) == 3


def test_a_definition_keeps_its_history_when_its_file_is_renamed(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    first = repo.commit({"shop.py": SHOP}, "Add the shop")
    moved = repo.commit(
        {"shop.py": None, "pkg/store.py": SHOP.replace("return amount\n", "return amount + 1\n")},
        "Move the shop",
    )
    later = repo.commit(
        {"pkg/store.py": SHOP.replace("return amount\n", "return amount + 2\n")}, "Raise the fee"
    )
    sandbox.update(repo, "HEAD", "shop")
    searcher = sandbox.searcher("shop")

    # By name, the history runs through the rename; by path, each name has its own.
    assert shas(searcher.symbol("Shop.pay")) == [later, moved, first]
    assert shas(searcher.symbol("pkg/store.py")) == [later, moved]
    assert shas(searcher.symbol("store.py")) == [later, moved]
    assert shas(searcher.symbol("shop.py")) == [first]


def test_pull_requests_and_issues_from_github_are_linked_to_commits(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    repo.git("remote", "add", "origin", "https://github.com/acme/demo.git")
    _, second, third = three_commits(repo)
    urls: list[str] = []
    pages: list[list[dict[str, Any]]] = [
        [
            issue(3, "Refunds should keep the fee"),
            issue(7, "Charge a fee", "Adds the giraffe surcharge.\n\nCloses #3.", True),
        ]
    ]

    def get(url: str, headers: Mapping[str, str]) -> github.Page:
        urls.append(url)
        return (pages.pop(0) if pages else []), None

    report = sandbox.update(repo, "HEAD", "shop", get=get)

    assert (report.github, report.fetched, report.issues) == ("synced", 2, 2)
    assert "since=" not in urls[0]
    links = sandbox.rows("SELECT sha, number FROM commit_issues WHERE repo = :repo", "shop")
    assert sorted(links) == sorted([(second, 7), (second, 3), (third, 7), (third, 3)])
    # The pull request's description is searchable through its commit.
    searcher = sandbox.searcher("shop")
    assert shas(searcher.keyword("giraffe")) == [second]
    with sandbox.engine.connect() as connection:
        row = store.fetch_commits(connection, sandbox.name("shop"), [second])[second]
        expected = resolve_commit_targets(
            connection, sandbox.name("shop"), Question("q", "c", "t", ("#7", third[:10]))
        )
        with pytest.raises(ValueError, match="no commit for '#99'"):
            resolve_commit_targets(
                connection, sandbox.name("shop"), Question("q", "c", "t", ("#99",))
            )
    assert row["pr_url"] == "https://github.com/acme/demo/issues/7"
    assert "issue: Refunds should keep the fee" in row["search_text"]
    assert expected == frozenset({second, third})  # by pull request number, and by hash prefix

    # The next run asks only for what changed since the latest update it has seen,
    # and indexes again only the commit whose pull request was edited.
    pages.append([issue(7, "Charge a fee", "Adds the okapi surcharge.", True)])
    asked_before = len(sandbox.embedder.embedded)
    later = sandbox.update(repo, "HEAD", "shop", get=get)

    assert urls[-1].endswith("&since=2024-01-07T00:00:00Z")
    assert (later.added, later.fetched, later.written, later.embedded) == (0, 1, 1, 1)
    assert len(sandbox.embedder.embedded) == asked_before + 1
    assert shas(searcher.keyword("okapi")) == [second]
    assert searcher.keyword("giraffe") == []
    # The edited description no longer closes #3, so that link is gone too.
    links = sandbox.rows("SELECT sha, number FROM commit_issues WHERE repo = :repo", "shop")
    assert sorted(links) == sorted([(second, 7), (third, 7), (third, 3)])


def test_a_number_in_a_subject_that_is_no_pull_request_here(
    repo: RepoBuilder, sandbox: Sandbox
) -> None:
    repo.git("remote", "add", "origin", "https://github.com/acme/demo.git")
    merged = repo.commit(
        {"a.py": "def a():\n    return 1\n"}, "Merge pull request #3 from someone/branch"
    )
    fixed = repo.commit({"a.py": "def a():\n    return 2\n"}, "Fix the fee (#3)")
    # Numbers of a fork again: here they were closed long before these commits.
    late = repo.commit({"a.py": "def a():\n    return 3\n"}, "Fix the tests (#4)")
    late_merge = repo.commit(
        {"a.py": "def a():\n    return 4\n"}, "Merge pull request #5 from someone/other"
    )
    closed = {"closed_at": "2024-01-02T00:00:00Z"}
    pages: list[list[dict[str, Any]]] = [
        [
            issue(3, "Refunds should keep the fee"),
            {**issue(4, "An old report"), **closed},
            {**issue(5, "An old pull request", pull_request=True), **closed},
        ]
    ]

    def get(url: str, headers: Mapping[str, str]) -> github.Page:
        return (pages.pop(0) if pages else []), None

    sandbox.update(repo, "HEAD", "shop", get=get)

    # The merge came from a fork, whose #3 is not this issue; the fix does name it.
    links = sandbox.rows("SELECT sha, number FROM commit_issues WHERE repo = :repo", "shop")
    assert links == [(fixed, 3)]
    shas_here = (merged, fixed, late, late_merge)
    with sandbox.engine.connect() as connection:
        rows = store.fetch_commits(connection, sandbox.name("shop"), list(shas_here))
    assert all(rows[sha]["pr_number"] is None for sha in shas_here)
    assert all(rows[sha]["pr_title"] is None for sha in shas_here)
    assert "issue: Refunds should keep the fee" in rows[fixed]["search_text"]
    assert "Refunds" not in rows[merged]["search_text"]
    assert "An old" not in rows[late]["search_text"] + rows[late_merge]["search_text"]


def test_a_download_that_stops_keeps_what_arrived(repo: RepoBuilder, sandbox: Sandbox) -> None:
    repo.git("remote", "add", "origin", "git@github.com:acme/demo.git")
    three_commits(repo)

    def failing(url: str, headers: Mapping[str, str]) -> github.Page:
        if "next" in url:
            raise github.RateLimitError(None)
        return [issue(3, "Refunds should keep the fee")], "https://api.github.com/next"

    report = sandbox.update(repo, "HEAD", "shop", get=failing)

    assert report.github.startswith("stopped early (GitHub's request limit is used up)")
    assert (report.fetched, report.issues, report.commits) == (1, 1, 3)
    # Commits are stored and searchable all the same.
    assert len(sandbox.searcher("shop").symbol("Shop.pay")) == 2

    skipped = sandbox.update(repo, "HEAD", "shop", use_github=False)
    assert (skipped.github, skipped.fetched, skipped.issues) == ("skipped", 0, 1)


def test_the_changes_command_prints_each_commit_with_what_it_changed(
    repo: RepoBuilder, sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo.git("remote", "add", "origin", "https://github.com/acme/demo.git")
    first, second, _ = three_commits(repo)

    def get(url: str, headers: Mapping[str, str]) -> github.Page:
        return [issue(7, "Charge a fee", "Adds a surcharge.", True)], None

    sandbox.update(repo, "HEAD", "shop", get=get)
    name = sandbox.name("shop")
    # The command would load the real models; give it the sandbox's searcher instead.
    monkeypatch.setattr(cli, "_open_history_searcher", lambda *_, **__: sandbox.searcher("shop"))
    runner = CliRunner()

    by_name = runner.invoke(cli.app, ["changes", "Shop.pay", "--repo", name, "--mode", "symbol"])
    assert by_name.exit_code == 0, by_name.output
    lines = by_name.output.splitlines()
    assert lines[0].split()[1] == second[:10]
    assert lines[0].endswith("  Charge a zebra fee (#7)")
    assert lines[1].strip() == "https://github.com/acme/demo/issues/7"
    assert lines[2].strip() == "shop.py: Shop.pay"
    assert first[:10] in lines[3]
    assert lines[4].strip() == "README.md"
    assert lines[5].strip() == "shop.py: Shop, Shop.pay, Shop.refund"

    by_words = runner.invoke(cli.app, ["changes", "zebra", "--repo", name, "--mode", "keyword"])
    assert by_words.exit_code == 0
    assert second[:10] in by_words.output
    assert first[:10] not in by_words.output

    nothing = runner.invoke(cli.app, ["changes", "!!", "--repo", name, "--mode", "keyword"])
    assert nothing.output.strip() == "no commit found"

    wrong = runner.invoke(cli.app, ["changes", "zebra", "--repo", name, "--mode", "telepathy"])
    assert wrong.exit_code == 1
    assert "unknown mode 'telepathy'" in wrong.output
