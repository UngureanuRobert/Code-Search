"""Adding, updating, reading the history of and removing repositories, as the page does.

The checks on addresses and names, and how jobs are queued, need no service.
The rest runs against the real PostgreSQL and Qdrant, with a stand-in model
and a clone that copies a local repository instead of downloading one.
"""

from __future__ import annotations

import subprocess
import threading
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models
from sqlalchemy import text

from codesearch import repositories, store
from codesearch.config import get_settings
from codesearch.gitrepo import GitError, GitRepo, git_environment
from codesearch.indexer import Progress, index_repository
from codesearch.repositories import (
    Context,
    InvalidRepositoryError,
    Job,
    JobConflictError,
    Jobs,
    NotIndexedError,
    RepositoryExistsError,
    check_name,
    clean_url,
    name_from_url,
)
from codesearch.service import Service
from conftest import CountingEmbedder, RepoBuilder, require_services

integration = pytest.mark.integration

SHOP = """\
def price(amount):
    return amount


class Shop:
    def pay(self, amount):
        return price(amount)
"""


# --- Addresses and names -------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "cloned"),
    [
        ("https://github.com/pallets/flask", "https://github.com/pallets/flask"),
        ("  https://github.com/pallets/flask.git ", "https://github.com/pallets/flask"),
        ("https://github.com/pallets/flask/tree/main/src", "https://github.com/pallets/flask"),
        ("HTTPS://www.github.com/pallets/flask/", "https://github.com/pallets/flask"),
        ("https://gitlab.com/group/sub/project.git", "https://gitlab.com/group/sub/project.git"),
    ],
)
def test_an_https_address_is_accepted_and_a_github_page_stands_for_its_repository(
    given: str, cloned: str
) -> None:
    assert clean_url(given) == cloned


@pytest.mark.parametrize(
    ("given", "why"),
    [
        ("", "Give the repository's address"),
        ("http://github.com/pallets/flask", "Only https addresses"),
        ("git@github.com:pallets/flask.git", "Only https addresses"),
        ("ssh://git@github.com/pallets/flask", "Only https addresses"),
        ("file:///etc/passwd", "Only https addresses"),
        ("ext::sh -c touch% /tmp/pwned", "Give the repository's address"),
        ("https://user:token@github.com/pallets/flask", "Leave the user name and password out"),
        ("https://github.com/pallets/flask?tab=readme", "cannot have a ? or a # part"),
        ("https://github.com/pallets", "is not a repository"),
        ("https://example.com/", "does not name a repository"),
        ("https://example.com/a/../b", "does not name a repository"),
        ("https://example.com:port/a", "is not a valid address"),
        ("https://github.com/pallets/fla sk", "Give the repository's address"),
    ],
)
def test_an_address_that_is_not_an_https_repository_is_refused_with_a_reason(
    given: str, why: str
) -> None:
    with pytest.raises(InvalidRepositoryError, match=why.replace("?", r"\?")):
        clean_url(given)


def test_a_repository_is_named_after_the_last_part_of_its_address() -> None:
    assert name_from_url("https://github.com/pallets/flask") == "flask"
    assert name_from_url("https://gitlab.com/group/sub/project.git") == "project"


@pytest.mark.parametrize("name", ["flask", "Flask-2", "my_repo", "a", "x.y", "1" * 100])
def test_a_plain_name_is_accepted(name: str) -> None:
    assert check_name(name) == name


@pytest.mark.parametrize(
    "name", ["", ".git", "..", "-rf", "a b", "trailing.", "con", "NUL.txt", "a/b", "1" * 101]
)
def test_a_name_that_cannot_be_a_directory_is_refused(name: str) -> None:
    with pytest.raises(InvalidRepositoryError):
        check_name(name)


def test_a_clone_never_reads_anything_but_https(repo: RepoBuilder, tmp_path: Path) -> None:
    repo.commit({"a.py": "x = 1\n"})

    with pytest.raises(GitError, match="Could not clone"):
        repositories.git_clone(str(repo.root), tmp_path / "copy", lambda *_: None)
    assert not (tmp_path / "copy" / "HEAD").exists()


# --- Jobs ----------------------------------------------------------------------------


def jobs_alone() -> Jobs:
    return Jobs(None)  # type: ignore[arg-type]  # the steps below need no context


def test_a_job_runs_in_the_background_and_tells_how_far_along_it_is() -> None:
    jobs = jobs_alone()
    go = threading.Event()

    def work(progress: Progress) -> str:
        progress("embedding code", 10, 40)
        go.wait(5)
        return "Indexed 3 files."

    job = jobs._submit("add", "demo", work)
    assert (job.repo, job.kind) == ("demo", "add")
    seen = jobs.wait(job.id, timeout=0.2)
    assert (seen.state, seen.stage, seen.done, seen.total) == ("running", "embedding code", 10, 40)

    go.set()
    over = jobs.wait(job.id, timeout=5)
    assert (over.state, over.message, over.stage) == ("done", "Indexed 3 files.", None)
    assert over.started is not None
    assert over.finished is not None


def test_asking_twice_for_the_same_job_gives_the_same_job() -> None:
    jobs = jobs_alone()
    go = threading.Event()
    first = jobs._submit("update", "demo", lambda progress: str(go.wait(5)))
    second = jobs._submit("update", "demo", lambda progress: "never run")

    assert second.id == first.id
    with pytest.raises(JobConflictError, match="demo is busy: an update"):
        jobs._submit("remove", "demo", lambda progress: "never run")
    go.set()
    assert jobs.wait(first.id, timeout=5).message == "True"
    assert [job.id for job in jobs.recent()] == [first.id]


def test_jobs_run_one_after_the_other_in_the_order_they_were_asked_for() -> None:
    jobs = jobs_alone()
    order: list[str] = []

    def work(name: str) -> Callable[[Progress], str]:
        def run(progress: Progress) -> str:
            order.append(name)
            return name

        return run

    ids = [jobs._submit("history", name, work(name)).id for name in ("a", "b", "c")]
    for job_id in ids:
        jobs.wait(job_id, timeout=5)

    assert order == ["a", "b", "c"]
    assert [job.repo for job in jobs.recent()] == ["c", "b", "a"]  # the newest first


def test_a_failed_job_says_why_in_words_fit_for_the_page() -> None:
    jobs = jobs_alone()

    def plain(progress: Progress) -> str:
        raise GitError("Could not clone https://github.com/acme/nope: repository not found")

    def unexpected(progress: Progress) -> str:
        raise KeyError("password=hunter2")

    told = jobs.wait(jobs._submit("add", "nope", plain).id, timeout=5)
    hidden = jobs.wait(jobs._submit("add", "other", unexpected).id, timeout=5)

    assert (told.state, told.message) == (
        "failed",
        "Could not clone https://github.com/acme/nope: repository not found",
    )
    assert hidden.state == "failed"
    assert "hunter2" not in (hidden.message or "")
    assert "KeyError" in (hidden.message or "")


def test_only_the_latest_jobs_are_remembered() -> None:
    jobs = jobs_alone()
    last: Job | None = None
    for number in range(60):
        last = jobs._submit("history", f"r{number}", lambda progress: "ok")
        jobs.wait(last.id, timeout=5)

    remembered = jobs.recent()
    assert len(remembered) <= 51
    assert last is not None
    assert remembered[0].id == last.id


# --- Against the real services -------------------------------------------------------


@dataclass
class Place:
    """Where a test adds repositories: its own directory, collections and model name."""

    context: Context
    source: RepoBuilder
    url: str
    name: str
    embedder: CountingEmbedder
    clones: list[str]

    @property
    def repos_dir(self) -> Path:
        return self.context.settings.repos_dir

    def points(self, collection: str) -> int:
        qdrant = self.context.qdrant
        if not qdrant.collection_exists(collection):
            return 0
        of_repo = models.Filter(
            must=[models.FieldCondition(key="repo", match=models.MatchValue(value=self.name))]
        )
        return qdrant.count(collection, count_filter=of_repo, exact=True).count


@pytest.fixture
def place(repo: RepoBuilder, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Place]:
    require_services()
    tag = uuid.uuid4().hex[:8]
    embedder = CountingEmbedder(f"fake-{tag}")
    settings = get_settings().model_copy(
        update={
            "qdrant_collection": f"test_chunks_{tag}",
            "qdrant_history_collection": f"test_history_{tag}",
            "embedding_model": embedder.name,
            "repos_dir": tmp_path_factory.mktemp("repos"),
            "github_token": None,
        }
    )
    clones: list[str] = []

    def clone(url: str, target: Path, progress: Progress) -> None:
        # Stands in for the download: copies the local repository the address stands for.
        clones.append(url)
        progress("downloading the repository", 1, 1)
        subprocess.run(
            ["git", "clone", "--quiet", "--no-checkout", str(repo.root), str(target)], check=True
        )

    engine = store.get_engine()
    qdrant = QdrantClient(url=settings.qdrant_url)
    context = Context(settings, engine, qdrant, lambda: embedder, clone)
    name = f"shop-{tag}"
    repo.commit({"shop.py": SHOP, "README.md": "# Shop\n"}, "Add the shop")
    try:
        yield Place(context, repo, f"https://example.invalid/acme/{name}", name, embedder, clones)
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


def snapshot_of(place: Place) -> store.Snapshot | None:
    with place.context.engine.connect() as connection:
        return store.find_snapshot(connection, place.name)


def commits_of(place: Place) -> int:
    with place.context.engine.connect() as connection:
        return len(store.commit_shas(connection, place.name))


@integration
def test_adding_clones_indexes_and_reads_the_history(place: Place) -> None:
    stages: list[str] = []

    def record(stage: str, done: int, total: int | None) -> None:
        if not stages or stages[-1] != stage:
            stages.append(stage)

    url, name, target = repositories.prepare_add(place.context, place.url)
    message = repositories.add(place.context, url, name, target, record)

    snapshot = snapshot_of(place)
    assert name == place.name
    assert target == place.repos_dir / place.name
    assert snapshot is not None
    assert snapshot.commit_sha == place.source.git("rev-parse", "HEAD").strip()
    assert snapshot.source == str(target.resolve())
    assert commits_of(place) == 1
    assert message.startswith("Indexed 2 files at ")
    assert "History: 1 commits" in message
    assert place.clones == [place.url]
    assert not (place.repos_dir / f".{place.name}.partial").exists()
    for stage in (
        "downloading the repository",
        "reading files",
        "embedding code",
        "writing the search index",
        "reading commits",
        "embedding commits",
    ):
        assert stage in stages, stage


@integration
def test_a_repository_cannot_be_added_twice_under_one_name(place: Place) -> None:
    jobs = Jobs(place.context)
    added = jobs.wait(jobs.add(place.url).id, timeout=120)
    assert added.state == "done", added.message

    with pytest.raises(RepositoryExistsError, match="indexed already"):
        jobs.add(place.url)
    place.repos_dir.joinpath("other").mkdir()
    with pytest.raises(RepositoryExistsError, match="is not a clone of"):
        jobs.add("https://example.invalid/acme/other")


@integration
def test_an_update_fetches_the_new_commits_and_indexes_them_with_the_history(
    place: Place,
) -> None:
    jobs = Jobs(place.context)
    assert jobs.wait(jobs.add(place.url).id, timeout=120).state == "done"
    newer = place.source.commit(
        {"shop.py": SHOP + "\n\ndef discount():\n    return 0\n"}, "Add a discount"
    )

    updated = jobs.wait(jobs.update(place.name).id, timeout=120)

    assert updated.state == "done", updated.message
    snapshot = snapshot_of(place)
    assert snapshot is not None
    assert snapshot.commit_sha == newer
    assert commits_of(place) == 2


@integration
def test_the_history_is_read_up_to_the_commit_the_code_is_at(place: Place) -> None:
    index_repository(
        place.source.root,
        "HEAD",
        place.name,
        embedder=place.embedder,
        engine=place.context.engine,
        qdrant=place.context.qdrant,
        collection=place.context.settings.qdrant_collection,
    )
    place.source.commit({"later.py": "y = 2\n"}, "Not indexed yet")
    assert commits_of(place) == 0
    jobs = Jobs(place.context)

    read = jobs.wait(jobs.read_history(place.name).id, timeout=120)

    assert read.state == "done", read.message
    assert commits_of(place) == 1  # not the commit after the indexed one
    assert read.message == (
        "History: 1 commits, 0 issues and pull requests. "
        "Issues and pull requests: the origin of the repository is not on GitHub."
    )


@integration
def test_removing_deletes_the_index_the_history_and_the_clone(place: Place) -> None:
    jobs = Jobs(place.context)
    assert jobs.wait(jobs.add(place.url).id, timeout=120).state == "done"
    settings = place.context.settings
    assert place.points(settings.qdrant_collection) > 0
    assert place.points(settings.qdrant_history_collection) > 0

    removed = jobs.wait(jobs.remove(place.name).id, timeout=120)

    assert removed.state == "done", removed.message
    assert removed.message == f"Removed {place.name}: its index, its history and its clone."
    assert snapshot_of(place) is None
    assert commits_of(place) == 0
    with place.context.engine.connect() as connection:
        assert store.history_state(connection, place.name) is None
    assert place.points(settings.qdrant_collection) == 0
    assert place.points(settings.qdrant_history_collection) == 0
    assert not (place.repos_dir / place.name).exists()
    assert place.source.root.is_dir()  # what it was cloned from is not touched
    with pytest.raises(NotIndexedError):
        jobs.remove(place.name)


@integration
def test_removing_a_repository_indexed_from_elsewhere_leaves_its_files_alone(
    place: Place,
) -> None:
    index_repository(
        place.source.root,
        "HEAD",
        place.name,
        embedder=place.embedder,
        engine=place.context.engine,
        qdrant=place.context.qdrant,
        collection=place.context.settings.qdrant_collection,
    )

    message = repositories.remove(place.context, place.name, lambda *_: None)

    assert snapshot_of(place) is None
    assert "were left alone" in message
    assert (place.source.root / "shop.py").is_file()


@integration
def test_a_repository_whose_clone_is_gone_says_so(place: Place) -> None:
    jobs = Jobs(place.context)
    assert jobs.wait(jobs.add(place.url).id, timeout=120).state == "done"
    repositories.remove_tree(place.repos_dir / place.name)

    failed = jobs.wait(jobs.update(place.name).id, timeout=120)

    assert failed.state == "failed"
    assert "is not at" in (failed.message or "")


@integration
def test_nothing_is_done_for_a_repository_that_is_not_indexed(place: Place) -> None:
    jobs = Jobs(place.context)
    for start in (jobs.update, jobs.read_history, jobs.remove):
        with pytest.raises(NotIndexedError, match="is not indexed"):
            start(place.name)
    assert jobs.recent() == []


def test_git_never_waits_for_someone_to_log_in() -> None:
    environment = git_environment()

    assert environment["GIT_TERMINAL_PROMPT"] == "0"
    assert environment["GCM_INTERACTIVE"] == "never"  # the login window of Windows
    assert int(environment["GIT_HTTP_LOW_SPEED_TIME"]) > 0


def test_a_second_address_under_a_name_being_added_is_refused() -> None:
    jobs = jobs_alone()
    go = threading.Event()
    first = jobs._submit("add", "demo", lambda progress: str(go.wait(5)), address="https://a/b")

    same = jobs._submit("add", "demo", lambda progress: "never run", address="https://a/b")
    with pytest.raises(JobConflictError):
        jobs._submit("add", "demo", lambda progress: "never run", address="https://c/d")

    assert same.id == first.id
    go.set()
    jobs.wait(first.id, timeout=5)


def test_a_plain_folder_inside_a_repository_is_not_its_clone(repo: RepoBuilder) -> None:
    repo.commit({"a.py": "x = 1\n"})
    repo.git("remote", "add", "origin", "https://github.com/acme/outer")
    inner = repo.root / "sub"
    inner.mkdir()

    assert not repositories._is_clone_of(inner, "https://github.com/acme/outer")
    assert repositories._is_clone_of(repo.root, "https://github.com/acme/outer")


@integration
def test_removing_one_of_two_repositories_indexed_from_a_clone_keeps_the_clone(
    place: Place,
) -> None:
    url, name, target = repositories.prepare_add(place.context, place.url)
    repositories.add(place.context, url, name, target, lambda *_: None)
    second = f"{name}-b"
    index_repository(
        target,
        "HEAD",
        second,
        embedder=place.embedder,
        engine=place.context.engine,
        qdrant=place.context.qdrant,
        collection=place.context.settings.qdrant_collection,
    )
    try:
        message = repositories.remove(place.context, name, lambda *_: None)

        assert (target / ".git").is_dir()
        assert second in message
        assert "stays" in message
        repositories.remove(place.context, second, lambda *_: None)
        assert not target.exists()  # the last one to use it takes it along
    finally:
        with place.context.engine.begin() as connection:
            connection.execute(text("DELETE FROM snapshots WHERE repo = :r"), {"r": second})


@integration
def test_an_update_survives_a_tag_moved_on_the_remote(place: Place) -> None:
    place.source.git("tag", "v1")
    url, name, target = repositories.prepare_add(place.context, place.url)
    repositories.add(place.context, url, name, target, lambda *_: None)
    newer = place.source.commit({"shop.py": SHOP + "\nLIMIT = 1\n"}, "Add a limit")
    place.source.git("tag", "-f", "v1")

    repositories.update(place.context, name, lambda *_: None)

    snapshot = snapshot_of(place)
    assert snapshot is not None
    assert snapshot.commit_sha == newer
    assert GitRepo(target).resolve("refs/tags/v1") == newer


@integration
def test_an_update_follows_a_default_branch_that_was_renamed(place: Place) -> None:
    url, name, target = repositories.prepare_add(place.context, place.url)
    repositories.add(place.context, url, name, target, lambda *_: None)
    place.source.git("branch", "-m", "main", "trunk")
    newer = place.source.commit({"shop.py": SHOP + "\nLIMIT = 2\n"}, "On the new branch")

    repositories.update(place.context, name, lambda *_: None)

    snapshot = snapshot_of(place)
    assert snapshot is not None
    assert snapshot.commit_sha == newer


@integration
def test_a_project_moved_to_another_folder_still_finds_its_clones(place: Place) -> None:
    url, name, target = repositories.prepare_add(place.context, place.url)
    repositories.add(place.context, url, name, target, lambda *_: None)
    with place.context.engine.begin() as connection:
        connection.execute(
            text("UPDATE snapshots SET source_path = :path WHERE repo = :repo"),
            {"path": str(place.repos_dir.parent / "gone" / name), "repo": name},
        )

    repositories.read_history(place.context, name, lambda *_: None)
    message = repositories.remove(place.context, name, lambda *_: None)

    assert message.endswith("its index, its history and its clone.")
    assert not target.exists()


@integration
def test_impact_reaches_across_a_src_layout_with_an_empty_init_and_an_alias(place: Place) -> None:
    place.source.commit(
        {
            "src/tool/__init__.py": "",
            "src/tool/errors.py": (
                "class Maker:\n    def call(self):\n        return 1\n\n"
                "_maker = Maker()\ncall = _maker.call\nhook = Maker()\n"
            ),
            "src/tool/user.py": (
                "from tool.errors import call, hook\n\n"
                "def uses_alias():\n    call()\n\ndef uses_variable():\n    hook()\n"
            ),
        },
        "A package under src",
    )
    url, name, target = repositories.prepare_add(place.context, place.url)
    repositories.add(place.context, url, name, target, lambda *_: None)
    settings = place.context.settings.model_copy(
        update={"answer_provider": "anthropic", "anthropic_api_key": None}
    )
    service = Service(
        settings,
        engine=place.context.engine,
        qdrant=place.context.qdrant,
        load_embedder=lambda model: place.embedder,
    )

    by_method, _ = service.impact(name, "Maker.call", 2)
    by_alias, _ = service.impact(name, "call", 2)
    by_variable, _ = service.impact(name, "hook", 2)

    assert [item.qualname for item in by_method.dependents] == ["uses_alias"]
    assert [item.qualname for item in by_alias.dependents] == ["uses_alias"]
    assert [item.qualname for item in by_variable.dependents] == ["uses_variable"]


@integration
def test_the_link_of_a_commit_follows_a_repository_added_again(place: Place) -> None:
    settings = place.context.settings.model_copy(
        update={"answer_provider": "anthropic", "anthropic_api_key": None}
    )
    service = Service(
        settings,
        engine=place.context.engine,
        qdrant=place.context.qdrant,
        load_embedder=lambda model: place.embedder,
    )
    for owner in ("old", "new"):
        url, name, target = repositories.prepare_add(place.context, place.url)
        repositories.add(place.context, url, name, target, lambda *_: None)
        GitRepo(target)._git("remote", "set-url", "origin", f"https://github.com/{owner}/shop")

        found, _ = service.changes(name, "shop", "keyword")

        assert found[0].url is not None
        assert found[0].url.startswith(f"https://github.com/{owner}/shop/commit/")
        repositories.remove(place.context, name, lambda *_: None)
