"""Adding, updating and removing repositories, as jobs the web page starts and watches.

Adding a repository clones it from its https address into the repositories
directory, indexes its code at the default branch and reads its history:
commits, and the issues and pull requests on GitHub. Updating one fetches
what is new and does the same from there. Removing one deletes its index, its
history and, if it is under the repositories directory, its clone.

A job takes minutes, an hour for a large repository on a CPU, so it does not
run in the request that asks for it. Jobs run one after the other on a thread
of the server, and tell how far along they are. One job at a time is not a
limit of this module but of the hardware: indexing uses all of the GPU, or
every core, and a second job alongside would only make both slower.
Searches still run while a job does: the job takes the models one batch at a
time, and a search takes its turn between two batches.

The same steps are behind ``codesearch add`` and ``codesearch remove``, which
run them in the terminal instead.
"""

from __future__ import annotations

import logging
import os
import queue
import re
import shutil
import stat
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from qdrant_client import QdrantClient, models
from sqlalchemy import Engine
from sqlalchemy.exc import OperationalError

from codesearch import store
from codesearch.config import Settings
from codesearch.gitrepo import GitError, GitRepo, git_environment
from codesearch.history import update_history
from codesearch.indexer import Progress, index_repository
from codesearch.models import Embedder

logger = logging.getLogger(__name__)

Kind = Literal["add", "update", "history", "remove"]
State = Literal["queued", "running", "done", "failed"]
# Clones the repository at an address into a directory, telling how far along it is.
Clone = Callable[[str, Path, Progress], None]

# A repository's name is a directory name and goes into URLs: letters, digits,
# `.`, `_` and `-`, starting and ending with a letter or a digit or `_`/`-`.
# Windows drops a trailing dot from a directory name, so a name cannot end with one.
_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,98}[A-Za-z0-9_-])?")
# Names Windows keeps for devices: a directory cannot have them, whatever its extension.
_DEVICE = re.compile(r"(?i)(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?")
_GITHUB_HOSTS = ("github.com", "www.github.com")
_CLONE_PROGRESS = re.compile(rb"(Receiving objects|Resolving deltas):\s+\d+% \((\d+)/(\d+)\)")
_CLONE_STAGES = {
    b"Receiving objects": "downloading the repository",
    b"Resolving deltas": "unpacking the repository",
}
_KEPT_JOBS = 50
_SHOWN_ERROR = 600


class RepositoryError(ValueError):
    """A request about a repository that cannot be done, with a message fit to show as it is."""


class InvalidRepositoryError(RepositoryError):
    """The address or the name given for a new repository is not usable."""


class RepositoryExistsError(RepositoryError):
    """A repository with that name is indexed already, or its directory is taken."""


class NotIndexedError(RepositoryError, LookupError):
    """No repository is indexed under that name."""


class JobConflictError(RepositoryError):
    """Another job is already at work on that repository."""


@dataclass(slots=True)
class Job:
    """One piece of work on one repository, and how far along it is."""

    id: str
    kind: Kind
    repo: str
    state: State = "queued"
    stage: str | None = None
    """What it is doing now, as a few words: "embedding code"."""
    done: int = 0
    total: int | None = None
    """How much the stage has to do, when that is known."""
    message: str | None = None
    """Once it is over: what it did, or why it failed."""
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    address: str | None = None
    """For a repository being added: where it comes from."""

    @property
    def active(self) -> bool:
        return self.state in ("queued", "running")


# --- Addresses and names -------------------------------------------------------------


def clean_url(url: str) -> str:
    """The address to clone, checked: https, a host and a path, and nothing else.

    A GitHub page of a repository (``.../tree/main/src``, say) stands for the
    repository itself.
    """
    url = url.strip()
    if not url or any(character.isspace() or ord(character) < 32 for character in url):
        raise InvalidRepositoryError(
            "Give the repository's address, such as https://github.com/pallets/flask."
        )
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port  # raises for a port that is not a number
    except ValueError:
        raise InvalidRepositoryError(f"{url} is not a valid address.") from None
    if parts.scheme.lower() != "https" or not host:
        raise InvalidRepositoryError(
            "Only https addresses can be added, such as https://github.com/pallets/flask."
        )
    if parts.username is not None or parts.password is not None:
        # It would be stored in the clone's settings and shown in its address.
        raise InvalidRepositoryError(
            "Leave the user name and password out of the address. A private repository "
            "is cloned with the credentials git has stored on the server."
        )
    if parts.query or parts.fragment:
        raise InvalidRepositoryError("The address cannot have a ? or a # part.")
    segments = [segment for segment in parts.path.split("/") if segment]
    if not segments or any(segment in (".", "..") for segment in segments):
        raise InvalidRepositoryError(f"{url} does not name a repository.")
    if host.lower() in _GITHUB_HOSTS:
        if len(segments) < 2:
            raise InvalidRepositoryError(
                f"{url} is not a repository; its address looks like https://github.com/OWNER/NAME."
            )
        owner, name = segments[0], segments[1].removesuffix(".git")
        return f"https://github.com/{owner}/{name}"
    return url


def name_from_url(url: str) -> str:
    """The name a repository gets unless it is given one: the last part of its address."""
    last = urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1]
    return last.removesuffix(".git")


def check_name(name: str) -> str:
    if not _NAME.fullmatch(name) or _DEVICE.fullmatch(name):
        raise InvalidRepositoryError(
            f"{name!r} cannot be a repository's name. Use letters, digits, '.', '_' and '-', "
            "starting with a letter or a digit."
        )
    return name


# --- The steps -----------------------------------------------------------------------


def prepare_add(context: Context, url: str, name: str | None = None) -> tuple[str, str, Path]:
    """Check that a repository can be added; returns its address, its name and its directory.

    Raises before anything is done, so that the page can say what is wrong at once.
    """
    url = clean_url(url)
    name = check_name(name.strip() if name and name.strip() else name_from_url(url))
    with context.engine.connect() as connection:
        if store.find_snapshot(connection, name) is not None:
            raise RepositoryExistsError(
                f"A repository named {name} is indexed already. Update it, or add this one "
                "under another name."
            )
    target = context.settings.repos_dir / name
    if target.exists() and not _is_clone_of(target, url):
        raise RepositoryExistsError(
            f"{target} exists and is not a clone of {url}. Add the repository under another name."
        )
    return url, name, target


def add(context: Context, url: str, name: str, target: Path, progress: Progress) -> str:
    """Clone a repository, index its code and read its history."""
    if not target.exists():
        # Cloned next to where it goes, and moved there once complete: a clone that
        # stops half way is never taken for a repository.
        partial = target.with_name(f".{name}.partial")
        if partial.exists():
            remove_tree(partial)
        target.parent.mkdir(parents=True, exist_ok=True)
        progress("downloading the repository", 0, None)
        context.clone(url, partial, progress)
        partial.rename(target)
    return _index_and_read(context, name, target, "HEAD", progress)


def update(context: Context, name: str, progress: Progress) -> str:
    """Fetch what is new on the remote and bring the index and the history up to it.

    A repository without a remote is indexed where its current branch is.
    """
    path = clone_of(context, known(context, name))
    git = GitRepo(path)
    rev = "HEAD"
    if git.remote_url() is not None:
        progress("downloading new commits", 0, None)
        git.fetch()
        git.follow_default_branch()
        # Where the remote's default branch is now; the local branch stays where it was.
        try:
            rev = git.resolve("refs/remotes/origin/HEAD")
        except GitError:
            rev = "HEAD"
    return _index_and_read(context, name, path, rev, progress)


def read_history(context: Context, name: str, progress: Progress) -> str:
    """Read the history of a repository up to the commit its code is indexed at."""
    snapshot = known(context, name)
    report = update_history(
        clone_of(context, snapshot),
        snapshot.commit_sha,
        name,
        embedder=context.embedder(),
        engine=context.engine,
        qdrant=context.qdrant,
        collection=context.settings.qdrant_history_collection,
        token=_token(context.settings),
        wait_for_lock=True,
        progress=progress,
    )
    return _history_summary(report.commits, report.issues, report.github)


def remove(context: Context, name: str, progress: Progress) -> str:
    """Delete a repository's index and history, and its clone if it is one the page made."""
    progress("removing the index and the history", 0, None)
    engine, qdrant, settings = context.engine, context.qdrant, context.settings
    # Not while it is being indexed or read, here or by the worker that handles pushes.
    with (
        store.repo_lock(engine, f"index:{name}", wait=True),
        store.repo_lock(engine, f"history:{name}", wait=True),
    ):
        with engine.connect() as connection:
            snapshot = store.find_snapshot(connection, name)
            history = store.history_state(connection, name)
        if snapshot is None and history is None:
            raise NotIndexedError(f"{name} is not indexed.")
        of_repo = models.Filter(
            must=[models.FieldCondition(key="repo", match=models.MatchValue(value=name))]
        )
        # The points first: if this stops half way the rows are still there, the
        # repository is still listed, and removing it again finishes the job.
        for collection in (settings.qdrant_collection, settings.qdrant_history_collection):
            if qdrant.collection_exists(collection):
                qdrant.delete(collection, points_selector=models.FilterSelector(filter=of_repo))
        with engine.begin() as connection:
            store.delete_repository(connection, name)
            others = store.list_repositories(connection)
    path = _source(settings, name, snapshot)
    sharing = [
        row["name"]
        for row in others
        if _same_directory(_recorded(settings, row["name"], row["source"]), path)
    ]
    if sharing:
        return (
            f"Removed {name}: its index and its history. Its clone stays, because "
            f"{', '.join(sharing)} is indexed from it too."
        )
    if path.exists() and _inside(path, settings.repos_dir):
        progress("deleting the clone", 0, None)
        remove_tree(path)
        return f"Removed {name}: its index, its history and its clone."
    return f"Removed {name}: its index and its history. Its files at {path} were left alone."


def known(context: Context, name: str) -> store.Snapshot:
    with context.engine.connect() as connection:
        snapshot = store.find_snapshot(connection, name)
    if snapshot is None:
        raise NotIndexedError(f"{name} is not indexed.")
    return snapshot


def clone_of(context: Context, snapshot: store.Snapshot) -> Path:
    """Where the repository's clone is: where it was indexed from, or under the repositories."""
    path = _source(context.settings, snapshot.repo, snapshot)
    if not _is_repository(path):
        raise RepositoryError(
            f"The clone of {snapshot.repo} is not at {path} any more. Remove the repository "
            "and add it again."
        )
    return path


def _source(settings: Settings, name: str, snapshot: store.Snapshot | None) -> Path:
    return _recorded(settings, name, snapshot.source if snapshot is not None else None)


def _recorded(settings: Settings, name: str, source: str | None) -> Path:
    """Where a repository's files are.

    Where it was indexed from, if that is still there. Otherwise under the
    repositories directory: that is where a repository indexed before the source
    was recorded is, and where it still is after the project was moved.
    """
    if source and Path(source).exists():
        return Path(source)
    return settings.repos_dir / name


def _is_repository(path: Path) -> bool:
    """Whether a directory is itself a repository, not just a folder inside one."""
    return (path / ".git").exists() or (path / "HEAD").is_file()


def _same_directory(first: Path, second: Path) -> bool:
    return first.exists() and second.exists() and first.resolve() == second.resolve()


def _index_and_read(context: Context, name: str, path: Path, rev: str, progress: Progress) -> str:
    embedder = context.embedder()
    index = index_repository(
        path,
        rev,
        name,
        embedder=embedder,
        engine=context.engine,
        qdrant=context.qdrant,
        collection=context.settings.qdrant_collection,
        wait_for_lock=True,
        progress=progress,
    )
    # A failure to reach GitHub is told in the summary; the code and the commits are in.
    history = update_history(
        path,
        index.commit_sha,
        name,
        embedder=embedder,
        engine=context.engine,
        qdrant=context.qdrant,
        collection=context.settings.qdrant_history_collection,
        token=_token(context.settings),
        wait_for_lock=True,
        progress=progress,
    )
    return f"Indexed {index.files:,} files at {index.commit_sha[:12]}. " + _history_summary(
        history.commits, history.issues, history.github
    )


def _history_summary(commits: int, issues: int, github: str) -> str:
    text = f"History: {commits:,} commits, {issues:,} issues and pull requests."
    if github == "skipped" or github == "synced":
        return text
    return f"{text} Issues and pull requests: {github}."


def _token(settings: Settings) -> str | None:
    return settings.github_token.get_secret_value() if settings.github_token else None


def _is_clone_of(path: Path, url: str) -> bool:
    if not _is_repository(path):
        return False
    try:
        remote = GitRepo(path).remote_url()
    except GitError:
        return False
    return remote is not None and _same_address(remote, url)


def _same_address(first: str, second: str) -> bool:
    def key(url: str) -> str:
        return url.strip().rstrip("/").removesuffix(".git").lower()

    return key(first) == key(second)


def _inside(path: Path, directory: Path) -> bool:
    resolved = path.resolve()
    return resolved != directory.resolve() and resolved.is_relative_to(directory.resolve())


def remove_tree(path: Path) -> None:
    """Delete a directory, the read-only files git keeps its objects in included."""

    def writable_and_again(
        function: Callable[..., object], name: str, error: BaseException
    ) -> None:
        if not isinstance(error, PermissionError):
            raise error
        Path(name).chmod(stat.S_IWRITE)
        function(name)

    shutil.rmtree(path, onexc=writable_and_again)


def git_clone(url: str, target: Path, progress: Progress) -> None:
    """``git clone`` from an https address, with how far along the download is.

    No files are checked out: everything is read from git's own store, and a
    checkout would only take disk space, and fail on Windows for file names it
    does not allow. Git never asks for a password: one that is needed and not
    stored makes the clone fail instead of waiting for someone to type it.
    """
    command = [
        "git",
        # Only https, here and for anything the repository points to.
        "-c",
        "protocol.allow=never",
        "-c",
        "protocol.https.allow=always",
        "clone",
        "--progress",
        "--no-checkout",
        "--",
        url,
        str(target),
    ]
    process = subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=git_environment()
    )
    assert process.stderr is not None
    descriptor = process.stderr.fileno()
    said: list[bytes] = []
    pending = b""
    # Git rewrites its progress line in place with a carriage return.
    for chunk in iter(lambda: os.read(descriptor, 4096), b""):
        pending += chunk
        *lines, pending = re.split(rb"[\r\n]", pending)
        for line in lines:
            if match := _CLONE_PROGRESS.search(line):
                stage = _CLONE_STAGES[match.group(1)]
                progress(stage, int(match.group(2)), int(match.group(3)))
            elif line.strip():
                said = [*said[-20:], line]
    status = process.wait()
    process.stderr.close()
    if status != 0:
        detail = b"\n".join([*said, pending]).decode("utf-8", errors="replace").strip()
        raise GitError(f"Could not clone {url}: {detail or f'git exited with {status}'}")


# --- Jobs ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Context:
    """What the steps work with: the settings, the stores and the model."""

    settings: Settings
    engine: Engine
    qdrant: QdrantClient
    embedder: Callable[[], Embedder]
    """The model that embeds code and commits; asked for when a step needs it."""
    clone: Clone = git_clone


class Jobs:
    """Runs the steps above as jobs, one after the other, on a thread of its own."""

    def __init__(self, context: Context) -> None:
        self._context = context
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._queue: queue.Queue[tuple[str, Callable[[Progress], str]]] = queue.Queue()
        self._thread: threading.Thread | None = None

    def add(self, url: str, name: str | None = None) -> Job:
        url, name, target = prepare_add(self._context, url, name)
        return self._submit(
            "add",
            name,
            lambda progress: add(self._context, url, name, target, progress),
            address=url,
        )

    def update(self, name: str) -> Job:
        known(self._context, name)
        return self._submit("update", name, lambda progress: update(self._context, name, progress))

    def read_history(self, name: str) -> Job:
        known(self._context, name)
        return self._submit(
            "history", name, lambda progress: read_history(self._context, name, progress)
        )

    def remove(self, name: str) -> Job:
        known(self._context, name)
        return self._submit("remove", name, lambda progress: remove(self._context, name, progress))

    def recent(self) -> list[Job]:
        """Every job still remembered, the newest first."""
        with self._lock:
            return [replace(job) for job in reversed(self._jobs.values())]

    def wait(self, job_id: str, timeout: float | None = None) -> Job:
        """Wait for a job to be over; for the terminal and for tests."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                job = replace(self._jobs[job_id])
            if not job.active or (deadline is not None and time.monotonic() > deadline):
                return job
            time.sleep(0.05)

    def _submit(
        self,
        kind: Kind,
        repo: str,
        work: Callable[[Progress], str],
        address: str | None = None,
    ) -> Job:
        with self._lock:
            for job in self._jobs.values():
                if job.repo != repo or not job.active:
                    continue
                if job.kind == kind and job.address == address:
                    return replace(job)  # asked twice: the same job
                when = "is under way" if job.state == "running" else "is waiting its turn"
                raise JobConflictError(
                    f"{repo} is busy: {_DOING[job.kind]} {when}. Try again once it is over."
                )
            job = Job(id=uuid.uuid4().hex[:12], kind=kind, repo=repo, address=address)
            self._jobs[job.id] = job
            self._forget_old()
            self._queue.put((job.id, work))
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="jobs", daemon=True)
                self._thread.start()
            return replace(job)

    def _forget_old(self) -> None:
        over = [job.id for job in self._jobs.values() if not job.active]
        for job_id in over[: max(0, len(self._jobs) - _KEPT_JOBS)]:
            del self._jobs[job_id]

    def _set(self, job_id: str, **values: object) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                for key, value in values.items():
                    setattr(job, key, value)

    def _run(self) -> None:
        while True:
            job_id, work = self._queue.get()
            self._set(job_id, state="running", started=time.time())

            def progress(stage: str, done: int, total: int | None, job_id: str = job_id) -> None:
                self._set(job_id, stage=stage, done=done, total=total)

            try:
                message = work(progress)
            except Exception as error:
                self._set(job_id, state="failed", message=_failure(error), finished=time.time())
            else:
                self._set(job_id, state="done", message=message, stage=None, finished=time.time())


_DOING: dict[Kind, str] = {
    "add": "adding it",
    "update": "an update",
    "history": "reading its history",
    "remove": "removing it",
}


def _failure(error: Exception) -> str:
    """Why a job failed, in words fit for the page."""
    if isinstance(error, RepositoryError | GitError | store.RepositoryBusyError):
        return str(error)[:_SHOWN_ERROR]
    if isinstance(error, OperationalError):
        logger.exception("a job could not reach the database")
        return "The database could not be reached. Is it running? Try again once it is."
    if isinstance(error, OSError):
        return f"A file could not be read or written: {error}"[:_SHOWN_ERROR]
    logger.exception("a job failed")
    return f"Something went wrong ({type(error).__name__}). The server's log has the details."
