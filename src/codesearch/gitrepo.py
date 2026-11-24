"""Read-only access to a git repository's object database.

Files are read from git objects at a given commit, never from the working
tree. That makes an index reproducible (it is pinned to a commit SHA), lets any
commit be indexed without checking it out, and gives every file a content hash
for free: its blob SHA.

The git command line is used rather than a binding library. The plumbing
commands have a stable, documented output format, and this keeps native
dependencies out of the project.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

_OBJECT_ID = re.compile(r"[0-9a-f]{40}([0-9a-f]{24})?")  # SHA-1, or SHA-256 repositories
_REGULAR_FILE_MODES = frozenset({"100644", "100755"})

# What `git log` prints for each commit: a marker, the hash, then author, date
# (ISO 8601), subject and body, each followed by a NUL. The patch comes after.
#
# A commit message cannot contain a NUL, so the fields cannot be forged from
# inside one. Files can contain anything, the marker included, but every line
# of a patch begins with `+`, `-`, a space or a header word. A marker at the
# very start of a line, followed by a hash and a NUL, is therefore a new commit
# and nothing else.
_LOG_FORMAT = "%x1e%H%x00%an%x00%aI%x00%s%x00%b%x00"
_RECORD_MARKER = b"\n\x1e"
_RECORD_START = re.compile(rb"[0-9a-f]{40}(?:[0-9a-f]{24})?\x00")


class GitError(RuntimeError):
    """A git command failed, or the repository does not contain what was asked for."""


@dataclass(frozen=True, slots=True)
class TreeEntry:
    """A regular file in a commit's tree."""

    path: str
    """Relative to the repository root, with ``/`` separators on every platform."""
    blob_sha: str
    size: int


@dataclass(frozen=True, slots=True)
class LogEntry:
    """A commit as `git log` describes it, with the patch it applies to its parent."""

    sha: str
    author: str
    date: str
    """When it was written, in ISO 8601 with its UTC offset."""
    subject: str
    body: str
    patch: str


class GitRepo:
    def __init__(self, path: Path | str) -> None:
        if shutil.which("git") is None:
            raise GitError("the git executable was not found on PATH")
        self.path = Path(path)
        if not self.path.is_dir():
            raise GitError(f"not a directory: {self.path}")
        self._git("rev-parse", "--git-dir")

    def resolve(self, rev: str = "HEAD") -> str:
        """The full SHA of the commit that ``rev`` (a branch, tag or SHA) points to."""
        if rev.startswith("-"):
            # Never let a revision be read as a command-line option.
            raise GitError(f"invalid revision: {rev!r}")
        try:
            output = self._git("rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}")
        except GitError:
            raise GitError(f"unknown revision: {rev!r}") from None
        return output.decode("ascii").strip()

    def fetch(self) -> None:
        """Download new commits and tags from the remote the repository was cloned from.

        A tag that was moved on the remote is moved here too: without ``--force``
        git refuses, and one moved tag would stop every later update.
        """
        self._git("fetch", "--quiet", "--force", "--tags", "origin")

    def follow_default_branch(self) -> bool:
        """Point ``origin/HEAD`` at the remote's default branch, which may have been renamed."""
        try:
            self._git("remote", "set-head", "origin", "--auto")
        except GitError:
            return False  # the remote does not say; what is recorded stays
        return True

    def list_files(self, commit: str) -> list[TreeEntry]:
        """Every regular file in ``commit``, sorted by path.

        Symlinks and submodules are left out: neither has file content of its own.
        """
        output = self._git("ls-tree", "-r", "-z", "--long", self.resolve(commit))
        entries: list[TreeEntry] = []
        # Each record is `<mode> <type> <sha> <size>\t<path>\0`. With -z the
        # path is raw bytes, so names with spaces, quotes or newlines are safe.
        for record in output.split(b"\0"):
            if not record:
                continue
            meta, _, raw_path = record.partition(b"\t")
            mode, kind, sha, size = meta.decode("ascii").split()
            if kind != "blob" or mode not in _REGULAR_FILE_MODES:
                continue
            entries.append(TreeEntry(raw_path.decode("utf-8", errors="replace"), sha, int(size)))
        entries.sort(key=lambda entry: entry.path)
        return entries

    def blobs(self) -> BlobReader:
        """Open a reader for file contents. Use it as a context manager."""
        return BlobReader(self.path)

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        """Whether ``descendant`` has ``ancestor`` in its history (a commit is its own ancestor)."""
        result = subprocess.run(
            [
                "git",
                "-C",
                str(self.path),
                "merge-base",
                "--is-ancestor",
                self.resolve(ancestor),
                self.resolve(descendant),
            ],
            capture_output=True,
            check=False,
            env=git_environment(),
        )
        if result.returncode not in (0, 1):
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise GitError(f"git merge-base failed in {self.path}: {detail}")
        return result.returncode == 0

    def reachable(self, rev: str) -> frozenset[str]:
        """The hash of every commit in the history of ``rev``, itself included."""
        return frozenset(self._git("rev-list", self.resolve(rev), "--").decode("ascii").split())

    def count_commits(self, rev: str, since: str | None = None) -> int:
        """How many commits `log_patches` with the same arguments goes through."""
        revisions = [self.resolve(rev)]
        if since is not None:
            revisions.append("^" + self.resolve(since))
        return int(self._git("rev-list", "--count", *revisions, "--").decode("ascii").strip())

    def remote_url(self, remote: str = "origin") -> str | None:
        """Where the repository was cloned from, or None if it has no such remote."""
        try:
            output = self._git("remote", "get-url", remote)
        except GitError:
            return None
        return output.decode("utf-8", errors="replace").strip()

    def log_patches(self, rev: str, since: str | None = None) -> Iterator[LogEntry]:
        """Every commit reachable from ``rev``, parents before children, with its patch.

        With ``since``, commits reachable from that commit are left out, so
        only what is new is produced. Patches come without context lines and
        with full blob ids: they say exactly which lines of which content changed.

        A merge commit has no patch. What it brings in is already attributed
        to the commits it merges.
        """
        revisions = [self.resolve(rev)]
        if since is not None:
            revisions.append("^" + self.resolve(since))
        process = subprocess.Popen(
            [
                "git",
                "-c",
                "core.quotepath=false",
                "-C",
                str(self.path),
                "log",
                "--topo-order",
                "--reverse",
                "--patch",
                "--unified=0",
                "--find-renames",
                "--full-index",
                "--no-color",
                "--no-ext-diff",
                "--no-textconv",
                f"--format={_LOG_FORMAT}",
                *revisions,
                "--",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=git_environment(),
        )
        stdout = process.stdout
        assert stdout is not None
        try:
            # Read as a stream: the patches of a long history do not fit comfortably in memory.
            for record in _records(iter(lambda: stdout.read(1 << 20), b"")):
                yield _log_entry(record)
        finally:
            stdout.close()
            status = process.wait()
        if status != 0:
            raise GitError(f"git log failed in {self.path}")

    def _git(self, *args: str) -> bytes:
        result = subprocess.run(
            ["git", "-C", str(self.path), *args],
            capture_output=True,
            check=False,
            env=git_environment(),
        )
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise GitError(f"git {args[0]} failed in {self.path}: {detail}")
        return result.stdout


class BlobReader:
    """Reads many blobs through one long-lived ``git cat-file --batch`` process.

    Starting a process per file would dominate indexing time on large
    repositories; here each read is one request and one response on a pipe.
    """

    def __init__(self, repo_path: Path) -> None:
        self._process = subprocess.Popen(
            ["git", "-C", str(repo_path), "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=git_environment(),
        )

    def read(self, blob_sha: str) -> bytes:
        if not _OBJECT_ID.fullmatch(blob_sha):
            # The batch protocol is line-based: anything but a plain object id
            # could smuggle in a second request.
            raise GitError(f"not an object id: {blob_sha!r}")
        stdin, stdout = self._process.stdin, self._process.stdout
        if stdin is None or stdout is None or stdin.closed:
            raise GitError("the blob reader is closed")
        stdin.write(blob_sha.encode("ascii") + b"\n")
        stdin.flush()

        # The reply is `<sha> <type> <size>\n<content>\n`, or `<sha> missing\n`.
        header = stdout.readline().split()
        if len(header) != 3:
            raise GitError(f"object not found: {blob_sha}")
        kind, size = header[1], int(header[2])
        content = stdout.read(size)
        stdout.read(1)
        if kind != b"blob":
            raise GitError(f"object {blob_sha} is a {kind.decode()}, not a blob")
        if len(content) != size:
            raise GitError(f"truncated read of {blob_sha}")
        return content

    def close(self) -> None:
        if self._process.stdin is not None and not self._process.stdin.closed:
            self._process.stdin.close()
        if self._process.stdout is not None:
            self._process.stdout.close()
        self._process.wait()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def _records(blocks: Iterable[bytes]) -> Iterator[bytes]:
    """The commits in the output of `git log`, however that output is cut into blocks."""
    # git starts its output with the marker; the newline in front makes the
    # first commit look like every later one.
    pending = b"\n"
    for block in blocks:
        *complete, pending = _split_records(pending + block)
        yield from complete
    if pending.strip():
        yield pending.removeprefix(_RECORD_MARKER)


def _split_records(data: bytes) -> list[bytes]:
    """Cut the output of `git log` into commits; the last piece may be incomplete.

    Every piece but the last is a whole commit, without its marker. The last
    one keeps its marker, so that more output can be appended to it.
    """
    records: list[bytes] = []
    start = 0
    position = data.find(_RECORD_MARKER)
    while position != -1:
        after = position + len(_RECORD_MARKER)
        # Only a marker followed by a hash starts a commit. Anything else is
        # the marker character inside a file, where a line happens to begin with it.
        if _RECORD_START.match(data, after):
            if position > start:
                records.append(data[start:position])
            start = after
        position = data.find(_RECORD_MARKER, after)
    tail = data[start:]
    # The end of the data may cut a marker, or the hash after it, in half.
    return [*records, _RECORD_MARKER + tail if start else tail]


def _log_entry(record: bytes) -> LogEntry:
    fields = record.decode("utf-8", errors="replace").split("\x00", 5)
    if len(fields) != 6:
        raise GitError("unexpected output from git log")
    sha, author, date, subject, body, patch = fields
    return LogEntry(sha.strip(), author, date.strip(), subject.strip(), body.strip(), patch)


def git_environment() -> dict[str, str]:
    """The environment git runs in here: it never waits for a person, or for a dead network."""
    return {
        **os.environ,
        "GIT_OPTIONAL_LOCKS": "0",  # reading must never take a lock in the repository
        "GIT_TERMINAL_PROMPT": "0",  # fail instead of waiting for input nobody will type
        # On Windows the credential manager opens a login window instead, and a server
        # waits for it forever. Credentials it has stored are still used.
        "GCM_INTERACTIVE": "never",
        # A transfer slower than 1 kB/s for five minutes has stalled.
        "GIT_HTTP_LOW_SPEED_LIMIT": "1000",
        "GIT_HTTP_LOW_SPEED_TIME": "300",
    }
