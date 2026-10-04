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
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

_OBJECT_ID = re.compile(r"[0-9a-f]{40}([0-9a-f]{24})?")  # SHA-1, or SHA-256 repositories
_REGULAR_FILE_MODES = frozenset({"100644", "100755"})


class GitError(RuntimeError):
    """A git command failed, or the repository does not contain what was asked for."""


@dataclass(frozen=True, slots=True)
class TreeEntry:
    """A regular file in a commit's tree."""

    path: str
    """Relative to the repository root, with ``/`` separators on every platform."""
    blob_sha: str
    size: int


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
        """Download new commits and tags from the remote the repository was cloned from."""
        self._git("fetch", "--quiet", "--tags", "origin")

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

    def _git(self, *args: str) -> bytes:
        result = subprocess.run(
            ["git", "-C", str(self.path), *args],
            capture_output=True,
            check=False,
            env=_environment(),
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
            env=_environment(),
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


def _environment() -> dict[str, str]:
    return {
        **os.environ,
        "GIT_OPTIONAL_LOCKS": "0",  # reading must never take a lock in the repository
        "GIT_TERMINAL_PROMPT": "0",  # fail instead of waiting for input nobody will type
    }
