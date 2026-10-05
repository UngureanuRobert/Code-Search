"""Cutting the output of `git log` into commits, whatever files and messages contain.

The reader marks the start of each commit with a control character. A file
can contain that character too (this project's own source did, by accident,
and the check of its own history is what found it), so the reader must only
believe a marker that stands where a commit can start.
"""

from __future__ import annotations

from itertools import pairwise

from hypothesis import given, settings
from hypothesis import strategies as st

from codesearch.gitrepo import GitRepo, _log_entry, _records
from codesearch.history import read_history
from conftest import RepoBuilder

MARK = "\x1e"
FIRST, SECOND, THIRD = "a" * 40, "b" * 40, "c" * 40


def raw(sha: str, body: str, patch: str) -> str:
    """One commit as `git log` prints it with the reader's format."""
    return f"{MARK}{sha}\x00Author\x002024-01-01T00:00:00+00:00\x00Subject\x00{body}\x00\n{patch}\n"


# Content chosen to look like the start of a commit without being one.
COMMITS = [
    (FIRST, "plain body", "diff --git a/a.py b/a.py\n+x = 1"),
    (
        SECOND,
        # A message can hold the marker, even at the start of a line and even
        # followed by something hash-like. It cannot hold a NUL.
        f"a body\n{MARK} at the start of a line\n{MARK}{'d' * 40} is not a commit",
        f"diff --git a/b.py b/b.py\n+MARK = '{MARK}'\n+{MARK}{'e' * 40}\x00 after a plus\n-old",
    ),
    (THIRD, "", ""),
]
STREAM = "".join(raw(*commit) for commit in COMMITS).encode()


def parsed(blocks: list[bytes]) -> list[tuple[str, str, str]]:
    entries = [_log_entry(record) for record in _records(blocks)]
    return [(entry.sha, entry.body, entry.patch.strip("\n")) for entry in entries]


EXPECTED = [(sha, body, patch) for sha, body, patch in COMMITS]


def test_commits_are_cut_apart_only_where_a_commit_starts() -> None:
    assert parsed([STREAM]) == EXPECTED


def test_the_result_does_not_depend_on_how_the_output_arrives() -> None:
    one_byte_at_a_time = [bytes([byte]) for byte in STREAM]

    assert parsed(one_byte_at_a_time) == EXPECTED
    assert parsed([]) == []
    assert parsed([b""]) == []


@settings(max_examples=300, deadline=None)
@given(st.lists(st.integers(min_value=1, max_value=len(STREAM) - 1), max_size=8))
def test_any_way_of_cutting_the_output_into_blocks_gives_the_same_commits(cuts: list[int]) -> None:
    edges = [0, *sorted(set(cuts)), len(STREAM)]
    blocks = [STREAM[start:end] for start, end in pairwise(edges)]

    assert parsed(blocks) == EXPECTED


def test_a_repository_whose_files_and_messages_hold_the_marker_is_read_correctly(
    repo: RepoBuilder,
) -> None:
    odd = (
        f"MARK = '{MARK}'\nSEPARATOR = '\x1f'\n{MARK}a line of a file that starts with the marker\n"
    )
    subject = f"Add odd \x1f characters {MARK} to a file"
    message = f"{subject}\n\nA body line.\n{MARK}{'f' * 40} is not a commit."
    first = repo.commit({"a.py": "def f():\n    return 1\n", "odd.txt": odd}, message)
    second = repo.commit(
        {"a.py": "def f():\n    return 2\n", "odd.txt": odd + "more\n"}, "Change f"
    )
    git = GitRepo(repo.root)

    entries = list(git.log_patches("HEAD"))

    assert [entry.sha for entry in entries] == [first, second]
    assert entries[0].subject == subject
    assert f"{MARK}{'f' * 40} is not a commit." in entries[0].body
    assert [dict(record.files) for record in read_history(git, "HEAD")] == [
        {"a.py": ("f",), "odd.txt": ()},
        {"a.py": ("f",), "odd.txt": ()},
    ]
