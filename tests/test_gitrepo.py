from __future__ import annotations

import os
from pathlib import Path

import pytest

from codesearch.gitrepo import GitError, GitRepo
from conftest import RepoBuilder


def test_resolve_accepts_branches_short_shas_and_head(repo: RepoBuilder) -> None:
    first = repo.commit({"a.py": "x = 1\n"})
    second = repo.commit({"a.py": "x = 2\n"})
    git = GitRepo(repo.root)

    assert git.resolve() == second
    assert git.resolve("main") == second
    assert git.resolve("HEAD~1") == first
    assert git.resolve(first[:10]) == first


def test_unknown_and_malicious_revisions_are_rejected(repo: RepoBuilder) -> None:
    repo.commit({"a.py": "x = 1\n"})
    git = GitRepo(repo.root)

    with pytest.raises(GitError, match="unknown revision"):
        git.resolve("no-such-branch")
    with pytest.raises(GitError, match="invalid revision"):
        git.resolve("--output=/tmp/owned")


def test_a_directory_that_is_not_a_repository_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(GitError, match="rev-parse failed"):
        GitRepo(tmp_path)
    with pytest.raises(GitError, match="not a directory"):
        GitRepo(tmp_path / "missing")


def test_list_files_returns_regular_files_sorted_by_path(repo: RepoBuilder) -> None:
    commit = repo.commit(
        {
            "pkg/b.py": "b = 1\n",
            "pkg/a.py": "a = 1\n",
            "docs/read me.md": "# hi\n",
            "ünï/çödé.py": "u = 1\n",
            "empty.py": "",
        }
    )
    entries = GitRepo(repo.root).list_files(commit)

    assert [entry.path for entry in entries] == [
        "docs/read me.md",
        "empty.py",
        "pkg/a.py",
        "pkg/b.py",
        "ünï/çödé.py",
    ]
    sizes = {entry.path: entry.size for entry in entries}
    assert sizes["empty.py"] == 0
    assert sizes["pkg/a.py"] == len("a = 1\n")


def test_list_files_reads_the_commit_not_the_working_tree(repo: RepoBuilder) -> None:
    first = repo.commit({"kept.py": "1\n", "removed.py": "2\n"})
    second = repo.commit({"removed.py": None, "added.py": "3\n"})
    (repo.root / "uncommitted.py").write_text("4\n")
    git = GitRepo(repo.root)

    assert [e.path for e in git.list_files(first)] == ["kept.py", "removed.py"]
    assert [e.path for e in git.list_files(second)] == ["added.py", "kept.py"]


def test_identical_content_shares_one_blob_sha(repo: RepoBuilder) -> None:
    first = repo.commit({"original.py": "same\n", "other.py": "different\n"})
    second = repo.commit({"original.py": None, "moved/renamed.py": "same\n"})
    git = GitRepo(repo.root)

    before = {entry.path: entry.blob_sha for entry in git.list_files(first)}
    after = {entry.path: entry.blob_sha for entry in git.list_files(second)}
    # This is what makes indexing incremental: a moved file is already known.
    assert after["moved/renamed.py"] == before["original.py"]
    assert before["original.py"] != before["other.py"]


@pytest.mark.skipif(os.name == "nt", reason="creating symlinks needs extra privileges on Windows")
def test_symlinks_are_not_listed(repo: RepoBuilder) -> None:
    repo.commit({"real.py": "x = 1\n"})
    (repo.root / "link.py").symlink_to("real.py")
    commit = repo.commit({})

    assert [e.path for e in GitRepo(repo.root).list_files(commit)] == ["real.py"]


def test_blobs_are_read_byte_for_byte(repo: RepoBuilder) -> None:
    contents = {
        "crlf.py": b"a = 1\r\nb = 2\r\n",
        "binary.bin": bytes(range(256)) * 4,
        "empty.py": b"",
        "no_newline.py": b"x = 1",
        "large.py": b"# filler\n" * 50_000,
    }
    commit = repo.commit(dict(contents))
    git = GitRepo(repo.root)

    with git.blobs() as blobs:
        for entry in git.list_files(commit):
            assert blobs.read(entry.blob_sha) == contents[entry.path]
            assert entry.size == len(contents[entry.path])


def test_blob_reader_rejects_bad_ids_and_missing_objects(repo: RepoBuilder) -> None:
    commit = repo.commit({"a.py": "x = 1\n"})
    git = GitRepo(repo.root)

    with git.blobs() as blobs:
        with pytest.raises(GitError, match="not an object id"):
            blobs.read("HEAD\nHEAD")
        with pytest.raises(GitError, match="object not found"):
            blobs.read("0" * 40)
        with pytest.raises(GitError, match="not a blob"):
            blobs.read(commit)
        # The reader is still usable after each failure.
        entry = git.list_files(commit)[0]
        assert blobs.read(entry.blob_sha) == b"x = 1\n"

    with pytest.raises(GitError, match="closed"):
        blobs.read(entry.blob_sha)
