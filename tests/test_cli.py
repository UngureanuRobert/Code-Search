from __future__ import annotations

import pytest
from typer.testing import CliRunner

from codesearch import cli
from codesearch.cli import app
from conftest import RepoBuilder

runner = CliRunner()

MODULE = '''\
import os
from .base import Base as B

LIMIT = 10


class Worker(B):
    """Runs jobs."""

    def run(self, job):
        return os.getpid()
'''


def test_inspect_prints_symbols_imports_and_chunks(repo: RepoBuilder) -> None:
    commit = repo.commit({"pkg/worker.py": MODULE})
    result = runner.invoke(app, ["inspect", str(repo.root), "pkg/worker.py"])

    assert result.exit_code == 0, result.output
    assert f"pkg/worker.py @ {commit[:12]}" in result.output
    assert "language python" in result.output
    assert "Symbols (3)" in result.output
    assert "7-11  class     Worker  |  class Worker(B)" in result.output
    assert "10-11  method    Worker.run  |  def run(self, job)" in result.output
    assert "B <- .base:Base" in result.output
    assert "7-11  definition  Worker" in result.output


def test_inspect_reads_the_requested_revision(repo: RepoBuilder) -> None:
    first = repo.commit({"a.py": "def old():\n    pass\n"})
    repo.commit({"a.py": "def new():\n    pass\n"})

    head = runner.invoke(app, ["inspect", str(repo.root), "a.py"])
    earlier = runner.invoke(app, ["inspect", str(repo.root), "a.py", "--rev", first])

    assert "def new()" in head.output
    assert "def old()" in earlier.output


def test_inspect_honours_the_chunk_budget(repo: RepoBuilder) -> None:
    repo.commit({"pkg/worker.py": MODULE})
    result = runner.invoke(app, ["inspect", str(repo.root), "pkg/worker.py", "--max-weight", "40"])

    assert result.exit_code == 0, result.output
    assert "part        Worker" in result.output
    assert "definition  Worker.run" in result.output


def test_inspect_reports_problems_without_a_traceback(repo: RepoBuilder) -> None:
    repo.commit({"a.py": "x = 1\n"})

    missing_file = runner.invoke(app, ["inspect", str(repo.root), "nope.py"])
    assert missing_file.exit_code == 1
    assert "error: nope.py does not exist at" in missing_file.output

    missing_rev = runner.invoke(app, ["inspect", str(repo.root), "a.py", "--rev", "nope"])
    assert missing_rev.exit_code == 1
    assert "error: unknown revision: 'nope'" in missing_rev.output


def test_stats_summarizes_a_commit(repo: RepoBuilder) -> None:
    commit = repo.commit(
        {
            "pkg/worker.py": MODULE,
            "pkg/broken.py": "def broken(:\n    pass\n",
            "README.md": "# docs\n",
        }
    )
    result = runner.invoke(app, ["stats", str(repo.root)])

    assert result.exit_code == 0, result.output
    assert f"commit   {commit}" in result.output
    assert "files    3 analyzed, 0 without a grammar, 1 with syntax errors" in result.output
    assert "class 1" in result.output
    assert "method 1" in result.output


def test_add_refuses_an_address_that_is_not_https_before_doing_anything() -> None:
    result = runner.invoke(app, ["add", "git@github.com:acme/demo.git"])

    assert result.exit_code == 1
    assert "Only https addresses can be added" in result.output
    assert "Traceback" not in result.output


def test_the_commands_that_manage_repositories_are_listed() -> None:
    result = runner.invoke(app, ["--help"])

    for command in ("add", "update", "remove"):
        assert command in result.output


def test_serve_says_where_to_open_it_and_warns_when_localhost_is_someone_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "_answers_on_ipv6", lambda port: True)

    taken = runner.invoke(app, ["serve", "--port", "8123"])
    monkeypatch.setattr(cli, "_answers_on_ipv6", lambda port: False)
    free = runner.invoke(app, ["serve", "--port", "8123"])

    assert "Open http://127.0.0.1:8123" in taken.output
    assert "another program answers on localhost:8123" in taken.output
    assert "Open http://127.0.0.1:8123" in free.output
    assert "another program" not in free.output
