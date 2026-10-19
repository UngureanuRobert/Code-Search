"""How the background job copes with failures, without the services: nothing is indexed here."""

from __future__ import annotations

import pytest
from sqlalchemy.exc import OperationalError

from codesearch import worker
from codesearch.gitrepo import GitError, GitRepo
from conftest import RepoBuilder, settings_alone


def test_a_long_job_is_not_given_to_a_second_worker_while_the_first_is_at_it() -> None:
    # Redis gives a job that was taken but not acknowledged to another worker after
    # this long; indexing a large repository on a CPU takes hours.
    assert worker.celery.conf.broker_transport_options["visibility_timeout"] >= 12 * 3600
    assert worker.celery.conf.task_acks_late  # and a worker that died does not lose it


def test_a_failure_that_passes_by_itself_is_tried_again() -> None:
    task = worker.index_commit
    assert set(task.autoretry_for) >= {OperationalError, ConnectionError, TimeoutError}
    assert task.max_retries >= 5
    assert task.retry_backoff  # with growing pauses, not at once


def test_a_push_whose_commits_cannot_be_fetched_yet_is_tried_again(
    repo: RepoBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo.commit({"a.py": "x = 1\n"})
    settings = settings_alone(repos_dir=repo.root.parent)
    monkeypatch.setattr(worker, "get_settings", lambda: settings)
    fetched: list[None] = []

    def unreachable(self: GitRepo) -> None:
        fetched.append(None)
        raise GitError("git fetch failed: could not resolve host github.com")

    monkeypatch.setattr(GitRepo, "fetch", unreachable)

    # Run here and now, the retries are made at once instead of after their pauses.
    result = worker.index_commit.apply(args=(repo.root.name, "a" * 40, "main"))

    assert len(fetched) == 1 + worker.index_commit.max_retries
    assert result.failed()
    assert isinstance(result.result, GitError)
