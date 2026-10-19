"""Background jobs. Indexing runs here, never in the web process.

Start a worker with::

    celery -A codesearch.worker worker --loglevel=info --pool=solo

``--pool=solo`` runs one job at a time in the worker process itself. It is
what works on Windows, and one job at a time is right for a job that uses
every CPU core for embedding anyway.
"""

from __future__ import annotations

import dataclasses
from functools import lru_cache
from typing import Any

from celery import Celery, Task
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from sqlalchemy.exc import OperationalError

from codesearch import store
from codesearch.config import get_settings
from codesearch.gitrepo import GitError, GitRepo
from codesearch.history import update_history
from codesearch.indexer import index_repository
from codesearch.models import Embedder, LocalEmbedder

# Longer than any indexing job is expected to take. Redis hands a job that was taken
# but not acknowledged to another worker once this has passed: with a shorter time, a
# large repository indexed on a CPU (hours) would be started a second time while the
# first run was still at work.
_VISIBILITY_TIMEOUT_SECONDS = 24 * 3600
# What goes away by itself: the network to the remote, the database or Qdrant
# restarting. Such a failure is retried with growing pauses instead of losing the push.
_PASSING = (OperationalError, ResponseHandlingException, ConnectionError, TimeoutError)
_RETRIES = 6

celery = Celery("codesearch", broker=get_settings().redis_url)
celery.conf.update(
    task_serializer="json",
    accept_content=["json"],
    # Acknowledge a job only when it has finished. If the worker dies half way,
    # the job is delivered again. That is safe here because indexing a commit
    # twice leaves the same index: it is a function of the commit's content.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    broker_transport_options={"visibility_timeout": _VISIBILITY_TIMEOUT_SECONDS},
)


@lru_cache
def _embedder(model: str) -> Embedder:
    return LocalEmbedder(model)  # loaded once per worker process, not once per job


@celery.task(
    name="codesearch.index_commit",
    bind=True,
    autoretry_for=_PASSING,
    max_retries=_RETRIES,
    retry_backoff=30,  # waits of up to 30 s, then up to 1, 2, 4, 8 and 16 minutes
    retry_backoff_max=3600,
    retry_jitter=True,
)
def index_commit(
    self: Task, repo_name: str, commit: str, branch: str | None = None
) -> dict[str, Any]:
    """Fetch a repository's new commits and bring its index and its history up to date.

    With ``branch``, what gets indexed is where that branch is on the remote
    now, not ``commit``. Messages about pushes can arrive late, twice or out of
    order; the branch has one tip, and every one of those messages leads to it.
    Without ``branch`` the commit itself is indexed.

    A failure that goes away by itself (the remote, the database or Qdrant out
    of reach for a while) is tried again later; anything else fails the job.
    """
    settings = get_settings()
    path = settings.repos_dir / repo_name
    git = GitRepo(path)
    try:
        git.fetch()
    except GitError as error:
        # Nearly always the network or the remote host; the next try may get through.
        raise self.retry(exc=error) from error
    target = commit if branch is None else git.resolve(f"refs/remotes/origin/{branch}")
    embedder = _embedder(settings.embedding_model)
    qdrant = QdrantClient(url=settings.qdrant_url)
    try:
        # Jobs for one repository are done one after the other: a second job waits
        # for the first instead of working on the same rows and points.
        report = index_repository(
            path,
            target,
            repo_name,
            embedder=embedder,
            engine=store.get_engine(),
            qdrant=qdrant,
            collection=settings.qdrant_collection,
            wait_for_lock=True,
        )
        # The same push that changes the code adds to the history. A failure to
        # reach GitHub is reported in the result and does not fail the job.
        token = settings.github_token
        history = update_history(
            path,
            target,
            repo_name,
            embedder=embedder,
            engine=store.get_engine(),
            qdrant=qdrant,
            collection=settings.qdrant_history_collection,
            token=token.get_secret_value() if token else None,
            wait_for_lock=True,
        )
    finally:
        qdrant.close()
    return {
        **dataclasses.asdict(report),
        "requested": commit,
        "history": dataclasses.asdict(history),
    }
