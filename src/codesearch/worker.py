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

from celery import Celery
from qdrant_client import QdrantClient

from codesearch import store
from codesearch.config import get_settings
from codesearch.gitrepo import GitRepo
from codesearch.history import update_history
from codesearch.indexer import index_repository
from codesearch.models import Embedder, LocalEmbedder

celery = Celery("codesearch", broker=get_settings().redis_url)
celery.conf.update(
    task_serializer="json",
    accept_content=["json"],
    # Acknowledge a job only when it has finished. If the worker dies half way,
    # the job is delivered again. That is safe here because indexing a commit
    # twice leaves the same index: it is a function of the commit's content.
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)


@lru_cache
def _embedder(model: str) -> Embedder:
    return LocalEmbedder(model)  # loaded once per worker process, not once per job


@celery.task(name="codesearch.index_commit")
def index_commit(repo_name: str, commit: str, branch: str | None = None) -> dict[str, Any]:
    """Fetch a repository's new commits and bring its index and its history up to date.

    With ``branch``, what gets indexed is where that branch is on the remote
    now, not ``commit``. Messages about pushes can arrive late, twice or out of
    order; the branch has one tip, and every one of those messages leads to it.
    Without ``branch`` the commit itself is indexed.
    """
    settings = get_settings()
    path = settings.repos_dir / repo_name
    git = GitRepo(path)
    git.fetch()
    target = commit if branch is None else git.resolve(f"refs/remotes/origin/{branch}")
    embedder = _embedder(settings.embedding_model)
    qdrant = QdrantClient(url=settings.qdrant_url)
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
    return {
        **dataclasses.asdict(report),
        "requested": commit,
        "history": dataclasses.asdict(history),
    }
