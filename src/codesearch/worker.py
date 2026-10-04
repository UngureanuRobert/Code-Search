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
def index_commit(repo_name: str, commit: str) -> dict[str, Any]:
    """Fetch a repository's new commits and bring its index to ``commit``."""
    settings = get_settings()
    path = settings.repos_dir / repo_name
    GitRepo(path).fetch()
    report = index_repository(
        path,
        commit,
        repo_name,
        embedder=_embedder(settings.embedding_model),
        engine=store.get_engine(),
        qdrant=QdrantClient(url=settings.qdrant_url),
        collection=settings.qdrant_collection,
    )
    return dataclasses.asdict(report)
