"""Checks that the services the application depends on are reachable."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping

import redis
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, text

from codesearch.config import Settings

logger = logging.getLogger(__name__)

# A check returns normally when its service answers and raises otherwise.
Check = Callable[[], None]

_TIMEOUT_SECONDS = 2


def service_checks(settings: Settings) -> dict[str, Check]:
    """One check per service, each making a real round trip to it."""

    def postgres() -> None:
        engine = create_engine(
            settings.database_url, connect_args={"connect_timeout": _TIMEOUT_SECONDS}
        )
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
        finally:
            engine.dispose()

    def qdrant() -> None:
        client = QdrantClient(url=settings.qdrant_url, timeout=_TIMEOUT_SECONDS)
        try:
            client.get_collections()
        finally:
            client.close()

    def redis_() -> None:
        client = redis.Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=_TIMEOUT_SECONDS,
            socket_timeout=_TIMEOUT_SECONDS,
        )
        try:
            client.ping()
        finally:
            client.close()

    return {"postgres": postgres, "qdrant": qdrant, "redis": redis_}


def run_checks(checks: Mapping[str, Check]) -> dict[str, bool]:
    """Run every check and report which services answered.

    The reason for a failure goes to the log, not into the result: connection
    errors can carry host names and credentials that a health endpoint must
    not hand to whoever calls it.
    """
    results: dict[str, bool] = {}
    for name, check in checks.items():
        try:
            check()
        except Exception:
            logger.warning("health check failed for %s", name, exc_info=True)
            results[name] = False
        else:
            results[name] = True
    return results
