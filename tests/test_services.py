"""Tests that talk to the real services from compose.yaml.

They are skipped when the services are not running, so the rest of the suite
works on a machine without Docker. Set CODESEARCH_REQUIRE_SERVICES=1 (as CI
does on Linux) to turn a missing service into a failure instead.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, make_url, text

from codesearch.api import create_app
from codesearch.config import get_settings

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module", autouse=True)
def services() -> None:
    url = make_url(get_settings().database_url)
    try:
        socket.create_connection((url.host or "localhost", url.port or 5432), timeout=2).close()
    except OSError:
        if os.environ.get("CODESEARCH_REQUIRE_SERVICES"):
            raise
        pytest.skip("the services are not running; start them with `docker compose up -d`")


def test_health_reports_every_real_service_as_ok() -> None:
    response = TestClient(create_app()).get("/health")

    assert response.json() == {
        "status": "ok",
        "services": {"postgres": "ok", "qdrant": "ok", "redis": "ok"},
    }
    assert response.status_code == 200


def test_migrations_apply_and_can_be_repeated() -> None:
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(REPO_ROOT / "migrations"))

    command.upgrade(config, "head")
    command.upgrade(config, "head")  # already at head: must be a no-op, not an error

    engine = create_engine(get_settings().database_url)
    try:
        with engine.connect() as connection:
            extensions = connection.execute(text("SELECT extname FROM pg_extension")).scalars()
            assert "pg_trgm" in set(extensions)
    finally:
        engine.dispose()
