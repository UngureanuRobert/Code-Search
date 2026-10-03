from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from codesearch.api import create_app
from codesearch.config import Settings


def ok() -> None:
    return None


def down() -> None:
    raise ConnectionError("connection to db.internal:5432 refused, password=hunter2")


def test_health_is_ok_when_every_service_answers() -> None:
    client = TestClient(create_app({"postgres": ok, "qdrant": ok, "redis": ok}))
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "services": {"postgres": "ok", "qdrant": "ok", "redis": "ok"},
    }


def test_health_is_503_and_names_the_service_that_is_down() -> None:
    client = TestClient(create_app({"postgres": ok, "qdrant": down, "redis": ok}))
    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "services": {"postgres": "ok", "qdrant": "unavailable", "redis": "ok"},
    }


def test_health_does_not_leak_error_details() -> None:
    client = TestClient(create_app({"postgres": down}))
    body = client.get("/health").text

    assert "hunter2" not in body
    assert "db.internal" not in body


@pytest.fixture
def clean_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run from an empty directory, so no .env file or variable supplies a value."""
    monkeypatch.chdir(tmp_path)
    for name in ("DATABASE_URL", "QDRANT_URL", "REDIS_URL"):
        monkeypatch.delenv(f"CODESEARCH_{name}", raising=False)


@pytest.mark.usefixtures("clean_environment")
def test_settings_default_to_the_compose_services() -> None:
    settings = Settings()

    assert settings.database_url.endswith("@127.0.0.1:5432/codesearch")
    assert settings.qdrant_url == "http://127.0.0.1:6333"
    assert settings.redis_url == "redis://127.0.0.1:6379/0"


@pytest.mark.usefixtures("clean_environment")
def test_settings_can_be_overridden_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODESEARCH_QDRANT_URL", "http://qdrant.example:6333")

    assert Settings().qdrant_url == "http://qdrant.example:6333"
