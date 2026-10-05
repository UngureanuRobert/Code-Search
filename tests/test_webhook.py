from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from codesearch.api import create_app
from codesearch.config import get_settings

SECRET = "s3cret-for-tests"
COMMIT = "a" * 40


@pytest.fixture
def queued(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[str, str, str]]]:
    """Configure the webhook, register one repository, and collect what gets queued."""
    (tmp_path / "httpx").mkdir()
    monkeypatch.setenv("CODESEARCH_GITHUB_WEBHOOK_SECRET", SECRET)
    monkeypatch.setenv("CODESEARCH_REPOS_DIR", str(tmp_path))
    get_settings.cache_clear()
    jobs: list[tuple[str, str, str]] = []
    yield jobs
    get_settings.cache_clear()


def push(name: str = "httpx", ref: str = "refs/heads/main", after: str = COMMIT) -> dict[str, Any]:
    return {"ref": ref, "after": after, "repository": {"name": name, "default_branch": "main"}}


def post(
    jobs: list[tuple[str, str, str]],
    payload: dict[str, Any],
    event: str = "push",
    secret: str | None = SECRET,
    tamper: bool = False,
) -> Any:
    def enqueue(name: str, commit: str, branch: str) -> str:
        jobs.append((name, commit, branch))
        return "job-1"

    body = json.dumps(payload).encode()
    headers = {"X-GitHub-Event": event, "Content-Type": "application/json"}
    if secret is not None:
        digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        headers["X-Hub-Signature-256"] = f"sha256={digest}"
    if tamper:
        body = body.replace(b"httpx", b"other")
    return TestClient(create_app(enqueue=enqueue)).post(
        "/webhooks/github", content=body, headers=headers
    )


def test_a_signed_push_to_the_default_branch_queues_an_index_job(
    queued: list[tuple[str, str, str]],
) -> None:
    response = post(queued, push())

    assert response.status_code == 202
    assert response.json() == {"status": "queued", "detail": "job-1"}
    assert queued == [("httpx", COMMIT, "main")]


@pytest.mark.parametrize("secret", [None, "wrong-secret"])
def test_a_missing_or_wrong_signature_is_rejected(
    queued: list[tuple[str, str, str]], secret: str | None
) -> None:
    response = post(queued, push(), secret=secret)

    assert response.status_code == 401
    assert queued == []


def test_a_body_changed_after_signing_is_rejected(queued: list[tuple[str, str, str]]) -> None:
    assert post(queued, push(), tamper=True).status_code == 401
    assert queued == []


def test_without_a_configured_secret_nothing_is_accepted(
    queued: list[tuple[str, str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CODESEARCH_GITHUB_WEBHOOK_SECRET")
    get_settings.cache_clear()

    assert post(queued, push()).status_code == 503
    assert queued == []


def test_ping_is_answered_and_other_events_are_ignored(queued: list[tuple[str, str, str]]) -> None:
    assert post(queued, {"zen": "Keep it simple."}, event="ping").json()["status"] == "pong"
    assert post(queued, push(), event="issues").json()["status"] == "ignored"
    assert queued == []


def test_pushes_that_should_not_trigger_indexing_are_ignored(
    queued: list[tuple[str, str, str]],
) -> None:
    other_branch = post(queued, push(ref="refs/heads/feature"))
    deleted_branch = post(queued, push(after="0" * 40))

    assert other_branch.json() == {"status": "ignored", "detail": "not the default branch"}
    assert deleted_branch.json()["status"] == "ignored"
    assert queued == []


@pytest.mark.parametrize("name", ["unknown-repo", "..", "../httpx", "httpx/../../etc"])
def test_only_repositories_set_up_beforehand_are_accepted(
    queued: list[tuple[str, str, str]], name: str
) -> None:
    assert post(queued, push(name=name)).status_code == 404
    assert queued == []


def test_a_payload_that_is_not_a_push_is_a_bad_request(queued: list[tuple[str, str, str]]) -> None:
    assert post(queued, {"unexpected": True}).status_code == 400
    assert queued == []


def test_an_empty_secret_is_no_secret(
    queued: list[tuple[str, str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # An empty variable is what a container gets when a setting is passed on but
    # never set. A signature made with the empty key is one anybody can compute.
    monkeypatch.setenv("CODESEARCH_GITHUB_WEBHOOK_SECRET", "")
    get_settings.cache_clear()

    response = post(queued, push(), secret="")

    assert response.status_code == 503
    assert queued == []


@pytest.mark.parametrize("branch", ["-rf", "a..b", "", "with space"])
def test_a_branch_name_that_is_not_one_is_refused(
    queued: list[tuple[str, str, str]], branch: str
) -> None:
    payload = push(ref=f"refs/heads/{branch}")
    payload["repository"]["default_branch"] = branch

    assert post(queued, payload).status_code == 400
    assert queued == []
