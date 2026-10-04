"""HTTP API."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Callable, Mapping
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response, status
from pydantic import BaseModel

from codesearch import __version__
from codesearch.config import get_settings
from codesearch.health import Check, run_checks, service_checks

# Queues the indexing of (repository name, commit) and returns the job's id.
Enqueue = Callable[[str, str], str]

_REPO_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_COMMIT = re.compile(r"[0-9a-f]{40}")


class HealthReport(BaseModel):
    status: Literal["ok", "degraded"]
    services: dict[str, Literal["ok", "unavailable"]]


class WebhookResult(BaseModel):
    status: Literal["queued", "ignored", "pong"]
    detail: str | None = None


def _enqueue_with_celery(repo_name: str, commit: str) -> str:
    # Imported on first use: the web process should not connect to the queue
    # at import time, and most requests never need it.
    from codesearch.worker import index_commit

    return str(index_commit.delay(repo_name, commit).id)


def create_app(
    checks: Mapping[str, Check] | None = None, enqueue: Enqueue | None = None
) -> FastAPI:
    """Build the application.

    ``checks`` replaces the real service checks and ``enqueue`` the real job
    queue; tests pass fakes so they can run without any service.
    """
    app = FastAPI(title="codesearch", version=__version__)

    @app.get("/health")
    def health(response: Response) -> HealthReport:
        """Report whether every service the application depends on is reachable."""
        active = service_checks(get_settings()) if checks is None else checks
        results = run_checks(active)
        healthy = all(results.values())
        if not healthy:
            # 503 lets load balancers and orchestrators act on it without parsing the body.
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthReport(
            status="ok" if healthy else "degraded",
            services={name: "ok" if ok else "unavailable" for name, ok in results.items()},
        )

    @app.post("/webhooks/github", status_code=status.HTTP_202_ACCEPTED)
    async def github_webhook(request: Request) -> WebhookResult:
        """Queue a re-index when GitHub reports a push to a repository's default branch.

        The request must carry GitHub's HMAC signature of the body, made with
        the shared secret. Without it anyone who can reach this URL could make
        the server fetch and index on demand.
        """
        settings = get_settings()
        secret = settings.github_webhook_secret
        if secret is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "webhooks are not configured")
        body = await request.body()
        expected = hmac.new(secret.get_secret_value().encode(), body, hashlib.sha256).hexdigest()
        received = request.headers.get("X-Hub-Signature-256", "")
        # compare_digest takes the same time whether the first or the last
        # character differs, so the signature cannot be guessed byte by byte.
        if not hmac.compare_digest(received, f"sha256={expected}"):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid signature")

        event = request.headers.get("X-GitHub-Event", "")
        if event == "ping":
            return WebhookResult(status="pong")
        if event != "push":
            return WebhookResult(status="ignored", detail=f"event {event!r} is not handled")
        try:
            payload = json.loads(body)
            name = str(payload["repository"]["name"])
            default_ref = f"refs/heads/{payload['repository']['default_branch']}"
            ref, commit = str(payload["ref"]), str(payload["after"])
        except (ValueError, KeyError, TypeError):
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "not a push payload") from None

        if ref != default_ref:
            return WebhookResult(status="ignored", detail="not the default branch")
        if not _COMMIT.fullmatch(commit) or set(commit) == {"0"}:
            return WebhookResult(status="ignored", detail="no commit to index")
        # The name becomes a directory under repos_dir, so it must be a plain
        # name. Only repositories that were set up beforehand are accepted.
        if not _REPO_NAME.fullmatch(name) or not (settings.repos_dir / name).is_dir():
            raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown repository")

        job = (enqueue or _enqueue_with_celery)(name, commit)
        return WebhookResult(status="queued", detail=job)

    return app


app = create_app()
