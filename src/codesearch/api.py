"""HTTP API."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from fastapi import FastAPI, Response, status
from pydantic import BaseModel

from codesearch import __version__
from codesearch.config import get_settings
from codesearch.health import Check, run_checks, service_checks


class HealthReport(BaseModel):
    status: Literal["ok", "degraded"]
    services: dict[str, Literal["ok", "unavailable"]]


def create_app(checks: Mapping[str, Check] | None = None) -> FastAPI:
    """Build the application.

    ``checks`` replaces the real service checks; tests pass fakes so they can
    run without Postgres, Qdrant or Redis.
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

    return app


app = create_app()
