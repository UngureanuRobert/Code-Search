from __future__ import annotations

import hashlib
import os
import socket
import subprocess
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import make_url

from codesearch.config import Settings, get_settings


class RepoBuilder:
    """Builds a throwaway git repository, one commit at a time."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._git("init", "--quiet", "--initial-branch=main")
        # Tests must not depend on, or write to, the developer's git configuration.
        self._git("config", "user.name", "Test")
        self._git("config", "user.email", "test@example.invalid")
        self._git("config", "commit.gpgsign", "false")
        self._git("config", "core.autocrlf", "false")

    def commit(self, files: dict[str, str | bytes | None], message: str = "commit") -> str:
        """Write ``files`` (None deletes a path), commit everything, return the commit SHA."""
        for name, content in files.items():
            target = self.root / name
            if content is None:
                target.unlink()
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content.encode() if isinstance(content, str) else content)
        self._git("add", "--all")
        self._git("commit", "--quiet", "--allow-empty", "--message", message)
        return self._git("rev-parse", "HEAD").strip()

    def git(self, *args: str) -> str:
        """Run any other git command in the repository: branches, merges, resets."""
        return self._git(*args)

    def _git(self, *args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(self.root), *args], capture_output=True, text=True, check=True
        )
        return result.stdout


@pytest.fixture
def repo(tmp_path: Path) -> RepoBuilder:
    return RepoBuilder(tmp_path)


class CountingEmbedder:
    """Deterministic vectors, and a record of every text it was asked to embed."""

    dimension = 8

    def __init__(self, name: str) -> None:
        self.name = name
        self.embedded: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return [[byte / 255 for byte in hashlib.sha256(t.encode()).digest()[:8]] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def settings_alone(**values: Any) -> Settings:
    """Settings from the environment and ``values`` only: no .env file is read."""
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


@lru_cache(maxsize=1)
def services_answer() -> bool:
    """Whether PostgreSQL accepts connections, asked once per run.

    Windows takes two seconds to give up on a closed port, which over a hundred
    skipped tests came to minutes of waiting.
    """
    url = make_url(get_settings().database_url)
    try:
        socket.create_connection((url.host or "127.0.0.1", url.port or 5432), timeout=2).close()
    except OSError:
        return False
    return True


def require_services() -> None:
    """Skip a test that needs PostgreSQL and Qdrant when they are not running."""
    if services_answer():
        return
    message = "the services are not running; start them with `docker compose up -d`"
    if os.environ.get("CODESEARCH_REQUIRE_SERVICES"):
        pytest.fail(message)
    pytest.skip(message)
