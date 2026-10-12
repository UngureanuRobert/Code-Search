"""Application settings, read from the environment and from a local ``.env`` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Where the services live.

    Every field can be overridden by an environment variable with the
    ``CODESEARCH_`` prefix, for example ``CODESEARCH_DATABASE_URL``. The defaults
    match ``compose.yaml``, so a fresh checkout works without any configuration.

    The defaults say ``127.0.0.1`` rather than ``localhost`` on purpose.
    ``localhost`` can resolve to the IPv6 address first, while forwarded ports
    usually listen on IPv4 only; each connection then waits for a timeout
    before falling back, which showed up here as 5 to 20 seconds per connect.
    """

    model_config = SettingsConfigDict(env_prefix="CODESEARCH_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://codesearch:codesearch@127.0.0.1:5432/codesearch"
    qdrant_url: str = "http://127.0.0.1:6333"
    redis_url: str = "redis://127.0.0.1:6379/0"

    qdrant_collection: str = "chunks"
    # Commits are kept apart from code: a keyword's rarity is counted per
    # collection, and commit messages must not change how code is ranked.
    qdrant_history_collection: str = "history"
    embedding_model: str = "Alibaba-NLP/gte-modernbert-base"
    reranker_model: str = "Alibaba-NLP/gte-reranker-modernbert-base"
    # Where the two models run. "auto" takes an NVIDIA GPU when PyTorch can use
    # one and the CPU otherwise; "cuda" insists on the GPU and fails without it.
    device: Literal["auto", "cpu", "cuda"] = "auto"

    # Clones of the indexed repositories, one directory per repository name.
    repos_dir: Path = Path("repos")
    # Shared secret for GitHub webhooks. Unset means webhooks are refused.
    github_webhook_secret: SecretStr | None = None
    # Optional. Public issues and pull requests are readable without a token,
    # at 60 requests an hour; a token raises that to 5,000.
    github_token: SecretStr | None = None

    # The built web page (`npm run build` in web/). Served from / when it exists.
    web_dir: Path = Path("web/dist")

    # Who writes the answers: Claude through Anthropic's paid API, or a model
    # served by Ollama, which is free and runs wherever Ollama does.
    answer_provider: Literal["anthropic", "ollama"] = "anthropic"
    answer_model: str = "claude-opus-5-5"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5-coder:3b"
    # Read under its usual name, without the prefix: it is the variable the
    # Anthropic SDK itself looks for. SecretStr keeps it out of logs and reprs.
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")


@lru_cache
def get_settings() -> Settings:
    return Settings()
