# syntax=docker/dockerfile:1

# One image for the server and the background worker; compose.yaml starts it
# with a different command for each.

# --- the web page: built here, served by the application as plain files ----------------
FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# --- the application ---------------------------------------------------------------------
FROM python:3.12-slim AS app

# git: repositories are read through the git command line, never a library.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    # Repositories are mounted from the host and belong to another user there.
    # git refuses to read such a directory unless told that it is expected.
    && git config --system --add safe.directory '*'

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /usr/local/bin/uv

# The models are downloaded on first use; a volume at /models keeps them.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/models \
    TOKENIZERS_PARALLELISM=false \
    PATH="/app/.venv/bin:$PATH"

RUN useradd --create-home --uid 1000 app \
    && mkdir /app /models /repos \
    && chown app:app /app /models /repos
USER app
WORKDIR /app

# Dependencies first, the code after: editing the code then rebuilds only the
# last, small layers and not the one that downloads PyTorch.
#
# uv keeps every package it downloads. That copy lives in a cache that is
# mounted for the build and is not part of the image; left in a layer it was
# 1.3 GB, almost as much again as the packages themselves.
COPY --chown=app:app pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/home/app/.cache/uv,uid=1000,gid=1000 \
    uv sync --locked --no-dev --no-install-project
COPY --chown=app:app README.md alembic.ini ./
COPY --chown=app:app migrations ./migrations
COPY --chown=app:app src ./src
RUN --mount=type=cache,target=/home/app/.cache/uv,uid=1000,gid=1000 \
    uv sync --locked --no-dev
COPY --chown=app:app --from=web /web/dist ./web/dist

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["codesearch", "serve", "--host", "0.0.0.0"]
