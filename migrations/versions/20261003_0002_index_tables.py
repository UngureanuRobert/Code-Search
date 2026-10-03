"""Tables for indexed snapshots.

Revision ID: 0002
Revises: 0001
"""

from __future__ import annotations

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # A snapshot is one repository at one commit. Everything else hangs off it,
    # so re-indexing a commit is one DELETE that cascades.
    op.execute(
        """
        CREATE TABLE snapshots (
            id              BIGSERIAL PRIMARY KEY,
            repo            TEXT NOT NULL,
            commit_sha      TEXT NOT NULL,
            embedding_model TEXT NOT NULL,
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (repo, commit_sha)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE files (
            snapshot_id BIGINT NOT NULL REFERENCES snapshots ON DELETE CASCADE,
            path        TEXT NOT NULL,
            blob_sha    TEXT NOT NULL,
            language    TEXT NOT NULL,
            PRIMARY KEY (snapshot_id, path)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE symbols (
            id          BIGSERIAL PRIMARY KEY,
            snapshot_id BIGINT NOT NULL REFERENCES snapshots ON DELETE CASCADE,
            path        TEXT NOT NULL,
            name        TEXT NOT NULL,
            qualname    TEXT NOT NULL,
            fullname    TEXT NOT NULL,
            kind        TEXT NOT NULL,
            start_line  INT NOT NULL,
            end_line    INT NOT NULL,
            signature   TEXT NOT NULL,
            docstring   TEXT
        )
        """
    )
    op.execute("CREATE INDEX symbols_by_name ON symbols (snapshot_id, lower(name))")
    # The trigram index is what makes `name % 'DigestAuht'` (a typo) fast.
    op.execute("CREATE INDEX symbols_name_trgm ON symbols USING gin (name gin_trgm_ops)")
    op.execute(
        """
        CREATE TABLE chunks (
            id          UUID PRIMARY KEY,
            snapshot_id BIGINT NOT NULL REFERENCES snapshots ON DELETE CASCADE,
            path        TEXT NOT NULL,
            start_line  INT NOT NULL,
            end_line    INT NOT NULL,
            kind        TEXT NOT NULL,
            symbol      TEXT,
            text        TEXT NOT NULL
        )
        """
    )
    op.execute("CREATE INDEX chunks_by_location ON chunks (snapshot_id, path, start_line)")


def downgrade() -> None:
    for table in ("chunks", "symbols", "files", "snapshots"):
        op.execute(f"DROP TABLE IF EXISTS {table}")
