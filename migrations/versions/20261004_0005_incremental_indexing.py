"""What incremental indexing needs.

Revision ID: 0005
Revises: 0004
"""

from __future__ import annotations

from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # A repository now has one live index that moves from commit to commit,
    # instead of one full copy per commit.
    op.execute("DELETE FROM snapshots a USING snapshots b WHERE a.repo = b.repo AND a.id < b.id")
    op.execute("ALTER TABLE snapshots DROP CONSTRAINT snapshots_repo_commit_sha_key")
    op.execute("ALTER TABLE snapshots ADD CONSTRAINT snapshots_repo_key UNIQUE (repo)")

    # Resolving the graph needs every file's imports and references, including
    # those of files that did not change and are therefore not parsed again.
    # They are stored as written; only the resolved edges are recomputed.
    op.execute("ALTER TABLE symbols ADD COLUMN bases TEXT[] NOT NULL DEFAULT '{}'")
    op.execute(
        """
        CREATE TABLE imports (
            snapshot_id BIGINT NOT NULL REFERENCES snapshots ON DELETE CASCADE,
            path        TEXT NOT NULL,
            module      TEXT NOT NULL,
            name        TEXT,
            alias       TEXT,
            level       INT NOT NULL,
            line        INT NOT NULL,
            scope       TEXT
        )
        """
    )
    op.execute(
        """
        CREATE TABLE refs (
            snapshot_id BIGINT NOT NULL REFERENCES snapshots ON DELETE CASCADE,
            path        TEXT NOT NULL,
            name        TEXT NOT NULL,
            kind        TEXT NOT NULL,
            line        INT NOT NULL,
            scope       TEXT
        )
        """
    )
    for table in ("symbols", "imports", "refs"):
        op.execute(f"CREATE INDEX {table}_by_path ON {table} (snapshot_id, path)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS refs")
    op.execute("DROP TABLE IF EXISTS imports")
    op.execute("ALTER TABLE symbols DROP COLUMN IF EXISTS bases")
    op.execute("ALTER TABLE snapshots DROP CONSTRAINT IF EXISTS snapshots_repo_key")
    op.execute(
        "ALTER TABLE snapshots ADD CONSTRAINT snapshots_repo_commit_sha_key "
        "UNIQUE (repo, commit_sha)"
    )
