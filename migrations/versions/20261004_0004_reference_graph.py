"""Reference graph edges.

Revision ID: 0004
Revises: 0003
"""

from __future__ import annotations

from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # One row per resolved use of a definition. `confidence` says how the
    # target was found (local, import, self, inherited, name), so a reader of
    # an impact analysis can tell a certain dependency from a guess.
    op.execute(
        """
        CREATE TABLE edges (
            snapshot_id     BIGINT NOT NULL REFERENCES snapshots ON DELETE CASCADE,
            source_path     TEXT NOT NULL,
            source_qualname TEXT NOT NULL,
            target_path     TEXT NOT NULL,
            target_qualname TEXT NOT NULL,
            kind            TEXT NOT NULL,
            confidence      TEXT NOT NULL,
            line            INT NOT NULL
        )
        """
    )
    op.execute("CREATE INDEX edges_by_target ON edges (snapshot_id, target_path, target_qualname)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS edges")
