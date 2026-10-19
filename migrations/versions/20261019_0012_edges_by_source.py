"""Find the edges of a graph by where they start

Revision ID: 0012
Revises: 0011
"""

from __future__ import annotations

from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # Impact analysis follows edges backwards, from what is used to what uses
    # it, and `edges_by_target` serves that. An answer about what a function
    # calls follows them forwards, from one definition. Without this index that
    # lookup went through every edge of the snapshot, which on a repository the
    # size of Django is a hundred thousand rows for each question.
    op.execute("CREATE INDEX edges_by_source ON edges (snapshot_id, source_path, source_qualname)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS edges_by_source")
