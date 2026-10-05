"""Make an interrupted index update visible, so that the next run repairs it.

Revision ID: 0007
Revises: 0006
"""

from __future__ import annotations

from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # PostgreSQL and Qdrant cannot be written in one transaction. A file is
    # therefore 'pending' from the moment its search points are about to be
    # touched until they have been written, and only 'ready' files count as
    # indexed. A run that dies in between leaves 'pending' rows behind, and
    # the next run does those files again whatever commit it is asked for.
    op.execute("ALTER TABLE files ADD COLUMN state TEXT NOT NULL DEFAULT 'ready'")
    op.execute("ALTER TABLE files ADD CONSTRAINT files_state CHECK (state IN ('ready', 'pending'))")
    # The commit an update is moving the index to; NULL when no update is under way.
    # `commit_sha` only changes once an update has finished.
    op.execute("ALTER TABLE snapshots ADD COLUMN updating_to TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE snapshots DROP COLUMN updating_to")
    op.execute("ALTER TABLE files DROP CONSTRAINT files_state")
    op.execute("ALTER TABLE files DROP COLUMN state")
