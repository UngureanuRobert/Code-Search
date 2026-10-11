"""Which version of the analyzer an index was built by

Revision ID: 0010
Revises: 0009
"""

from __future__ import annotations

from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # What is stored for a file (its definitions, the calls it makes and what
    # the variables they are made on hold) is read back for every file that did
    # not change. When the analyzer changes what it writes there, rows written
    # by the older one would be read with the newer one's meaning. So the index
    # records which analyzer wrote it, and an update by another one rebuilds
    # it. 0 for an index that exists already: it is rebuilt on its next update.
    op.execute("ALTER TABLE snapshots ADD COLUMN analyzer INTEGER NOT NULL DEFAULT 0")


def downgrade() -> None:
    op.execute("ALTER TABLE snapshots DROP COLUMN IF EXISTS analyzer")
