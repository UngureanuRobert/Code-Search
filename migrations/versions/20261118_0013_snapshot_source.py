"""Where each indexed repository was read from

Revision ID: 0013
Revises: 0012
"""

from __future__ import annotations

from alembic import op

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # The web page updates a repository, reads its history and removes it
    # without being told where its clone is. A repository indexed before this
    # has none recorded: it is looked for under the repositories directory,
    # where every clone made by the page is, until its next update records it.
    op.execute("ALTER TABLE snapshots ADD COLUMN source_path TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE snapshots DROP COLUMN IF EXISTS source_path")
