"""What the variable of a call holds

Revision ID: 0008
Revises: 0007
"""

from __future__ import annotations

from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # For a call on a variable, what the code around it says the variable
    # holds: `Request()` for an annotation, `httpx.Client()` for the call that
    # made it. Written as it appears in the file, like the reference itself,
    # and resolved with the rest of the graph. NULL where nothing says, and
    # for every reference stored before this column existed: run
    # `codesearch index --full` once to fill it in.
    op.execute("ALTER TABLE refs ADD COLUMN receiver TEXT")


def downgrade() -> None:
    op.execute("ALTER TABLE refs DROP COLUMN receiver")
