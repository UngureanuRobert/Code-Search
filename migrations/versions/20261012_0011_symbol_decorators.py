"""The decorators of a definition

Revision ID: 0011
Revises: 0010
"""

from __future__ import annotations

from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # `self.cookies.extract(...)` leads to `Cookies.extract` when `cookies` is
    # a property declared to return a `Cookies`. Whether a method is a property
    # is in its decorators, and the graph is worked out from what is stored
    # here, not from the files. Without this column it could not tell a
    # property from a method, whose name read without calling it holds the
    # method and not what the method returns. Empty for definitions stored
    # before: the index is rebuilt on its next update (migration 0010).
    op.execute("ALTER TABLE symbols ADD COLUMN decorators TEXT[] NOT NULL DEFAULT '{}'")


def downgrade() -> None:
    op.execute("ALTER TABLE symbols DROP COLUMN IF EXISTS decorators")
