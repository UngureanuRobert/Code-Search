"""What the attributes of a class hold

Revision ID: 0009
Revises: 0008
"""

from __future__ import annotations

from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # `response.headers.get(...)` can only be followed to `Headers.get` by
    # knowing that the `headers` of a `Response` holds a `Headers`. The class
    # says so where it assigns the attribute, in a file other than the one
    # that makes the call, so it is stored with the file that says it and read
    # with the rest of the graph. `holds` is written like `refs.receiver`.
    # Empty for files analyzed before this table existed: run
    # `codesearch index --full` once.
    op.execute(
        """
        CREATE TABLE attributes (
            snapshot_id BIGINT NOT NULL REFERENCES snapshots ON DELETE CASCADE,
            path        TEXT NOT NULL,
            owner       TEXT NOT NULL,
            name        TEXT NOT NULL,
            holds       TEXT NOT NULL
        )
        """
    )
    op.execute("CREATE INDEX attributes_by_path ON attributes (snapshot_id, path)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS attributes")
