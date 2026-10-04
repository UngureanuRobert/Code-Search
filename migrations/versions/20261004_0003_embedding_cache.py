"""Cache of embeddings by content.

Revision ID: 0003
Revises: 0002
"""

from __future__ import annotations

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # Embedding is by far the slowest step of indexing. The key is the hash of
    # the exact text that was embedded, so a chunk that did not change is never
    # embedded twice, whichever commit or repository it turns up in.
    op.execute(
        """
        CREATE TABLE embeddings (
            model     TEXT NOT NULL,
            text_hash TEXT NOT NULL,
            vector    REAL[] NOT NULL,
            PRIMARY KEY (model, text_hash)
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS embeddings")
