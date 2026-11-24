"""How many documents of each repository hold each search term

Revision ID: 0014
Revises: 0013
"""

from __future__ import annotations

from alembic import op

revision: str = "0014"
down_revision: str | None = "0013"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # Keyword search weighs a word by how rare it is. Qdrant works that out over
    # a whole collection, and every repository shares one: adding a repository
    # changed the ranking of all the others. So each one counts its own words.
    #
    # `term_documents` is how many documents were counted; NULL means not yet.
    # An index from before this has NULL, and is counted the first time it is searched.
    op.execute("ALTER TABLE snapshots ADD COLUMN term_documents INTEGER")
    op.execute("ALTER TABLE histories ADD COLUMN term_documents INTEGER")
    op.execute(
        """
        CREATE TABLE code_terms (
            snapshot_id BIGINT NOT NULL REFERENCES snapshots ON DELETE CASCADE,
            term        BIGINT NOT NULL,
            documents   INTEGER NOT NULL,
            PRIMARY KEY (snapshot_id, term)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE history_terms (
            repo      TEXT NOT NULL REFERENCES histories ON DELETE CASCADE,
            term      BIGINT NOT NULL,
            documents INTEGER NOT NULL,
            PRIMARY KEY (repo, term)
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS history_terms")
    op.execute("DROP TABLE IF EXISTS code_terms")
    op.execute("ALTER TABLE histories DROP COLUMN IF EXISTS term_documents")
    op.execute("ALTER TABLE snapshots DROP COLUMN IF EXISTS term_documents")
