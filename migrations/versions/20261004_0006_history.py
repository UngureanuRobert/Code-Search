"""History: commits, what they changed, pull requests and issues.

Revision ID: 0006
Revises: 0005
"""

from __future__ import annotations

from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # History belongs to a repository, not to one indexed commit: it only grows.
    # This row remembers how far it has been read, so that the next run starts there.
    op.execute(
        """
        CREATE TABLE histories (
            repo            TEXT PRIMARY KEY,
            head_sha        TEXT NOT NULL,
            embedding_model TEXT NOT NULL
        )
        """
    )
    op.execute(
        """
        CREATE TABLE commits (
            repo        TEXT NOT NULL,
            sha         TEXT NOT NULL,
            position    INT NOT NULL,
            authored_at TIMESTAMPTZ NOT NULL,
            author      TEXT NOT NULL,
            subject     TEXT NOT NULL,
            body        TEXT NOT NULL,
            pr_number   INT,
            search_text TEXT,
            PRIMARY KEY (repo, sha)
        )
        """
    )
    # `position` orders commits so that a parent always comes before its child.
    # Author dates cannot do that: a rebased commit keeps the date it was written.
    # `search_text` is what was last written to the search index for the commit.
    op.execute("CREATE INDEX commits_by_pr ON commits (repo, pr_number)")
    op.execute("CREATE INDEX commits_by_position ON commits (repo, position)")

    # One row per file a commit changed (qualname NULL) and one per definition
    # whose lines it changed. The second kind is what answers "which commits
    # changed this function?" without reading any diff at query time.
    op.execute(
        """
        CREATE TABLE commit_changes (
            repo     TEXT NOT NULL,
            sha      TEXT NOT NULL,
            path     TEXT NOT NULL,
            qualname TEXT,
            FOREIGN KEY (repo, sha) REFERENCES commits ON DELETE CASCADE
        )
        """
    )
    op.execute("CREATE INDEX commit_changes_by_commit ON commit_changes (repo, sha)")
    op.execute("CREATE INDEX commit_changes_by_path ON commit_changes (repo, path)")
    op.execute("CREATE INDEX commit_changes_by_qualname ON commit_changes (repo, qualname)")

    # GitHub numbers issues and pull requests in one sequence, and its API
    # lists them together, so they share a table.
    op.execute(
        """
        CREATE TABLE issues (
            repo            TEXT NOT NULL,
            number          INT NOT NULL,
            is_pull_request BOOLEAN NOT NULL,
            title           TEXT NOT NULL,
            body            TEXT NOT NULL,
            state           TEXT NOT NULL,
            created_at      TIMESTAMPTZ NOT NULL,
            updated_at      TIMESTAMPTZ NOT NULL,
            closed_at       TIMESTAMPTZ,
            url             TEXT NOT NULL,
            PRIMARY KEY (repo, number)
        )
        """
    )
    # Which issues and pull requests a commit refers to: the pull request it
    # was merged from, and every number its message or that pull request
    # mentions. Through this table an issue reaches the files and definitions
    # that were changed because of it.
    op.execute(
        """
        CREATE TABLE commit_issues (
            repo   TEXT NOT NULL,
            sha    TEXT NOT NULL,
            number INT NOT NULL,
            PRIMARY KEY (repo, sha, number),
            FOREIGN KEY (repo, sha) REFERENCES commits ON DELETE CASCADE
        )
        """
    )
    op.execute("CREATE INDEX commit_issues_by_number ON commit_issues (repo, number)")


def downgrade() -> None:
    for table in ("commit_issues", "issues", "commit_changes", "commits", "histories"):
        op.execute(f"DROP TABLE IF EXISTS {table}")
