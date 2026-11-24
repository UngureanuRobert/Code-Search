"""PostgreSQL access: the source of truth for the index and for the history of a repository."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import Any, Literal

from sqlalchemy import Connection, Engine, create_engine, text

from codesearch.config import get_settings

Row = Mapping[str, Any]


class RepositoryBusyError(RuntimeError):
    """Another process is changing what is stored for this repository."""


@dataclass(frozen=True, slots=True)
class Snapshot:
    id: int
    repo: str
    commit_sha: str
    """The commit the index was last brought to completely."""
    embedding_model: str
    updating_to: str | None = None
    """The commit an update that has not finished is moving the index to."""
    analyzer: int = 0
    """The version of the analyzer that wrote what is stored for its files."""
    source: str | None = None
    """The local clone the index was read from; None for one indexed before that was kept."""


@lru_cache
def get_engine() -> Engine:
    # A pooled connection outlives a restart of the database. Tried before use, a
    # dead one is replaced instead of failing the request that drew it.
    return create_engine(get_settings().database_url, pool_pre_ping=True)


def is_test_path_sql(column: str) -> str:
    """An SQL condition: the path in ``column`` is test code.

    The same rule as `codesearch.languages.is_test_path`: in a test directory,
    or a file whose name without its extension starts with ``test_``, ends in
    ``_test`` or is ``test``, ``tests`` or ``conftest``.
    """
    stem = f"regexp_replace(regexp_replace({column}, '^.*/', ''), '\\.[^.]*$', '')"
    return (
        f"(lower({column}) ~ '(^|/)(test|tests|testing)/' "
        f"OR left({stem}, 5) = 'test_' OR right({stem}, 5) = '_test' "
        f"OR {stem} IN ('test', 'tests', 'conftest'))"
    )


def find_snapshot(connection: Connection, repo: str) -> Snapshot | None:
    """The most recently indexed snapshot of ``repo``."""
    row = connection.execute(
        text(
            "SELECT id, repo, commit_sha, embedding_model, updating_to, analyzer, source_path "
            "FROM snapshots WHERE repo = :repo ORDER BY created_at DESC, id DESC LIMIT 1"
        ),
        {"repo": repo},
    ).first()
    return Snapshot(*row) if row else None


@contextmanager
def repo_lock(engine: Engine, name: str, wait: bool = False) -> Iterator[None]:
    """Hold the lock called ``name`` while the block runs.

    Two processes that index the same repository at once would each delete
    and write the other's rows and points. This is an advisory lock in
    PostgreSQL: it belongs to one connection and goes away with it, so a
    process that dies cannot leave it held.

    With ``wait`` the call blocks until the lock is free; without it, a lock
    held elsewhere raises `RepositoryBusyError` at once.
    """
    key = "hashtextextended(:name, 0)"
    with engine.connect() as connection:
        if wait:
            connection.execute(text(f"SELECT pg_advisory_lock({key})"), {"name": name})
        elif not connection.execute(
            text(f"SELECT pg_try_advisory_lock({key})"), {"name": name}
        ).scalar_one():
            raise RepositoryBusyError(f"another process holds the lock {name!r}")
        connection.commit()  # the lock stays with the connection, not with a transaction
        try:
            yield
        finally:
            connection.execute(text(f"SELECT pg_advisory_unlock({key})"), {"name": name})
            connection.commit()


def begin_update(
    connection: Connection,
    repo: str,
    commit_sha: str,
    model: str,
    analyzer: int,
    source: str | None = None,
) -> int:
    """Record that the index of ``repo`` is being moved to ``commit_sha``.

    The index is created on first use. The commit it is *at* stays as it was
    until `finish_update`: an update that dies half way must not look done.
    ``source`` is the clone it is read from, kept for updates made later.
    """
    return int(
        connection.execute(
            text(
                "INSERT INTO snapshots "
                "(repo, commit_sha, embedding_model, updating_to, analyzer, source_path) "
                "VALUES (:repo, :commit, :model, :commit, :analyzer, :source) "
                "ON CONFLICT (repo) DO UPDATE SET updating_to = EXCLUDED.updating_to, "
                "embedding_model = EXCLUDED.embedding_model, analyzer = EXCLUDED.analyzer, "
                "source_path = coalesce(EXCLUDED.source_path, snapshots.source_path) "
                "RETURNING id"
            ),
            {
                "repo": repo,
                "commit": commit_sha,
                "model": model,
                "analyzer": analyzer,
                "source": source,
            },
        ).scalar_one()
    )


def finish_update(connection: Connection, snapshot_id: int, commit_sha: str) -> None:
    """The update is whole: its files are searchable and the index is at ``commit_sha``."""
    connection.execute(
        text("UPDATE files SET state = 'ready' WHERE snapshot_id = :snapshot AND state <> 'ready'"),
        {"snapshot": snapshot_id},
    )
    connection.execute(
        text(
            "UPDATE snapshots SET commit_sha = :commit, updating_to = NULL, created_at = now() "
            "WHERE id = :snapshot"
        ),
        {"snapshot": snapshot_id, "commit": commit_sha},
    )


_FILE_TABLES = ("files", "symbols", "chunks", "imports", "refs", "attributes")


def indexed_files(connection: Connection, snapshot_id: int) -> dict[str, str]:
    """path -> blob SHA of every file that is completely indexed.

    A file an interrupted run left 'pending' is not among them, which is what
    makes the next run do it again.
    """
    result = connection.execute(
        text("SELECT path, blob_sha FROM files WHERE snapshot_id = :snapshot AND state = 'ready'"),
        {"snapshot": snapshot_id},
    )
    return {row.path: row.blob_sha for row in result}


def pending_files(connection: Connection, snapshot_id: int) -> list[str]:
    """Files whose rows or search points may be half written."""
    result = connection.execute(
        text(
            "SELECT path FROM files WHERE snapshot_id = :snapshot AND state = 'pending' "
            "ORDER BY path"
        ),
        {"snapshot": snapshot_id},
    )
    return [row.path for row in result]


def mark_pending(connection: Connection, snapshot_id: int, paths: Sequence[str] | None) -> None:
    """Say that ``paths`` (None: every file) are about to be changed, before changing them."""
    condition = "" if paths is None else " AND path = ANY(:paths)"
    connection.execute(
        text(f"UPDATE files SET state = 'pending' WHERE snapshot_id = :snapshot{condition}"),
        {"snapshot": snapshot_id, "paths": list(paths or ())},
    )


def delete_paths(connection: Connection, snapshot_id: int, paths: Sequence[str] | None) -> None:
    """Drop everything derived from ``paths``; None drops the whole index of the snapshot."""
    for table in _FILE_TABLES:
        if paths is None:
            statement = f"DELETE FROM {table} WHERE snapshot_id = :snapshot"
        else:
            statement = f"DELETE FROM {table} WHERE snapshot_id = :snapshot AND path = ANY(:paths)"
        connection.execute(text(statement), {"snapshot": snapshot_id, "paths": list(paths or ())})


def load_graph_inputs(connection: Connection, snapshot_id: int) -> dict[str, dict[str, list[Row]]]:
    """Per path, what graph resolution reads: symbols, imports, references, attributes."""
    queries = {
        "symbols": "SELECT path, name, qualname, kind, start_line, end_line, signature, bases, "
        "decorators FROM symbols WHERE snapshot_id = :snapshot ORDER BY path, start_line, id",
        "imports": "SELECT path, module, name, alias, level, line, scope "
        "FROM imports WHERE snapshot_id = :snapshot ORDER BY path, line",
        "refs": "SELECT path, name, kind, line, scope, receiver "
        "FROM refs WHERE snapshot_id = :snapshot ORDER BY path, line",
        "attributes": "SELECT path, owner, name, holds "
        "FROM attributes WHERE snapshot_id = :snapshot ORDER BY path, owner, name",
    }
    by_path: dict[str, dict[str, list[Row]]] = {}
    for table, query in queries.items():
        for row in connection.execute(text(query), {"snapshot": snapshot_id}):
            entry = by_path.setdefault(row.path, {name: [] for name in queries})
            entry[table].append(row._asdict())
    # An empty `__init__.py` has nothing in those tables, and still makes a package.
    python_files = text(
        "SELECT path FROM files WHERE snapshot_id = :snapshot AND lower(path) ~ '[.]pyi?$'"
    )
    for row in connection.execute(python_files, {"snapshot": snapshot_id}):
        by_path.setdefault(row.path, {name: [] for name in queries})
    return by_path


def add_rows(connection: Connection, table: str, rows: Sequence[Row]) -> None:
    """Insert ``rows`` into one of the index tables. Column names come from the row keys."""
    if table not in (*_FILE_TABLES, "edges"):
        raise ValueError(f"unknown table: {table}")
    if not rows:
        return
    columns = list(rows[0])
    statement = text(
        f"INSERT INTO {table} ({', '.join(columns)}) "
        f"VALUES ({', '.join(':' + column for column in columns)})"
    )
    connection.execute(statement, list(rows))


# Each matching symbol is mapped to the chunk that holds its first line, which
# is what a search result points at. The score has three tiers:
#   1.0  the query is the symbol's dotted name, or its tail (`Client.get`)
#   0.8  the last component matches the name exactly (0.7 ignoring case)
#   <0.6 the name is merely similar, which is how typos are forgiven
# `right(...) = '.' || ...` is used instead of LIKE because `_` is a LIKE wildcard
# and nearly every Python name contains one.
_SYMBOL_SEARCH = text(
    """
    SELECT c.id::text AS chunk_id, c.path, c.start_line, c.end_line,
           c.kind, c.symbol, s.qualname AS matched,
           CASE
             WHEN s.fullname = q.dotted
               OR right(s.fullname, length(q.dotted) + 1) = '.' || q.dotted THEN 1.0
             WHEN s.name = q.name THEN 0.8
             WHEN lower(s.name) = lower(q.name) THEN 0.7
             ELSE 0.6 * similarity(s.name, q.name)
           END AS score
    FROM symbols s
    JOIN chunks c
      ON c.snapshot_id = s.snapshot_id AND c.path = s.path
     AND c.start_line <= s.start_line AND c.end_line >= s.start_line
    CROSS JOIN (SELECT CAST(:full AS text) AS dotted, CAST(:name AS text) AS name) q
    WHERE s.snapshot_id = :snapshot
      AND (lower(s.name) = lower(q.name) OR s.name % q.name
           OR s.fullname = q.dotted
           OR right(s.fullname, length(q.dotted) + 1) = '.' || q.dotted)
    ORDER BY score DESC,
             TESTS_LAST,
             CASE s.kind WHEN 'class' THEN 0 WHEN 'function' THEN 1 WHEN 'method' THEN 2 ELSE 3 END,
             length(s.qualname), s.path, s.start_line
    LIMIT :limit
    """.replace("TESTS_LAST", is_test_path_sql("s.path"))
)


def search_symbols(connection: Connection, snapshot_id: int, query: str, limit: int) -> list[Row]:
    """Find definitions by exact, dotted or misspelled name; best match first."""
    name = query.rpartition(".")[2]
    result = connection.execute(
        _SYMBOL_SEARCH, {"snapshot": snapshot_id, "full": query, "name": name, "limit": limit}
    )
    return [row._asdict() for row in result]


def fetch_chunks(connection: Connection, chunk_ids: Sequence[str]) -> dict[str, Row]:
    if not chunk_ids:
        return {}
    result = connection.execute(
        text(
            "SELECT id::text AS chunk_id, path, start_line, end_line, kind, symbol, text "
            "FROM chunks WHERE id = ANY(CAST(:ids AS uuid[]))"
        ),
        {"ids": list(chunk_ids)},
    )
    return {row.chunk_id: row._asdict() for row in result}


def known_embeddings(connection: Connection, model: str, hashes: Sequence[str]) -> set[str]:
    """Which of these texts ``model`` has embedded already, without reading the vectors."""
    result = connection.execute(
        text("SELECT text_hash FROM embeddings WHERE model = :model AND text_hash = ANY(:hashes)"),
        {"model": model, "hashes": list(set(hashes))},
    )
    return {row.text_hash for row in result}


def load_embeddings(
    connection: Connection, model: str, hashes: Sequence[str]
) -> dict[str, list[float]]:
    """Vectors already computed by ``model`` for texts with these hashes.

    A vector is a few kilobytes on disk and about 25 as a Python list, so
    callers ask for a batch at a time, never for a whole repository.
    """
    result = connection.execute(
        text(
            "SELECT text_hash, vector FROM embeddings "
            "WHERE model = :model AND text_hash = ANY(:hashes)"
        ),
        {"model": model, "hashes": list(set(hashes))},
    )
    return {row.text_hash: list(row.vector) for row in result}


def save_embeddings(
    connection: Connection, model: str, vectors: Mapping[str, Sequence[float]]
) -> None:
    if not vectors:
        return
    connection.execute(
        text(
            "INSERT INTO embeddings (model, text_hash, vector) "
            "VALUES (:model, :hash, CAST(:vector AS real[])) ON CONFLICT DO NOTHING"
        ),
        [{"model": model, "hash": key, "vector": list(value)} for key, value in vectors.items()],
    )


def find_symbol_span(
    connection: Connection, snapshot_id: int, path: str, qualname: str
) -> tuple[int, int] | None:
    """Line range of a definition, or None if the snapshot has no such symbol."""
    row = connection.execute(
        text(
            "SELECT start_line, end_line FROM symbols "
            "WHERE snapshot_id = :snapshot AND path = :path AND qualname = :qualname "
            "ORDER BY (kind = 'variable'), start_line LIMIT 1"
        ),
        {"snapshot": snapshot_id, "path": path, "qualname": qualname},
    ).first()
    return (row.start_line, row.end_line) if row else None


def find_text_line(
    connection: Connection, snapshot_id: int, path: str, needle: str
) -> tuple[int, str | None] | None:
    """Where ``needle`` first appears in ``path``: its line and the section holding it."""
    result = connection.execute(
        text(
            "SELECT start_line, symbol, text FROM chunks "
            "WHERE snapshot_id = :snapshot AND path = :path ORDER BY start_line"
        ),
        {"snapshot": snapshot_id, "path": path},
    )
    for row in result:
        for offset, line in enumerate(row.text.splitlines()):
            if needle in line:
                return int(row.start_line) + offset, row.symbol
    return None


def replace_edges(connection: Connection, snapshot_id: int, rows: Sequence[Row]) -> None:
    """Swap in a freshly resolved graph for a snapshot."""
    connection.execute(
        text("DELETE FROM edges WHERE snapshot_id = :snapshot"), {"snapshot": snapshot_id}
    )
    add_rows(connection, "edges", rows)


def load_edges(connection: Connection, snapshot_id: int) -> list[Row]:
    result = connection.execute(
        text(
            "SELECT source_path, source_qualname, target_path, target_qualname, "
            "kind, confidence, line FROM edges WHERE snapshot_id = :snapshot"
        ),
        {"snapshot": snapshot_id},
    )
    return [row._asdict() for row in result]


def load_calls(connection: Connection, snapshot_id: int) -> list[Row]:
    """Every call the graph resolved with more than a guess by name."""
    result = connection.execute(
        text(
            "SELECT source_path, source_qualname, target_path, target_qualname, line "
            "FROM edges WHERE snapshot_id = :snapshot AND kind = 'call' AND confidence <> 'name' "
            "ORDER BY source_path, line, target_path, target_qualname"
        ),
        {"snapshot": snapshot_id},
    )
    return [row._asdict() for row in result]


def calls_of(connection: Connection, snapshot_id: int, path: str, qualname: str) -> list[Row]:
    """What one definition calls, each callee once, in the order of its first call."""
    result = connection.execute(
        text(
            "SELECT target_path, target_qualname, min(line) AS line FROM edges "
            "WHERE snapshot_id = :snapshot AND source_path = :path AND source_qualname = :qualname "
            "AND kind = 'call' AND confidence <> 'name' "
            "AND (target_path, target_qualname) <> (source_path, source_qualname) "
            "GROUP BY target_path, target_qualname ORDER BY min(line), target_path, target_qualname"
        ),
        {"snapshot": snapshot_id, "path": path, "qualname": qualname},
    )
    return [row._asdict() for row in result]


def chunk_at(connection: Connection, snapshot_id: int, path: str, line: int) -> Row | None:
    """The chunk that holds a line of a file, as a search result would describe it."""
    row = connection.execute(
        text(
            "SELECT id::text AS chunk_id, path, start_line, end_line, kind, symbol FROM chunks "
            "WHERE snapshot_id = :snapshot AND path = :path "
            "AND start_line <= :line AND end_line >= :line "
            "ORDER BY end_line - start_line LIMIT 1"
        ),
        {"snapshot": snapshot_id, "path": path, "line": line},
    ).first()
    return row._asdict() if row else None


def find_definitions(connection: Connection, snapshot_id: int, name: str) -> list[tuple[str, str]]:
    """(path, qualname) of every definition a dotted or bare name can refer to, with its members.

    A class brings its methods along: changing a class affects whoever uses any of them.
    """
    result = connection.execute(
        text(
            """
            WITH picked AS (
                SELECT path, qualname FROM symbols
                WHERE snapshot_id = :snapshot
                  AND (fullname = :name OR right(fullname, length(:name) + 1) = '.' || :name)
                  -- A variable counts where something calls it: `hookspec = Marker(...)`.
                  AND (kind <> 'variable' OR EXISTS (
                      SELECT 1 FROM edges e
                      WHERE e.snapshot_id = symbols.snapshot_id
                        AND e.target_path = symbols.path
                        AND e.target_qualname = symbols.qualname))
            )
            SELECT DISTINCT s.path, s.qualname FROM symbols s JOIN picked p ON s.path = p.path
            WHERE s.snapshot_id = :snapshot
              AND (s.qualname = p.qualname
                   OR (s.kind <> 'variable'
                       AND left(s.qualname, length(p.qualname) + 1) = p.qualname || '.'))
            ORDER BY s.path, s.qualname
            """
        ),
        {"snapshot": snapshot_id, "name": name},
    )
    return [(row.path, row.qualname) for row in result]


def defined_outside_tests(connection: Connection, snapshot_id: int, name: str) -> bool:
    """Whether a dotted or bare name is that of a definition in the code, not in its tests."""
    return bool(
        connection.execute(
            text(
                f"""
                SELECT EXISTS (
                    SELECT 1 FROM symbols
                    WHERE snapshot_id = :snapshot AND kind <> 'variable'
                      AND (fullname = :name OR right(fullname, length(:name) + 1) = '.' || :name)
                      AND NOT {is_test_path_sql("path")}
                )
                """
            ),
            {"snapshot": snapshot_id, "name": name},
        ).scalar_one()
    )


def testing_vocabulary(connection: Connection, snapshot_id: int) -> tuple[int, int]:
    """How many definitions the code has outside its tests, and how many are named for testing.

    `runtest`, `TestReport`, `getfixturedefs`; not `latest` or `contest`.
    """
    row = connection.execute(
        text(
            f"""
            SELECT count(*) AS total,
                   count(*) FILTER (
                       WHERE name ~ '(^|_)(py|run|unit)?tests?(_|$)|Test|[Ff]ixture'
                   ) AS named
            FROM symbols
            WHERE snapshot_id = :snapshot AND kind <> 'variable'
              AND NOT {is_test_path_sql("path")}
            """
        ),
        {"snapshot": snapshot_id},
    ).one()
    return int(row.total), int(row.named)


def chunks_at(
    connection: Connection, snapshot_id: int, locations: Sequence[tuple[str, int]]
) -> list[Row]:
    """The chunk covering each (path, line), in the order given and without repeats."""
    found: list[Row] = []
    seen: set[str] = set()
    for path, line in locations:
        row = connection.execute(
            text(
                "SELECT id::text AS chunk_id, path, start_line, end_line, kind, symbol, text "
                "FROM chunks WHERE snapshot_id = :snapshot AND path = :path "
                "AND start_line <= :line AND end_line >= :line LIMIT 1"
            ),
            {"snapshot": snapshot_id, "path": path, "line": line},
        ).first()
        if row is not None and row.chunk_id not in seen:
            seen.add(row.chunk_id)
            found.append(row._asdict())
    return found


# --- History: commits, what they changed, pull requests and issues ---------------------


@dataclass(frozen=True, slots=True)
class HistoryState:
    head_sha: str
    """The commit the history was last read up to."""
    embedding_model: str


def history_state(connection: Connection, repo: str) -> HistoryState | None:
    row = connection.execute(
        text("SELECT head_sha, embedding_model FROM histories WHERE repo = :repo"),
        {"repo": repo},
    ).first()
    return HistoryState(*row) if row else None


def save_history_head(connection: Connection, repo: str, head_sha: str, model: str) -> None:
    connection.execute(
        text(
            "INSERT INTO histories (repo, head_sha, embedding_model) VALUES (:repo, :head, :model) "
            "ON CONFLICT (repo) DO UPDATE SET head_sha = EXCLUDED.head_sha, "
            "embedding_model = EXCLUDED.embedding_model"
        ),
        {"repo": repo, "head": head_sha, "model": model},
    )


def latest_issue_update(connection: Connection, repo: str) -> datetime | None:
    """When the most recently updated stored issue was updated: where the next download starts."""
    latest: datetime | None = connection.execute(
        text("SELECT max(updated_at) FROM issues WHERE repo = :repo"), {"repo": repo}
    ).scalar_one()
    return latest


def delete_commits(connection: Connection, repo: str) -> None:
    """Forget the commits of a repository. Issues are kept: they cost API requests to get."""
    connection.execute(text("DELETE FROM commits WHERE repo = :repo"), {"repo": repo})


def delete_commit_shas(connection: Connection, repo: str, shas: Sequence[str]) -> None:
    """Forget some commits, with what they changed and the issues they refer to."""
    if shas:
        connection.execute(
            text("DELETE FROM commits WHERE repo = :repo AND sha = ANY(:shas)"),
            {"repo": repo, "shas": list(shas)},
        )


def next_commit_position(connection: Connection, repo: str) -> int:
    """The position for the next commit: after every commit stored so far."""
    return int(
        connection.execute(
            text("SELECT coalesce(max(position), -1) + 1 FROM commits WHERE repo = :repo"),
            {"repo": repo},
        ).scalar_one()
    )


def clear_search_texts(
    connection: Connection, repo: str, shas: Sequence[str] | None = None
) -> None:
    """Mark commits (None: all of them) as absent from the search index, to be written again."""
    condition = "" if shas is None else " AND sha = ANY(:shas)"
    connection.execute(
        text(f"UPDATE commits SET search_text = NULL WHERE repo = :repo{condition}"),
        {"repo": repo, "shas": list(shas or ())},
    )


def searchable_commits(connection: Connection, repo: str) -> list[str]:
    """Commits that were written to the search index, as far as PostgreSQL knows."""
    result = connection.execute(
        text("SELECT sha FROM commits WHERE repo = :repo AND search_text IS NOT NULL"),
        {"repo": repo},
    )
    return [row.sha for row in result]


def searchable_chunks(connection: Connection, snapshot_id: int) -> dict[str, str]:
    """chunk id -> path, for the chunks of files that are completely indexed."""
    result = connection.execute(
        text(
            "SELECT c.id::text AS id, c.path FROM chunks c JOIN files f "
            "ON f.snapshot_id = c.snapshot_id AND f.path = c.path "
            "WHERE c.snapshot_id = :snapshot AND f.state = 'ready'"
        ),
        {"snapshot": snapshot_id},
    )
    return {row.id: row.path for row in result}


def commit_shas(connection: Connection, repo: str) -> frozenset[str]:
    result = connection.execute(text("SELECT sha FROM commits WHERE repo = :repo"), {"repo": repo})
    return frozenset(row.sha for row in result)


def add_commits(connection: Connection, commits: Sequence[Row], changes: Sequence[Row]) -> None:
    if commits:
        connection.execute(
            text(
                "INSERT INTO commits "
                "(repo, sha, position, authored_at, author, subject, body, pr_number) VALUES "
                "(:repo, :sha, :position, :authored_at, :author, :subject, :body, :pr_number)"
            ),
            list(commits),
        )
    if changes:
        connection.execute(
            text(
                "INSERT INTO commit_changes (repo, sha, path, qualname) "
                "VALUES (:repo, :sha, :path, :qualname)"
            ),
            list(changes),
        )


def count_issues(connection: Connection, repo: str) -> int:
    return int(
        connection.execute(
            text("SELECT count(*) FROM issues WHERE repo = :repo"), {"repo": repo}
        ).scalar_one()
    )


_ISSUE_COLUMNS = (
    "number",
    "is_pull_request",
    "title",
    "body",
    "state",
    "created_at",
    "updated_at",
    "closed_at",
    "url",
)


def upsert_issues(connection: Connection, repo: str, issues: Sequence[Row]) -> None:
    if not issues:
        return
    updates = ", ".join(f"{column} = EXCLUDED.{column}" for column in _ISSUE_COLUMNS[1:])
    connection.execute(
        text(
            f"INSERT INTO issues (repo, {', '.join(_ISSUE_COLUMNS)}) "
            f"VALUES (:repo, {', '.join(':' + column for column in _ISSUE_COLUMNS)}) "
            f"ON CONFLICT (repo, number) DO UPDATE SET {updates}"
        ),
        [
            {"repo": repo, **{column: issue[column] for column in _ISSUE_COLUMNS}}
            for issue in issues
        ],
    )


def issue_titles(connection: Connection, repo: str) -> dict[int, str]:
    result = connection.execute(
        text("SELECT number, title FROM issues WHERE repo = :repo"), {"repo": repo}
    )
    return {row.number: row.title for row in result}


# The number in a commit's subject is not always a pull request of this repository.
# `Fix it (#12)` can name an issue. `Merge pull request #1 from someone/branch` can
# come from a fork, where the numbering is its own: this repository's #1 is then
# something else. What tells them apart is the date: no commit is made for a number
# after it was closed, and a merge happens while its pull request is open.
_IN_ITS_TIME = (
    "(c.authored_at <= COALESCE(i.closed_at, 'infinity') + interval '1 day' "
    "AND (NOT starts_with(c.subject, 'Merge pull request #') "
    "OR c.authored_at >= i.created_at - interval '1 day'))"
)
_IS_ITS_PULL_REQUEST = f"(i.is_pull_request AND {_IN_ITS_TIME})"
_COMMIT_COLUMNS = (
    "c.sha, c.position, c.authored_at, c.author, c.subject, c.body, c.search_text, "
    f"(i.number IS NOT NULL AND NOT {_IN_ITS_TIME}) AS number_from_elsewhere, "
    f"CASE WHEN i.number IS NULL OR {_IS_ITS_PULL_REQUEST} THEN c.pr_number END AS pr_number, "
    f"CASE WHEN {_IS_ITS_PULL_REQUEST} THEN i.title END AS pr_title, "
    f"CASE WHEN {_IS_ITS_PULL_REQUEST} THEN i.body END AS pr_body, "
    f"CASE WHEN {_IS_ITS_PULL_REQUEST} THEN i.url END AS pr_url "
    "FROM commits c LEFT JOIN issues i ON i.repo = c.repo AND i.number = c.pr_number"
)


def load_commits(connection: Connection, repo: str) -> list[Row]:
    """Every commit of a repository with its pull request, parents before children."""
    result = connection.execute(
        text(f"SELECT {_COMMIT_COLUMNS} WHERE c.repo = :repo ORDER BY c.position"), {"repo": repo}
    )
    return [row._asdict() for row in result]


def fetch_commits(connection: Connection, repo: str, shas: Sequence[str]) -> dict[str, Row]:
    if not shas:
        return {}
    result = connection.execute(
        text(f"SELECT {_COMMIT_COLUMNS} WHERE c.repo = :repo AND c.sha = ANY(:shas)"),
        {"repo": repo, "shas": list(shas)},
    )
    return {row.sha: row._asdict() for row in result}


def load_commit_changes(
    connection: Connection, repo: str, shas: Sequence[str] | None = None
) -> dict[str, dict[str, list[str]]]:
    """Per commit, the files it changed and the definitions it changed in each."""
    condition = "" if shas is None else " AND sha = ANY(:shas)"
    result = connection.execute(
        text(
            "SELECT sha, path, qualname FROM commit_changes "
            f"WHERE repo = :repo{condition} ORDER BY path, qualname NULLS FIRST"
        ),
        {"repo": repo, "shas": list(shas or ())},
    )
    changes: dict[str, dict[str, list[str]]] = {}
    for row in result:
        names = changes.setdefault(row.sha, {}).setdefault(row.path, [])
        if row.qualname is not None:
            names.append(row.qualname)
    return changes


def save_search_texts(connection: Connection, repo: str, texts: Mapping[str, str]) -> None:
    if texts:
        connection.execute(
            text("UPDATE commits SET search_text = :text WHERE repo = :repo AND sha = :sha"),
            [{"repo": repo, "sha": sha, "text": value} for sha, value in texts.items()],
        )


def replace_commit_issues(connection: Connection, repo: str, links: Sequence[Row]) -> None:
    connection.execute(text("DELETE FROM commit_issues WHERE repo = :repo"), {"repo": repo})
    if links:
        connection.execute(
            text("INSERT INTO commit_issues (repo, sha, number) VALUES (:repo, :sha, :number)"),
            [{"repo": repo, **link} for link in links],
        )


# A name in a query matches a definition if it is a whole run of the components
# of its dotted name: all of it, its tail (`send` for `Client.send`) or its head
# (`Client` for `Client.send`). LIKE is avoided because `_` is a LIKE wildcard.
_NAME_MATCHES = "strpos('.' || x.qualname || '.', '.' || :name || '.') > 0"
_PATH_MATCHES = "(x.path = :name OR right(x.path, length(:name) + 1) = '/' || :name)"


def commits_changing(connection: Connection, repo: str, name: str, limit: int) -> list[str]:
    """Commits that changed the definition or the file called ``name``, newest first."""
    result = connection.execute(
        text(
            "SELECT c.sha FROM commits c WHERE c.repo = :repo AND EXISTS ("
            "SELECT 1 FROM commit_changes x WHERE x.repo = c.repo AND x.sha = c.sha "
            f"AND ({_NAME_MATCHES} OR {_PATH_MATCHES})) "
            "ORDER BY c.position DESC LIMIT :limit"
        ),
        {"repo": repo, "name": name, "limit": limit},
    )
    return [row.sha for row in result]


def changed_qualnames(connection: Connection, repo: str, name: str, limit: int = 200) -> list[str]:
    """The definitions with recorded changes that ``name`` can refer to."""
    result = connection.execute(
        text(
            "SELECT DISTINCT x.qualname FROM commit_changes x "
            f"WHERE x.repo = :repo AND {_NAME_MATCHES} ORDER BY x.qualname LIMIT :limit"
        ),
        {"repo": repo, "name": name, "limit": limit},
    )
    return [row.qualname for row in result]


def commits_of_pull_request(connection: Connection, repo: str, number: int) -> list[str]:
    result = connection.execute(
        text("SELECT sha FROM commits WHERE repo = :repo AND pr_number = :number"),
        {"repo": repo, "number": number},
    )
    return [row.sha for row in result]


def commits_with_prefix(connection: Connection, repo: str, prefix: str) -> list[str]:
    result = connection.execute(
        text("SELECT sha FROM commits WHERE repo = :repo AND left(sha, length(:prefix)) = :prefix"),
        {"repo": repo, "prefix": prefix},
    )
    return [row.sha for row in result]


def list_repositories(connection: Connection) -> list[Row]:
    """Every indexed repository with the size of its index and of its stored history."""
    result = connection.execute(
        text(
            """
            SELECT s.repo AS name, s.commit_sha AS "commit",
                   (SELECT count(*) FROM files f WHERE f.snapshot_id = s.id) AS files,
                   (SELECT count(*) FROM chunks c WHERE c.snapshot_id = s.id) AS chunks,
                   (SELECT count(*) FROM commits k WHERE k.repo = s.repo) AS commits,
                   s.source_path AS source,
                   s.updating_to IS NOT NULL AS interrupted
            FROM snapshots s ORDER BY s.repo
            """
        )
    )
    return [row._asdict() for row in result]


def issues_of_commits(
    connection: Connection, repo: str, shas: Sequence[str]
) -> dict[str, list[Row]]:
    """Per commit, the issues and pull requests it refers to, its own pull request included."""
    if not shas:
        return {}
    result = connection.execute(
        text(
            "SELECT l.sha, i.number, i.title, i.url, i.state, i.is_pull_request "
            "FROM commit_issues l JOIN issues i ON i.repo = l.repo AND i.number = l.number "
            "WHERE l.repo = :repo AND l.sha = ANY(:shas) ORDER BY l.sha, i.number"
        ),
        {"repo": repo, "shas": list(shas)},
    )
    found: dict[str, list[Row]] = {}
    for row in result:
        found.setdefault(row.sha, []).append(row._asdict())
    return found


def delete_repository(connection: Connection, repo: str) -> None:
    """Forget everything stored for ``repo``: its index, its graph and its history.

    The cache of embeddings stays: it is keyed by content, not by repository,
    and another repository, or the same one added again, reuses it.
    """
    for statement in (
        "DELETE FROM snapshots WHERE repo = :repo",  # files, chunks, symbols, graph: by cascade
        "DELETE FROM commits WHERE repo = :repo",  # what they changed and their links: by cascade
        "DELETE FROM issues WHERE repo = :repo",
        "DELETE FROM histories WHERE repo = :repo",
    ):
        connection.execute(text(statement), {"repo": repo})


# --- How many documents of a repository hold each search term --------------------------

TermKind = Literal["code", "history"]
# Per kind: the table of counts, its owner column, the owner's table and its key.
_TERM_TABLES: dict[TermKind, tuple[str, str, str, str]] = {
    "code": ("code_terms", "snapshot_id", "snapshots", "id"),
    "history": ("history_terms", "repo", "histories", "repo"),
}


def term_counts(
    connection: Connection, kind: TermKind, owner: int | str, terms: Sequence[int]
) -> tuple[int, dict[int, int]] | None:
    """How many documents there are and how many hold each term; None if not counted yet."""
    table, column, parent, key = _TERM_TABLES[kind]
    total = connection.execute(
        text(f"SELECT term_documents FROM {parent} WHERE {key} = :owner"), {"owner": owner}
    ).scalar()
    if total is None:
        return None
    rows = connection.execute(
        text(f"SELECT term, documents FROM {table} WHERE {column} = :owner AND term = ANY(:terms)"),
        {"owner": owner, "terms": list(terms)},
    )
    return int(total), {row.term: row.documents for row in rows}


def replace_term_counts(
    connection: Connection,
    kind: TermKind,
    owner: int | str,
    total: int,
    counts: Mapping[int, int],
) -> None:
    table, column, parent, key = _TERM_TABLES[kind]
    # First, because it locks the owner: two runs counting at once take turns.
    updated = connection.execute(
        text(f"UPDATE {parent} SET term_documents = :total WHERE {key} = :owner"),
        {"owner": owner, "total": total},
    )
    if not updated.rowcount:
        return  # removed in the meantime
    connection.execute(text(f"DELETE FROM {table} WHERE {column} = :owner"), {"owner": owner})
    if counts:
        connection.execute(
            text(f"INSERT INTO {table} ({column}, term, documents) VALUES (:owner, :term, :count)"),
            [{"owner": owner, "term": term, "count": n} for term, n in counts.items()],
        )


def forget_term_counts(connection: Connection, kind: TermKind, owner: int | str) -> None:
    """Have the terms counted again the next time the repository is searched."""
    table, column, parent, key = _TERM_TABLES[kind]
    connection.execute(
        text(f"UPDATE {parent} SET term_documents = NULL WHERE {key} = :owner"), {"owner": owner}
    )
    connection.execute(text(f"DELETE FROM {table} WHERE {column} = :owner"), {"owner": owner})


# --- Examples a page can offer, worked out from what is stored -------------------------

_NOT_PRIVATE = "left(regexp_replace({0}, '^.*\\.', ''), 1) <> '_'"


def most_used_definitions(connection: Connection, snapshot_id: int, limit: int) -> list[str]:
    """The public definitions outside the tests that the most code depends on, most used first."""
    result = connection.execute(
        text(
            f"""
            SELECT e.target_qualname AS qualname FROM edges e
            WHERE e.snapshot_id = :snapshot AND e.confidence <> 'name'
              AND NOT {is_test_path_sql("e.target_path")}
              AND {_NOT_PRIVATE.format("e.target_qualname")}
              AND e.target_qualname <> '<module>'
            GROUP BY e.target_path, e.target_qualname
            ORDER BY count(*) DESC, e.target_qualname LIMIT :limit
            """
        ),
        {"snapshot": snapshot_id, "limit": limit},
    )
    return [row.qualname for row in result]


def call_chain_example(connection: Connection, snapshot_id: int) -> tuple[str, str] | None:
    """Two public functions in different files where the first reaches the second through a third.

    A question about how one ends up calling the other can only be answered
    by following the calls, which is what the example is meant to show.
    """
    row = connection.execute(
        text(
            f"""
            SELECT a.source_qualname AS start, b.target_qualname AS stop FROM edges a
            JOIN edges b ON b.snapshot_id = a.snapshot_id
             AND b.source_path = a.target_path AND b.source_qualname = a.target_qualname
            WHERE a.snapshot_id = :snapshot AND a.kind = 'call' AND b.kind = 'call'
              AND a.confidence <> 'name' AND b.confidence <> 'name'
              AND a.source_path <> b.target_path
              AND NOT {is_test_path_sql("a.source_path")}
              AND NOT {is_test_path_sql("b.target_path")}
              AND {_NOT_PRIVATE.format("a.source_qualname")}
              AND {_NOT_PRIVATE.format("b.target_qualname")}
              AND a.source_qualname <> '<module>'
              AND b.target_qualname <> a.source_qualname
            ORDER BY length(a.source_qualname) + length(b.target_qualname),
                     a.source_qualname, b.target_qualname
            LIMIT 1
            """
        ),
        {"snapshot": snapshot_id},
    ).first()
    return (row.start, row.stop) if row else None


def caller_example(connection: Connection, snapshot_id: int) -> str | None:
    """A public function outside the tests that calls two to five others, at least one elsewhere."""
    row = connection.execute(
        text(
            f"""
            SELECT e.source_qualname AS qualname FROM edges e
            WHERE e.snapshot_id = :snapshot AND e.kind = 'call' AND e.confidence <> 'name'
              AND NOT {is_test_path_sql("e.source_path")}
              AND {_NOT_PRIVATE.format("e.source_qualname")}
              AND e.source_qualname <> '<module>'
            GROUP BY e.source_path, e.source_qualname
            HAVING count(DISTINCT (e.target_path, e.target_qualname)) BETWEEN 2 AND 5
               AND bool_or(e.target_path <> e.source_path)
            ORDER BY count(*) DESC, e.source_qualname LIMIT 1
            """
        ),
        {"snapshot": snapshot_id},
    ).first()
    return row.qualname if row else None


def most_changed(connection: Connection, repo: str) -> tuple[str | None, str | None]:
    """The public definition and the file outside the tests that the most commits changed."""
    definition = connection.execute(
        text(
            f"""
            SELECT x.qualname FROM commit_changes x
            WHERE x.repo = :repo AND x.qualname IS NOT NULL
              AND NOT {is_test_path_sql("x.path")} AND {_NOT_PRIVATE.format("x.qualname")}
            GROUP BY x.path, x.qualname ORDER BY count(*) DESC, x.qualname LIMIT 1
            """
        ),
        {"repo": repo},
    ).scalar_one_or_none()
    path = connection.execute(
        text(
            f"""
            SELECT x.path FROM commit_changes x
            WHERE x.repo = :repo AND x.qualname IS NULL AND NOT {is_test_path_sql("x.path")}
              AND x.path LIKE '%.py'
            GROUP BY x.path ORDER BY count(*) DESC, x.path LIMIT 1
            """
        ),
        {"repo": repo},
    ).scalar_one_or_none()
    return definition, path
