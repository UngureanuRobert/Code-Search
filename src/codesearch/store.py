"""PostgreSQL access: the source of truth for snapshots, files, symbols and chunks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from sqlalchemy import Connection, Engine, create_engine, text

from codesearch.config import get_settings

Row = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Snapshot:
    id: int
    repo: str
    commit_sha: str
    embedding_model: str


@lru_cache
def get_engine() -> Engine:
    return create_engine(get_settings().database_url)


def find_snapshot(connection: Connection, repo: str) -> Snapshot | None:
    """The most recently indexed snapshot of ``repo``."""
    row = connection.execute(
        text(
            "SELECT id, repo, commit_sha, embedding_model FROM snapshots "
            "WHERE repo = :repo ORDER BY created_at DESC, id DESC LIMIT 1"
        ),
        {"repo": repo},
    ).first()
    return Snapshot(*row) if row else None


def open_snapshot(connection: Connection, repo: str, commit_sha: str, model: str) -> int:
    """Point the repository's index at ``commit_sha``, creating it on first use."""
    return int(
        connection.execute(
            text(
                "INSERT INTO snapshots (repo, commit_sha, embedding_model) "
                "VALUES (:repo, :commit, :model) "
                "ON CONFLICT (repo) DO UPDATE SET commit_sha = EXCLUDED.commit_sha, "
                "embedding_model = EXCLUDED.embedding_model, created_at = now() "
                "RETURNING id"
            ),
            {"repo": repo, "commit": commit_sha, "model": model},
        ).scalar_one()
    )


_FILE_TABLES = ("files", "symbols", "chunks", "imports", "refs")


def indexed_files(connection: Connection, snapshot_id: int) -> dict[str, str]:
    """path -> blob SHA of every file currently in the index."""
    result = connection.execute(
        text("SELECT path, blob_sha FROM files WHERE snapshot_id = :snapshot"),
        {"snapshot": snapshot_id},
    )
    return {row.path: row.blob_sha for row in result}


def delete_paths(connection: Connection, snapshot_id: int, paths: Sequence[str] | None) -> None:
    """Drop everything derived from ``paths``; None drops the whole index of the snapshot."""
    for table in _FILE_TABLES:
        if paths is None:
            statement = f"DELETE FROM {table} WHERE snapshot_id = :snapshot"
        else:
            statement = f"DELETE FROM {table} WHERE snapshot_id = :snapshot AND path = ANY(:paths)"
        connection.execute(text(statement), {"snapshot": snapshot_id, "paths": list(paths or ())})


def load_graph_inputs(connection: Connection, snapshot_id: int) -> dict[str, dict[str, list[Row]]]:
    """Per path, the stored symbols, imports and references: what graph resolution reads."""
    queries = {
        "symbols": "SELECT path, name, qualname, kind, start_line, end_line, signature, bases "
        "FROM symbols WHERE snapshot_id = :snapshot ORDER BY path, start_line, id",
        "imports": "SELECT path, module, name, alias, level, line, scope "
        "FROM imports WHERE snapshot_id = :snapshot ORDER BY path, line",
        "refs": "SELECT path, name, kind, line, scope "
        "FROM refs WHERE snapshot_id = :snapshot ORDER BY path, line",
    }
    by_path: dict[str, dict[str, list[Row]]] = {}
    for table, query in queries.items():
        for row in connection.execute(text(query), {"snapshot": snapshot_id}):
            entry = by_path.setdefault(row.path, {"symbols": [], "imports": [], "refs": []})
            entry[table].append(row._asdict())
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
             (s.path LIKE 'tests/%'),
             CASE s.kind WHEN 'class' THEN 0 WHEN 'function' THEN 1 WHEN 'method' THEN 2 ELSE 3 END,
             length(s.qualname), s.path, s.start_line
    LIMIT :limit
    """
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


def load_embeddings(
    connection: Connection, model: str, hashes: Sequence[str]
) -> dict[str, list[float]]:
    """Vectors already computed by ``model`` for texts with these hashes."""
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


def find_definitions(connection: Connection, snapshot_id: int, name: str) -> list[tuple[str, str]]:
    """(path, qualname) of every definition a dotted or bare name can refer to, with its members.

    A class brings its methods along: changing a class affects whoever uses any of them.
    """
    result = connection.execute(
        text(
            """
            WITH picked AS (
                SELECT path, qualname FROM symbols
                WHERE snapshot_id = :snapshot AND kind <> 'variable'
                  AND (fullname = :name OR right(fullname, length(:name) + 1) = '.' || :name)
            )
            SELECT DISTINCT s.path, s.qualname FROM symbols s JOIN picked p ON s.path = p.path
            WHERE s.snapshot_id = :snapshot AND s.kind <> 'variable'
              AND (s.qualname = p.qualname
                   OR left(s.qualname, length(p.qualname) + 1) = p.qualname || '.')
            ORDER BY s.path, s.qualname
            """
        ),
        {"snapshot": snapshot_id, "name": name},
    )
    return [(row.path, row.qualname) for row in result]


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
