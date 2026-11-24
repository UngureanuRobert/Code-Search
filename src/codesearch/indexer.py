"""Indexing: bring a repository's index to a given commit.

A repository has one index, in PostgreSQL and Qdrant, that moves from commit to
commit. Moving it means finding the files whose content differs from what is
indexed (by comparing git blob hashes), dropping what was derived from them,
and deriving it again. Files that did not change are not read, parsed or
embedded. Everything stored is a function of the commit's content alone, so
the result is the same whether a commit is reached in one step or in many.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from qdrant_client import QdrantClient, models
from sqlalchemy import Engine

from codesearch import store
from codesearch.analysis import ANALYZER_VERSION, analyze
from codesearch.domain import (
    Attribute,
    Chunk,
    ChunkKind,
    FileAnalysis,
    Import,
    Reference,
    ReferenceKind,
    Span,
    Symbol,
    SymbolKind,
)
from codesearch.gitrepo import GitRepo, TreeEntry
from codesearch.graph import FileFacts, resolve
from codesearch.languages import detect_language, is_test_path
from codesearch.lexical import document_vector, rarity, tokenize
from codesearch.models import Embedder

DENSE = "dense"
SPARSE = "bm25"
# The field of a point that says which repository's count it belongs to.
_TERM_OWNERS: dict[store.TermKind, str] = {"code": "snapshot_id", "history": "repo"}
_TERM_PAGE = 1000

# Told how a long job is coming along: the stage it is in, how much of it is done
# and how much there is in all (None when that is not known beforehand).
Progress = Callable[[str, int, int | None], None]


def _quiet(stage: str, done: int, total: int | None) -> None:
    return None


_MAX_FILE_BYTES = 1_000_000
_BATCH = 32
# A point's id is derived from where its chunk is, so indexing the same content
# again addresses the same point instead of adding a duplicate.
_NAMESPACE = uuid.UUID("3b0f1d52-7a52-4c53-9a0b-6f1f0e6d9c11")


@dataclass(frozen=True, slots=True)
class IndexReport:
    snapshot_id: int
    commit_sha: str
    files: int
    """Files in the index after this run."""
    analyzed: int
    """Files that were new or changed, and so were parsed."""
    removed: int
    chunks: int
    """Chunks written in this run."""
    embedded: int
    """Of those, the ones whose embedding was computed rather than taken from the cache."""
    edges: int
    seconds: float


def module_name(path: str) -> str:
    """``pkg/sub/mod.py`` -> ``pkg.sub.mod``; a package's ``__init__.py`` -> ``pkg``."""
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def searchable_text(
    path: str,
    symbol: str | None,
    text: str,
    signature: str | None = None,
    *,
    section: bool = False,
) -> str:
    """What gets embedded and keyword-indexed for a chunk.

    The path and the symbol name say where the code lives, which the code
    itself often does not: a method body rarely mentions its own class.
    """
    header = [f"path: {path}"]
    if symbol:
        header.append(f"{'section' if section else 'symbol'}: {symbol}")
    if signature:
        header.append(signature)
    return "\n".join(header) + "\n" + text


_CHUNK_FIELDS = (
    ("snapshot_id", models.PayloadSchemaType.INTEGER),
    ("repo", models.PayloadSchemaType.KEYWORD),
    ("path", models.PayloadSchemaType.KEYWORD),
    # Searches for how something works leave test files out (see `Searcher.hybrid`).
    ("test", models.PayloadSchemaType.BOOL),
)


def ensure_collection(
    qdrant: QdrantClient,
    collection: str,
    dimension: int,
    filter_fields: Sequence[tuple[str, models.PayloadSchemaType]] = _CHUNK_FIELDS,
) -> None:
    """Create the collection if it is missing, with an index on each field searches filter by."""
    if qdrant.collection_exists(collection):
        vectors = qdrant.get_collection(collection).config.params.vectors
        existing = vectors[DENSE].size if isinstance(vectors, dict) else None
        if existing != dimension:
            raise ValueError(
                f"collection {collection!r} holds {existing}-dimensional vectors but the "
                f"embedding model produces {dimension}; use another collection or recreate it"
            )
        _leave_rarity_to_the_query(qdrant, collection)
    else:
        qdrant.create_collection(
            collection_name=collection,
            vectors_config={
                DENSE: models.VectorParams(size=dimension, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                SPARSE: models.SparseVectorParams(modifier=models.Modifier.NONE)
            },
        )
    for name, schema in filter_fields:
        qdrant.create_payload_index(collection, field_name=name, field_schema=schema)


def _leave_rarity_to_the_query(qdrant: QdrantClient, collection: str) -> None:
    """Stop Qdrant applying IDF over the whole collection; the stored vectors stay as they are."""
    sparse = qdrant.get_collection(collection).config.params.sparse_vectors or {}
    if SPARSE in sparse and sparse[SPARSE].modifier == models.Modifier.IDF:
        qdrant.update_collection(
            collection,
            sparse_vectors_config={
                SPARSE: models.SparseVectorParams(modifier=models.Modifier.NONE)
            },
        )


def refresh_term_counts(
    engine: Engine,
    qdrant: QdrantClient,
    collection: str,
    kind: store.TermKind,
    owner: int | str,
) -> None:
    """Count how many documents of one repository hold each term.

    Repositories share a collection, and a word's weight must not depend on
    which others are indexed. The count is made from the points themselves, so
    it says exactly what keyword search will find.
    """
    _leave_rarity_to_the_query(qdrant, collection)
    of_owner = models.Filter(
        must=[models.FieldCondition(key=_TERM_OWNERS[kind], match=models.MatchValue(value=owner))]
    )
    counts: Counter[int] = Counter()
    total = 0
    offset = None
    while True:
        points, offset = qdrant.scroll(
            collection,
            scroll_filter=of_owner,
            limit=_TERM_PAGE,
            offset=offset,
            with_payload=False,
            with_vectors=[SPARSE],
        )
        for point in points:
            vectors = point.vector
            sparse = vectors.get(SPARSE) if isinstance(vectors, dict) else None
            if isinstance(sparse, models.SparseVector):
                counts.update(sparse.indices)
        total += len(points)
        if offset is None:
            break
    with engine.begin() as connection:
        store.replace_term_counts(connection, kind, owner, total, counts)


def keyword_query(
    engine: Engine,
    qdrant: QdrantClient,
    collection: str,
    kind: store.TermKind,
    owner: int | str,
    terms: Sequence[int],
) -> models.SparseVector:
    """The terms of a query, each weighed by how rare it is in this repository."""
    with engine.connect() as connection:
        found = store.term_counts(connection, kind, owner, terms)
    if found is None:  # indexed before repositories counted their own terms
        refresh_term_counts(engine, qdrant, collection, kind, owner)
        with engine.connect() as connection:
            found = store.term_counts(connection, kind, owner, terms)
    total, counts = found or (0, {})
    return models.SparseVector(
        indices=list(terms), values=[rarity(counts.get(term, 0), total) for term in terms]
    )


def index_repository(
    repo_path: Path,
    rev: str,
    repo_name: str,
    *,
    embedder: Embedder,
    engine: Engine,
    qdrant: QdrantClient,
    collection: str,
    echo: Callable[[str], None] = lambda message: None,
    full: bool = False,
    wait_for_lock: bool = False,
    progress: Progress = _quiet,
) -> IndexReport:
    """Bring the index of ``repo_name`` to ``rev``.

    Only files whose content changed since the indexed commit are processed,
    unless ``full`` is set, or the embedding model or the analyzer is not the
    one the index was built with, in which case everything is rebuilt.

    One process at a time does this for a repository. A second one waits if
    ``wait_for_lock`` is set and otherwise fails with `RepositoryBusyError`.
    ``progress`` is told each stage as it advances.
    """
    with store.repo_lock(engine, f"index:{repo_name}", wait=wait_for_lock):
        return _index(
            repo_path, rev, repo_name, embedder, engine, qdrant, collection, echo, full, progress
        )


def _index(
    repo_path: Path,
    rev: str,
    repo_name: str,
    embedder: Embedder,
    engine: Engine,
    qdrant: QdrantClient,
    collection: str,
    echo: Callable[[str], None],
    full: bool,
    progress: Progress,
) -> IndexReport:
    # PostgreSQL and Qdrant cannot be written in one transaction, so the steps
    # are ordered such that stopping after any of them leaves a state the next
    # run recognises and repairs:
    #
    #   1. PostgreSQL: mark the files about to be touched as pending
    #   2. Qdrant:     delete their points
    #   3. PostgreSQL: replace their rows (still pending)
    #   4. Qdrant:     write the new points
    #   5. PostgreSQL: mark them ready, and the index as being at the commit
    #
    # Only ready files count as indexed. And points are deleted before rows and
    # written after them, so a search never finds a point without its row.
    started = time.perf_counter()
    git = GitRepo(repo_path)
    commit = git.resolve(rev)
    entries = {
        entry.path: entry
        for entry in git.list_files(commit)
        if detect_language(entry.path) is not None and entry.size <= _MAX_FILE_BYTES
    }

    with engine.connect() as connection:
        snapshot = store.find_snapshot(connection, repo_name)
        incremental = (
            snapshot is not None
            and not full
            and snapshot.embedding_model == embedder.name
            # What an older analyzer stored would be read with this one's meaning.
            and snapshot.analyzer == ANALYZER_VERSION
        )
        known = store.indexed_files(connection, snapshot.id) if snapshot and incremental else {}
        # What an interrupted run left half done is done again, whatever its content.
        unfinished = (
            store.pending_files(connection, snapshot.id) if snapshot and incremental else []
        )
    changed = [path for path, entry in entries.items() if known.get(path) != entry.blob_sha]
    removed = [path for path in dict.fromkeys([*known, *unfinished]) if path not in entries]

    analyzed: list[tuple[TreeEntry, FileAnalysis]] = []
    with git.blobs() as blobs:
        for done, path in enumerate(changed):
            progress("reading files", done, len(changed))
            source = blobs.read(entries[path].blob_sha)
            if b"\0" not in source:  # skip binary content behind a text-looking name
                analyzed.append((entries[path], analyze(source, detect_language(path))))
    progress("reading files", len(changed), len(changed))
    echo(f"{len(changed)} files to process, {len(removed)} to remove, at {commit[:12]}")

    ensure_collection(qdrant, collection, embedder.dimension)
    stale = [*changed, *removed] if incremental else None  # None: drop everything
    rows = _Rows(repo_name)

    with engine.begin() as connection:  # 1
        snapshot_id = store.begin_update(
            connection,
            repo_name,
            commit,
            embedder.name,
            ANALYZER_VERSION,
            source=str(Path(repo_path).resolve()),
        )
        store.mark_pending(connection, snapshot_id, stale)

    conditions: list[Any] = [
        models.FieldCondition(key="repo", match=models.MatchValue(value=repo_name))
    ]
    if stale is not None:
        conditions.append(models.FieldCondition(key="path", match=models.MatchAny(any=stale)))
    if stale is None or stale:  # 2
        qdrant.delete(
            collection,
            points_selector=models.FilterSelector(filter=models.Filter(must=conditions)),
        )

    with engine.begin() as connection:  # 3
        store.delete_paths(connection, snapshot_id, stale)
        rows.fill(snapshot_id, analyzed)
        for table, table_rows in rows.tables.items():
            store.add_rows(connection, table, table_rows)
        edges = _edge_rows(snapshot_id, store.load_graph_inputs(connection, snapshot_id))
        store.replace_edges(connection, snapshot_id, edges)

    embedded = _upsert_points(  # 4
        rows, snapshot_id, embedder, engine, qdrant, collection, echo, progress
    )
    if stale is None or stale:
        # Before the update counts as done: if this is cut short, the files are
        # still pending and the next run comes back here.
        refresh_term_counts(engine, qdrant, collection, "code", snapshot_id)

    with engine.begin() as connection:  # 5
        store.finish_update(connection, snapshot_id, commit)
        total_files = len(store.indexed_files(connection, snapshot_id))

    return IndexReport(
        snapshot_id=snapshot_id,
        commit_sha=commit,
        files=total_files,
        analyzed=len(analyzed),
        removed=len(removed),
        chunks=len(rows.tables["chunks"]),
        embedded=embedded,
        edges=len(edges),
        seconds=time.perf_counter() - started,
    )


class _Rows:
    """The database rows, and the text to embed, for a set of analyzed files."""

    def __init__(self, repo_name: str) -> None:
        self.repo = repo_name
        self.tables: dict[str, list[store.Row]] = {
            name: [] for name in ("files", "symbols", "chunks", "imports", "refs", "attributes")
        }
        self.texts: list[str] = []

    def fill(self, snapshot_id: int, analyzed: Sequence[tuple[TreeEntry, FileAnalysis]]) -> None:
        for entry, analysis in analyzed:
            base = {"snapshot_id": snapshot_id, "path": entry.path}
            self.tables["files"].append(
                {
                    **base,
                    "blob_sha": entry.blob_sha,
                    "language": analysis.language,
                    # Not searchable yet: its points are written after its rows.
                    "state": "pending",
                }
            )
            module = module_name(entry.path)
            by_qualname: dict[str, Symbol] = {}
            for symbol in analysis.symbols:
                by_qualname.setdefault(symbol.qualname, symbol)
                self.tables["symbols"].append(
                    {
                        **base,
                        "name": symbol.name,
                        "qualname": symbol.qualname,
                        "fullname": f"{module}.{symbol.qualname}",
                        "kind": symbol.kind.value,
                        "start_line": symbol.span.start_line,
                        "end_line": symbol.span.end_line,
                        "signature": symbol.signature,
                        "docstring": symbol.docstring,
                        "bases": list(symbol.bases),
                        "decorators": list(symbol.decorators),
                    }
                )
            for item in analysis.imports:
                self.tables["imports"].append(
                    {
                        **base,
                        "module": item.module,
                        "name": item.name,
                        "alias": item.alias,
                        "level": item.level,
                        "line": item.line,
                        "scope": item.scope,
                    }
                )
            for reference in analysis.references:
                self.tables["refs"].append(
                    {
                        **base,
                        "name": reference.name,
                        "kind": reference.kind.value,
                        "line": reference.line,
                        "scope": reference.scope,
                        "receiver": reference.receiver,
                    }
                )
            for attribute in analysis.attributes:
                self.tables["attributes"].append(
                    {
                        **base,
                        "owner": attribute.owner,
                        "name": attribute.name,
                        "holds": attribute.holds,
                    }
                )
            for chunk in analysis.chunks:
                self.tables["chunks"].append(self._chunk_row(snapshot_id, entry.path, chunk))
                owner = by_qualname.get(chunk.symbol) if chunk.symbol else None
                # A part has lost its `def` line; give it back as context.
                signature = owner.signature if owner and chunk.kind is ChunkKind.PART else None
                self.texts.append(
                    searchable_text(
                        entry.path,
                        chunk.symbol,
                        chunk.text,
                        signature,
                        section=chunk.kind is ChunkKind.SECTION,
                    )
                )

    def _chunk_row(self, snapshot_id: int, path: str, chunk: Chunk) -> store.Row:
        return {
            "id": uuid.uuid5(_NAMESPACE, f"{self.repo}:{path}:{chunk.span.start_line}"),
            "snapshot_id": snapshot_id,
            "path": path,
            "start_line": chunk.span.start_line,
            "end_line": chunk.span.end_line,
            "kind": chunk.kind.value,
            "symbol": chunk.symbol,
            "text": chunk.text,
        }


def _upsert_points(
    rows: _Rows,
    snapshot_id: int,
    embedder: Embedder,
    engine: Engine,
    qdrant: QdrantClient,
    collection: str,
    echo: Callable[[str], None],
    progress: Progress = _quiet,
) -> int:
    """Write the search points of the new chunks; returns how many had to be embedded."""
    chunks, texts = rows.tables["chunks"], rows.texts
    # Embed only the texts that were never embedded before, and save each batch
    # as it completes so that an interrupted run loses at most one batch.
    hashes = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
    with engine.connect() as connection:
        known = store.known_embeddings(connection, embedder.name, hashes)
    missing = list(dict.fromkeys(key for key in hashes if key not in known))
    text_by_hash = dict(zip(hashes, texts, strict=True))
    for start in range(0, len(missing), _BATCH):
        progress("embedding code", start, len(missing))
        batch = missing[start : start + _BATCH]
        fresh = dict(
            zip(batch, embedder.embed_documents([text_by_hash[key] for key in batch]), strict=True)
        )
        with engine.begin() as connection:
            store.save_embeddings(connection, embedder.name, fresh)
        echo(f"embedded {min(start + _BATCH, len(missing))}/{len(missing)} new chunks")

    for start in range(0, len(chunks), _BATCH):
        progress("writing the search index", start, len(chunks))
        # Read back a batch at a time. Held all at once, the vectors of a
        # repository of a few thousand files take gigabytes of memory.
        with engine.connect() as connection:
            vectors = store.load_embeddings(
                connection, embedder.name, hashes[start : start + _BATCH]
            )
        points = []
        for row, key, text in zip(
            chunks[start : start + _BATCH],
            hashes[start : start + _BATCH],
            texts[start : start + _BATCH],
            strict=True,
        ):
            indices, values = document_vector(tokenize(text))
            payload = {
                name: row[name]
                for name in ("snapshot_id", "path", "start_line", "end_line", "kind", "symbol")
            }
            points.append(
                models.PointStruct(
                    id=str(row["id"]),
                    vector={
                        DENSE: vectors[key],
                        SPARSE: models.SparseVector(indices=indices, values=values),
                    },
                    payload={
                        **payload,
                        "repo": rows.repo,
                        "test": is_test_path(str(row["path"])),
                    },
                )
            )
        qdrant.upsert(collection, points=points)
    return len(missing)


def rebuild_graph(snapshot_id: int, engine: Engine) -> int:
    """Resolve the reference graph again from what is stored; returns the number of edges.

    It needs no parsing and no embedding, so it takes about a second. That
    makes it cheap to rerun whenever the resolution rules change.
    """
    with engine.begin() as connection:
        edges = _edge_rows(snapshot_id, store.load_graph_inputs(connection, snapshot_id))
        store.replace_edges(connection, snapshot_id, edges)
    return len(edges)


def _edge_rows(
    snapshot_id: int, inputs: Mapping[str, Mapping[str, Sequence[store.Row]]]
) -> list[store.Row]:
    facts = []
    for path in sorted(inputs):
        stored = inputs[path]
        facts.append(
            FileFacts(
                path,
                symbols=[
                    Symbol(
                        name=row["name"],
                        qualname=row["qualname"],
                        kind=SymbolKind(row["kind"]),
                        span=Span(0, 0, row["start_line"], row["end_line"]),
                        signature=row["signature"],
                        bases=tuple(row["bases"]),
                        decorators=tuple(row["decorators"]),
                    )
                    for row in stored["symbols"]
                ],
                imports=[
                    Import(
                        row["module"],
                        row["name"],
                        row["alias"],
                        row["level"],
                        row["line"],
                        row["scope"],
                    )
                    for row in stored["imports"]
                ],
                references=[
                    Reference(
                        row["name"],
                        ReferenceKind(row["kind"]),
                        row["line"],
                        row["scope"],
                        row["receiver"],
                    )
                    for row in stored["refs"]
                ],
                attributes=[
                    Attribute(row["owner"], row["name"], row["holds"])
                    for row in stored["attributes"]
                ],
            )
        )
    return [
        {
            "snapshot_id": snapshot_id,
            "source_path": edge.source[0],
            "source_qualname": edge.source[1],
            "target_path": edge.target[0],
            "target_qualname": edge.target[1],
            "kind": edge.kind,
            "confidence": edge.confidence,
            "line": edge.line,
        }
        for edge in resolve(facts)
    ]
