"""Indexing: one commit of a repository into PostgreSQL and Qdrant."""

from __future__ import annotations

import hashlib
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from qdrant_client import QdrantClient, models
from sqlalchemy import Engine

from codesearch import store
from codesearch.analysis import analyze
from codesearch.domain import Chunk, ChunkKind, FileAnalysis, Symbol
from codesearch.gitrepo import GitRepo, TreeEntry
from codesearch.graph import FileFacts, resolve
from codesearch.languages import detect_language
from codesearch.lexical import document_vector, tokenize
from codesearch.models import Embedder

DENSE = "dense"
SPARSE = "bm25"

_MAX_FILE_BYTES = 1_000_000
_BATCH = 32
# Point ids are derived from what a chunk is, so indexing the same snapshot
# twice addresses the same points instead of piling up duplicates.
_NAMESPACE = uuid.UUID("3b0f1d52-7a52-4c53-9a0b-6f1f0e6d9c11")


@dataclass(frozen=True, slots=True)
class IndexReport:
    snapshot_id: int
    commit_sha: str
    files: int
    symbols: int
    chunks: int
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


def ensure_collection(qdrant: QdrantClient, collection: str, dimension: int) -> None:
    if qdrant.collection_exists(collection):
        vectors = qdrant.get_collection(collection).config.params.vectors
        existing = vectors[DENSE].size if isinstance(vectors, dict) else None
        if existing != dimension:
            raise ValueError(
                f"collection {collection!r} holds {existing}-dimensional vectors but the "
                f"embedding model produces {dimension}; use another collection or recreate it"
            )
        return
    qdrant.create_collection(
        collection_name=collection,
        vectors_config={
            DENSE: models.VectorParams(size=dimension, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for field, schema in (
        ("snapshot_id", models.PayloadSchemaType.INTEGER),
        ("repo", models.PayloadSchemaType.KEYWORD),
    ):
        qdrant.create_payload_index(collection, field_name=field, field_schema=schema)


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
) -> IndexReport:
    started = time.perf_counter()
    git = GitRepo(repo_path)
    commit = git.resolve(rev)

    analyzed: list[tuple[TreeEntry, FileAnalysis]] = []
    with git.blobs() as blobs:
        for entry in git.list_files(commit):
            language = detect_language(entry.path)
            if language is None:
                continue  # neither code with a grammar nor a document
            if entry.size > _MAX_FILE_BYTES:
                continue
            source = blobs.read(entry.blob_sha)
            if b"\0" in source:
                continue  # binary content behind a text-looking name
            analyzed.append((entry, analyze(source, language)))
    echo(f"analyzed {len(analyzed)} files at {commit[:12]}")

    ensure_collection(qdrant, collection, embedder.dimension)

    files: list[store.Row] = []
    symbols: list[store.Row] = []
    chunks: list[store.Row] = []
    texts: list[str] = []
    with engine.begin() as connection:
        snapshot_id = store.create_snapshot(connection, repo_name, commit, embedder.name)
        for entry, analysis in analyzed:
            files.append(
                {
                    "snapshot_id": snapshot_id,
                    "path": entry.path,
                    "blob_sha": entry.blob_sha,
                    "language": analysis.language,
                }
            )
            module = module_name(entry.path)
            by_qualname: dict[str, Symbol] = {}
            for symbol in analysis.symbols:
                by_qualname.setdefault(symbol.qualname, symbol)
                symbols.append(
                    {
                        "snapshot_id": snapshot_id,
                        "path": entry.path,
                        "name": symbol.name,
                        "qualname": symbol.qualname,
                        "fullname": f"{module}.{symbol.qualname}",
                        "kind": symbol.kind.value,
                        "start_line": symbol.span.start_line,
                        "end_line": symbol.span.end_line,
                        "signature": symbol.signature,
                        "docstring": symbol.docstring,
                    }
                )
            for chunk in analysis.chunks:
                chunks.append(_chunk_row(snapshot_id, entry.path, chunk))
                owner = by_qualname.get(chunk.symbol) if chunk.symbol else None
                # A part has lost its `def` line; give it back as context.
                signature = owner.signature if owner and chunk.kind is ChunkKind.PART else None
                texts.append(
                    searchable_text(
                        entry.path,
                        chunk.symbol,
                        chunk.text,
                        signature,
                        section=chunk.kind is ChunkKind.SECTION,
                    )
                )
        store.add_rows(connection, "files", files)
        store.add_rows(connection, "symbols", symbols)
        store.add_rows(connection, "chunks", chunks)
        edges = _edge_rows(snapshot_id, analyzed)
        store.replace_edges(connection, snapshot_id, edges)
    echo(f"resolved {len(edges)} references between definitions")

    # Replace whatever an earlier run left in Qdrant for this exact commit.
    qdrant.delete(
        collection,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(key="repo", match=models.MatchValue(value=repo_name)),
                    models.FieldCondition(key="commit", match=models.MatchValue(value=commit)),
                ]
            )
        ),
    )

    # Embed only the texts that were never embedded before, and save each batch
    # as it completes so that an interrupted run loses at most one batch.
    hashes = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
    with engine.connect() as connection:
        vectors_by_hash = store.load_embeddings(connection, embedder.name, hashes)
    missing = list(dict.fromkeys(h for h in hashes if h not in vectors_by_hash))
    text_by_hash = dict(zip(hashes, texts, strict=True))
    echo(f"{len(hashes) - sum(h in missing for h in hashes)} of {len(hashes)} chunks are cached")
    for start in range(0, len(missing), _BATCH):
        batch_hashes = missing[start : start + _BATCH]
        fresh = dict(
            zip(
                batch_hashes,
                embedder.embed_documents([text_by_hash[h] for h in batch_hashes]),
                strict=True,
            )
        )
        with engine.begin() as connection:
            store.save_embeddings(connection, embedder.name, fresh)
        vectors_by_hash.update(fresh)
        echo(f"embedded {min(start + _BATCH, len(missing))}/{len(missing)} new chunks")

    token_lists = [tokenize(text) for text in texts]
    average_length = sum(map(len, token_lists)) / len(token_lists) if token_lists else 0.0
    for start in range(0, len(chunks), _BATCH):
        batch = slice(start, start + _BATCH)
        points = []
        for row, key, tokens in zip(chunks[batch], hashes[batch], token_lists[batch], strict=True):
            dense = vectors_by_hash[key]
            indices, values = document_vector(tokens, average_length)
            payload = {key: row[key] for key in ("snapshot_id", "path", "start_line", "end_line")}
            payload |= {"kind": row["kind"], "symbol": row["symbol"]}
            payload |= {"repo": repo_name, "commit": commit}
            points.append(
                models.PointStruct(
                    id=str(row["id"]),
                    vector={
                        DENSE: dense,
                        SPARSE: models.SparseVector(indices=indices, values=values),
                    },
                    payload=payload,
                )
            )
        qdrant.upsert(collection, points=points)

    return IndexReport(
        snapshot_id=snapshot_id,
        commit_sha=commit,
        files=len(files),
        symbols=len(symbols),
        chunks=len(chunks),
        seconds=time.perf_counter() - started,
    )


def build_graph(repo_path: Path, snapshot: store.Snapshot, engine: Engine) -> int:
    """Resolve the reference graph of an indexed snapshot again; returns the number of edges.

    It needs no embedding and no search index, only parsing, so it takes
    seconds. That makes it cheap to rerun whenever the resolution rules change.
    """
    git = GitRepo(repo_path)
    analyzed: list[tuple[TreeEntry, FileAnalysis]] = []
    with git.blobs() as blobs:
        for entry in git.list_files(snapshot.commit_sha):
            language = detect_language(entry.path)
            if language is not None and entry.size <= _MAX_FILE_BYTES:
                analyzed.append((entry, analyze(blobs.read(entry.blob_sha), language)))
    rows = _edge_rows(snapshot.id, analyzed)
    with engine.begin() as connection:
        store.replace_edges(connection, snapshot.id, rows)
    return len(rows)


def _edge_rows(snapshot_id: int, analyzed: list[tuple[TreeEntry, FileAnalysis]]) -> list[store.Row]:
    facts = [
        FileFacts(entry.path, analysis.symbols, analysis.imports, analysis.references)
        for entry, analysis in analyzed
        if analysis.references or analysis.symbols
    ]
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


def _chunk_row(snapshot_id: int, path: str, chunk: Chunk) -> store.Row:
    key = f"{snapshot_id}:{path}:{chunk.span.start_line}"
    return {
        "id": uuid.uuid5(_NAMESPACE, key),
        "snapshot_id": snapshot_id,
        "path": path,
        "start_line": chunk.span.start_line,
        "end_line": chunk.span.end_line,
        "kind": chunk.kind.value,
        "symbol": chunk.symbol,
        "text": chunk.text,
    }
