"""Command-line entry point."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from codesearch.analysis import analyze
from codesearch.chunking import DEFAULT_CHUNKING, ChunkingConfig
from codesearch.gitrepo import GitError, GitRepo
from codesearch.languages import detect_language

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Structure-aware search over git repositories.",
)

RepoArgument = Annotated[Path, typer.Argument(help="Path to a local git repository.")]
RevOption = Annotated[str, typer.Option(help="Commit, branch or tag to read from.")]
WeightOption = Annotated[
    int, typer.Option(min=1, help="Chunk size budget, in non-whitespace bytes.")
]


@app.command("inspect")
def inspect_file(
    repo: RepoArgument,
    path: Annotated[str, typer.Argument(help="File path inside the repository.")],
    rev: RevOption = "HEAD",
    max_weight: WeightOption = DEFAULT_CHUNKING.max_weight,
) -> None:
    """Show the symbols, imports and chunks extracted from one file."""
    try:
        git = GitRepo(repo)
        commit = git.resolve(rev)
        entry = next((e for e in git.list_files(commit) if e.path == path), None)
        if entry is None:
            raise GitError(f"{path} does not exist at {commit[:12]}")
        with git.blobs() as blobs:
            source = blobs.read(entry.blob_sha)
    except GitError as error:
        _fail(str(error))

    result = analyze(source, detect_language(path), ChunkingConfig(max_weight=max_weight))
    typer.echo(f"{path} @ {commit[:12]}  blob {entry.blob_sha[:12]}  language {result.language}")
    if result.has_syntax_errors:
        typer.echo("note: the file has syntax errors; extraction is best-effort")

    typer.echo(f"\nSymbols ({len(result.symbols)})")
    for symbol in result.symbols:
        lines = f"{symbol.span.start_line}-{symbol.span.end_line}"
        typer.echo(
            f"  {lines:>11}  {symbol.kind.value:<8}  {symbol.qualname}  |  {symbol.signature}"
        )

    typer.echo(f"\nImports ({len(result.imports)})")
    for item in result.imports:
        target = "." * item.level + item.module
        if item.name is not None:
            target = f"{target}:{item.name}"
        bound = item.bound_name or "*"
        scope = f"  (in {item.scope})" if item.scope else ""
        typer.echo(f"  {item.line:>11}  {bound} <- {target}{scope}")

    typer.echo(f"\nChunks ({len(result.chunks)})")
    for chunk in result.chunks:
        lines = f"{chunk.span.start_line}-{chunk.span.end_line}"
        typer.echo(f"  {lines:>11}  {chunk.kind.value:<10}  {chunk.symbol or '-'}")


@app.command()
def stats(
    repo: RepoArgument,
    rev: RevOption = "HEAD",
    max_weight: WeightOption = DEFAULT_CHUNKING.max_weight,
) -> None:
    """Analyze every supported file of a commit and report totals."""
    config = ChunkingConfig(max_weight=max_weight)
    symbols: Counter[str] = Counter()
    chunks: Counter[str] = Counter()
    analyzed = skipped = with_errors = total_bytes = 0
    started = time.perf_counter()
    try:
        git = GitRepo(repo)
        commit = git.resolve(rev)
        with git.blobs() as blobs:
            for entry in git.list_files(commit):
                language = detect_language(entry.path)
                if language is None:
                    skipped += 1
                    continue
                result = analyze(blobs.read(entry.blob_sha), language, config)
                analyzed += 1
                total_bytes += entry.size
                with_errors += result.has_syntax_errors
                symbols.update(symbol.kind.value for symbol in result.symbols)
                chunks.update(chunk.kind.value for chunk in result.chunks)
    except GitError as error:
        _fail(str(error))
    elapsed = time.perf_counter() - started

    typer.echo(f"commit   {commit}")
    typer.echo(
        f"files    {analyzed} analyzed, {skipped} without a grammar, "
        f"{with_errors} with syntax errors"
    )
    typer.echo(f"symbols  {symbols.total()}  {_breakdown(symbols)}")
    typer.echo(f"chunks   {chunks.total()}  {_breakdown(chunks)}")
    megabytes = total_bytes / 1_000_000
    rate = megabytes / elapsed if elapsed > 0 else 0.0
    typer.echo(f"time     {elapsed:.2f}s for {megabytes:.2f} MB ({rate:.1f} MB/s)")


def _breakdown(counter: Counter[str]) -> str:
    return "(" + ", ".join(f"{name} {count}" for name, count in sorted(counter.items())) + ")"


def _fail(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code=1)
