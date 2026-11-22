"""Command-line entry point."""

from __future__ import annotations

import socket
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer
import uvicorn

from codesearch.analysis import analyze
from codesearch.chunking import DEFAULT_CHUNKING, ChunkingConfig
from codesearch.gitrepo import GitError, GitRepo
from codesearch.languages import detect_language

if TYPE_CHECKING:
    from codesearch.answering import Source
    from codesearch.evaluation import Chain, ChainResult, ChainTargets, Gathered
    from codesearch.indexer import Progress
    from codesearch.llm import ChatModel
    from codesearch.models import LocalEmbedder
    from codesearch.repositories import Context as RepositoryContext
    from codesearch.search import Followed, HistorySearcher, Searcher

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


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Address to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535, help="Port to listen on.")] = 8000,
) -> None:
    """Run the web page and the HTTP API."""
    shown = "127.0.0.1" if host == "0.0.0.0" else host
    typer.echo(f"Open http://{shown}:{port}")
    if shown == "127.0.0.1" and _answers_on_ipv6(port):
        typer.echo(
            f"note: another program answers on localhost:{port}. "
            "Use the address above, not localhost."
        )
    uvicorn.run("codesearch.api:app", host=host, port=port)


def _answers_on_ipv6(port: int) -> bool:
    """Whether something listens on ``[::1]:port``, where browsers may send ``localhost``."""
    try:
        with socket.create_connection(("::1", port), timeout=0.3):
            return True
    except OSError:
        return False


@app.command()
def device() -> None:
    """Say where the models will run, and prove that a GPU works if there is one."""
    import torch

    from codesearch.config import get_settings
    from codesearch.models import DeviceUnavailableError, resolve_device

    wanted = get_settings().device
    built_for = torch.version.cuda or "none (a CPU-only build)"
    typer.echo(f"PyTorch {torch.__version__}, CUDA it was built for: {built_for}")
    if torch.cuda.is_available():
        free, total = (amount / 2**30 for amount in torch.cuda.mem_get_info(0))
        typer.echo(f"GPU: {torch.cuda.get_device_name(0)}, {free:.1f} of {total:.1f} GB free")
    else:
        typer.echo("GPU: none that this PyTorch can use")
    try:
        chosen = resolve_device(wanted)
        if chosen == "cuda":
            # A driver too old for this build can list the GPU and still fail
            # on the first real operation, so do one.
            torch.ones(1024, device="cuda").sum().item()
    except (DeviceUnavailableError, RuntimeError) as error:
        _fail(str(error))
    typer.echo(f"models will run on: {chosen}  (CODESEARCH_DEVICE={wanted})")


# The commands below import their dependencies when they run. Loading the
# model libraries takes seconds, and `inspect` or `--help` should not pay for it.

NameOption = Annotated[str, typer.Option("--repo", help="Name the repository is indexed under.")]
_MODES = ("symbol", "keyword", "semantic", "hybrid", "rerank")
_EXPLAIN_SOURCES = 10
# How much of a commit `changes` prints under its subject line.
_SHOWN_FILES = 4
_SHOWN_NAMES = 4


@app.command()
def index(
    repo: RepoArgument,
    name: NameOption,
    rev: RevOption = "HEAD",
    full: Annotated[
        bool, typer.Option("--full", help="Rebuild everything instead of only what changed.")
    ] = False,
) -> None:
    """Bring a repository's index to a commit, processing only the files that changed."""
    from qdrant_client import QdrantClient

    from codesearch import store
    from codesearch.config import get_settings
    from codesearch.indexer import index_repository

    settings = get_settings()
    embedder = _load_embedder(settings.embedding_model)
    try:
        report = index_repository(
            repo,
            rev,
            name,
            embedder=embedder,
            engine=store.get_engine(),
            qdrant=QdrantClient(url=settings.qdrant_url),
            collection=settings.qdrant_collection,
            echo=typer.echo,
            full=full,
        )
    except (GitError, store.RepositoryBusyError) as error:
        _fail(str(error))
    typer.echo(
        f"index at {report.commit_sha[:12]}: {report.files} files "
        f"({report.analyzed} processed, {report.removed} removed), "
        f"{report.chunks} chunks written ({report.embedded} embedded), "
        f"{report.edges} graph edges, in {report.seconds:.1f}s"
    )


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="A name, or a question in plain words.")],
    name: NameOption,
    mode: Annotated[
        str, typer.Option(help="symbol, keyword, semantic, hybrid or rerank.")
    ] = "rerank",
    limit: Annotated[int, typer.Option(min=1, max=50)] = 10,
) -> None:
    """Search an indexed repository."""
    _check_mode(mode)  # before loading the models, which takes a while
    searcher = _open_searcher(name, with_reranker=mode == "rerank")
    modes = {
        "symbol": searcher.symbol,
        "keyword": searcher.keyword,
        "semantic": searcher.semantic,
        "hybrid": searcher.hybrid,
        "rerank": lambda text, limit: searcher.hybrid(text, limit, rerank=True),
    }
    for hit in modes[mode](query, limit):
        location = f"{hit.path}:{hit.start_line}-{hit.end_line}"
        typer.echo(f"{hit.score:8.3f}  {location:<44}  {hit.symbol or '-'}")


@app.command("eval")
def evaluate_benchmark(
    benchmark: Annotated[Path, typer.Argument(help="TOML file of questions and expected sources.")],
    name: NameOption,
    rerank: Annotated[
        bool, typer.Option(help="Also measure hybrid search with the reranker.")
    ] = True,
    output: Annotated[Path | None, typer.Option(help="Write the report to this file.")] = None,
) -> None:
    """Measure every search mode against a benchmark."""
    from codesearch import store
    from codesearch.evaluation import (
        Search,
        evaluate,
        load_questions,
        render_ranks,
        render_report,
        resolve_targets,
    )

    questions = load_questions(benchmark)
    searcher = _open_searcher(name, with_reranker=rerank)
    with store.get_engine().connect() as connection:
        snapshot = store.find_snapshot(connection, name)
        assert snapshot is not None
        try:
            targets = {q.id: resolve_targets(connection, snapshot.id, q) for q in questions}
        except ValueError as error:
            _fail(f"the benchmark does not match the index: {error}")

    modes: dict[str, Search] = {
        "symbol": searcher.symbol,
        "keyword": searcher.keyword,
        "semantic": searcher.semantic,
        "hybrid": searcher.hybrid,
    }
    if rerank:
        modes["hybrid + rerank"] = lambda text: searcher.hybrid(text, rerank=True)
    results = evaluate(questions, targets, modes, echo=typer.echo)
    report = render_report(f"{name} at {snapshot.commit_sha[:12]}", questions, results)
    typer.echo("\n" + report)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")
        output.with_suffix(".jsonl").write_text(render_ranks(questions, results), encoding="utf-8")


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="A question about the repository.")],
    name: NameOption,
    sources: Annotated[
        int, typer.Option(min=1, max=20, help="How many search results the model is given.")
    ] = 8,
) -> None:
    """Answer a question about an indexed repository, citing file and lines."""
    from codesearch import store
    from codesearch.answering import number_sources

    # Before the search, which takes a while and would be for nothing without a model.
    model = _answer_model()
    hits, followed = _open_searcher(name, with_reranker=True).sources(question, sources)
    with store.get_engine().connect() as connection:
        rows = store.fetch_chunks(connection, [hit.chunk_id for hit in hits])
    hits = [hit for hit in hits if hit.chunk_id in rows]  # see Searcher._rerank
    numbered = number_sources(hits, [str(rows[hit.chunk_id]["text"]) for hit in hits])

    typer.echo(_answer(question, numbered, followed, model))


def _answer(
    question: str,
    numbered: Sequence[Source],
    followed: Followed | None = None,
    model: ChatModel | None = None,
) -> str:
    """Ask the model and format its answer with the sources it cites.

    ``followed`` says which of the first sources came from following calls.
    """
    from codesearch import llm
    from codesearch.answering import answer_question
    from codesearch.search import Followed

    model = model or _answer_model()
    try:
        answer = answer_question(question, numbered, model=model, followed=followed or Followed())
    except llm.ModelError as error:
        _fail(str(error))

    lines = [answer.text, ""]
    if not answer.answered:
        lines.append("note: the sources did not support a full answer")
    if answer.rejected:
        lines.append(f"note: dropped citations that match no source: {list(answer.rejected)}")
    if answer.citations:
        lines.append("Sources")
        for source in answer.citations:
            hit = source.hit
            location = f"{hit.path}:{hit.start_line}-{hit.end_line}"
            lines.append(f"  [{source.number}] {location}  {hit.symbol or ''}".rstrip())
        lines.append("")
    lines.append(f"{answer.model}, {answer.input_tokens} tokens in, {answer.output_tokens} out")
    return "\n".join(lines)


@app.command()
def impact(
    symbol: Annotated[
        str, typer.Argument(help="A definition: `Client.send`, `get_environment_proxies`.")
    ],
    name: NameOption,
    depth: Annotated[
        int, typer.Option(min=1, max=10, help="How many steps of callers to follow.")
    ] = 3,
    rebuild: Annotated[
        bool, typer.Option("--rebuild", help="Resolve the graph again from the stored references.")
    ] = False,
    explain: Annotated[
        bool, typer.Option("--explain", help="Have the model explain the impact (paid API call).")
    ] = False,
) -> None:
    """List what uses a definition, directly or through other definitions.

    With --depth 1 this answers "who uses this?"; deeper, "what could break if I change it?".
    """
    from codesearch import store
    from codesearch.graph import Edge, dependents
    from codesearch.indexer import rebuild_graph

    engine = store.get_engine()
    with engine.connect() as connection:
        snapshot = store.find_snapshot(connection, name)
    if snapshot is None:
        _fail(f"{name!r} is not indexed")
    if rebuild:
        typer.echo(f"resolved {rebuild_graph(snapshot.id, engine)} references")
    with engine.connect() as connection:
        targets = store.find_definitions(connection, snapshot.id, symbol)
        rows = store.load_edges(connection, snapshot.id)
    if not targets:
        _fail(f"no definition named {symbol!r}")
    files = sorted({path for path, _ in targets})
    if len(files) > 1:
        typer.echo(f"note: {symbol!r} is defined in {len(files)} files; all are included: {files}")

    edges = [
        Edge(
            (row["source_path"], row["source_qualname"]),
            (row["target_path"], row["target_qualname"]),
            row["kind"],
            row["confidence"],
            row["line"],
        )
        for row in rows
    ]
    found = dependents(edges, targets, depth)
    if not found:
        typer.echo("nothing in the repository was found to use it")
    for item in found:
        path, qualname = item.node
        via = f"  via {item.via[1]}" if item.depth > 1 else ""
        typer.echo(f"  {item.depth}  {item.confidence:<9}  {path}::{qualname}{via}")
    guesses = sum(item.confidence == "name" for item in found)
    if guesses:
        typer.echo(f"{guesses} of {len(found)} rest on a name match alone and may be wrong")

    if explain and found:
        from codesearch.answering import number_sources
        from codesearch.search import Hit

        # The definition itself, then its nearest users: as many as fit a readable prompt.
        nearest = found[: _EXPLAIN_SOURCES - 1]
        with engine.connect() as connection:
            span = store.find_symbol_span(connection, snapshot.id, *targets[0])
            # For each user, the chunk around the line that uses the target: a long
            # function is split into parts, and only one of them holds the call.
            locations = [
                (targets[0][0], span[0] if span else 1),
                *((item.node[0], item.line) for item in nearest),
            ]
            chunks = store.chunks_at(connection, snapshot.id, locations)
        hits = [
            Hit(
                c["chunk_id"],
                c["path"],
                c["start_line"],
                c["end_line"],
                c["kind"],
                c["symbol"],
                0.0,
            )
            for c in chunks
        ]
        question = (
            f"Source 1 defines `{symbol}`. The other sources are code that uses it, directly or "
            f"through another function. What does each of them rely on, and what could break "
            f"in them if `{symbol}` changed its behaviour, its arguments or its return value?"
        )
        typer.echo()
        typer.echo(_answer(question, number_sources(hits, [str(c["text"]) for c in chunks])))


@app.command("eval-graph")
def evaluate_graph(
    repo: RepoArgument,
    output: Annotated[Path | None, typer.Option(help="Write the report to this file.")] = None,
) -> None:
    """Compare the reference graph with Jedi, on the commit that is checked out.

    Jedi follows imports by reading files from disk, so the working tree has to
    be at the commit being checked.
    """
    from codesearch.graph import FileFacts
    from codesearch.graphcheck import check_against_jedi, render_graph_check

    try:
        git = GitRepo(repo)
        commit = git.resolve("HEAD")
        facts: list[FileFacts] = []
        sources: dict[str, str] = {}
        with git.blobs() as blobs:
            for entry in git.list_files(commit):
                if detect_language(entry.path) != "python":
                    continue
                data = blobs.read(entry.blob_sha)
                found = analyze(data, "python")
                facts.append(
                    FileFacts(
                        entry.path,
                        found.symbols,
                        found.imports,
                        found.references,
                        found.attributes,
                    )
                )
                sources[entry.path] = data.decode("utf-8", errors="replace")
    except GitError as error:
        _fail(str(error))

    check = check_against_jedi(repo.resolve(), facts, sources)
    title = f"Reference graph of {repo.resolve().name} at {commit[:12]}, checked against Jedi"
    report = render_graph_check(title, check)
    typer.echo(report)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")


@app.command("eval-answers")
def evaluate_answer_quality(
    benchmark: Annotated[Path, typer.Argument(help="TOML file of questions and expected sources.")],
    name: NameOption,
    output: Annotated[
        Path, typer.Option(help="Report file; a .jsonl with every record goes next to it.")
    ],
    sources: Annotated[int, typer.Option(min=1, max=20)] = 8,
    resume: Annotated[
        bool, typer.Option(help="Keep the answers an interrupted run already recorded.")
    ] = True,
) -> None:
    """Have the model answer every question of a benchmark and check what it cites.

    This asks the answer model once per question: paid with Claude, slow with
    a local model. A run that was interrupted continues where it stopped.
    """
    import dataclasses
    import gc
    import json

    from codesearch import llm, store
    from codesearch.answering import Answer, answer_question, number_sources
    from codesearch.evaluation import (
        AnswerRecord,
        evaluate_answers,
        load_gathered,
        load_questions,
        render_answer_report,
        resolve_targets,
        save_gathered,
    )
    from codesearch.search import Followed

    model = _answer_model()
    questions = load_questions(benchmark)
    log_path = output.with_suffix(".jsonl")
    # What an earlier run of the same benchmark with the same model already
    # answered is kept: an hour of answers must not be lost to a closed window.
    done: list[AnswerRecord] = []
    if resume and log_path.exists():
        known = {question.id for question in questions}
        for line in log_path.read_text(encoding="utf-8").splitlines():
            fields = json.loads(line)
            if fields["id"] in known and fields.get("model") == model.name:
                done.append(AnswerRecord(**{**fields, "cited": tuple(fields["cited"])}))
    answered = {record.id for record in done}
    pending = [question for question in questions if question.id not in answered]
    typer.echo(f"{len(done)} answers kept from an earlier run, {len(pending)} to ask")

    engine = store.get_engine()
    with engine.connect() as connection:
        snapshot = store.find_snapshot(connection, name)
        if snapshot is None:
            _fail(f"{name!r} is not indexed")
        targets = {q.id: resolve_targets(connection, snapshot.id, q) for q in questions}

    # Every question's sources are gathered first, kept on disk, and the answers
    # asked for afterwards. The search models and a local answer model are then
    # never in memory together, which on a laptop they do not fit, and a run
    # that is interrupted does not search again.
    sources_path = output.with_name(f"{output.stem}-sources.json")
    key = f"{snapshot.commit_sha} {sources}"
    stored = load_gathered(sources_path, key) if resume else {}
    unsearched = [question for question in pending if question.id not in stored]
    if unsearched:
        searcher = _open_searcher(name, with_reranker=True)
        for question in unsearched:
            # The same sources `ask` gives the model, calls followed included.
            hits, followed = searcher.sources(question.text, sources)
            with engine.connect() as connection:
                rows = store.fetch_chunks(connection, [hit.chunk_id for hit in hits])
            texts = [str(rows[hit.chunk_id]["text"]) for hit in hits]
            stored[question.id] = (number_sources(hits, texts), followed)
        output.parent.mkdir(parents=True, exist_ok=True)
        save_gathered(sources_path, key, stored)
        del searcher
        gc.collect()
    gathered = {question.text: stored[question.id][0] for question in pending}
    chains = {question.text: stored[question.id][1] for question in pending}
    typer.echo(f"sources ready for {len(gathered)} questions; asking {model.name}")

    unasked: list[str] = []

    def answer(question: str, given: Sequence[Source]) -> Answer | None:
        try:
            followed = chains.get(question, Followed())
            return answer_question(question, given, model=model, followed=followed)
        except llm.ModelError as error:
            # One failed call must not lose an hour of work, and is not an
            # answer either: say so, go on, and let the next run ask again.
            typer.echo(f"could not ask: {error}")
            unasked.append(question)
            return None

    output.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a" if done else "w", encoding="utf-8") as log:

        def keep(record: AnswerRecord) -> None:
            log.write(json.dumps({**dataclasses.asdict(record), "model": model.name}) + "\n")
            log.flush()
            state = "cited correctly" if record.cited_correctly else "NOT cited correctly"
            typer.echo(f"{record.id}: {state}")

        records = done + evaluate_answers(pending, targets, gathered.__getitem__, answer, keep)
    if unasked:
        typer.echo(f"{len(unasked)} questions could not be asked; run this again to ask them")

    order = {question.id: position for position, question in enumerate(questions)}
    records.sort(key=lambda record: order[record.id])
    report = render_answer_report(
        f"Answers for {name} at {snapshot.commit_sha[:12]} ({model.name})",
        records,
        input_price=model.cost(1_000_000, 0),
        output_price=model.cost(0, 1_000_000),
    )
    typer.echo("\n" + report)
    output.write_text(report, encoding="utf-8")


@app.command()
def history(
    repo: RepoArgument,
    name: NameOption,
    rev: RevOption = "HEAD",
    use_github: Annotated[
        bool, typer.Option("--github/--no-github", help="Also read issues and pull requests.")
    ] = True,
    full: Annotated[
        bool, typer.Option("--full", help="Read every commit again instead of only the new ones.")
    ] = False,
) -> None:
    """Read a repository's commits, pull requests and issues up to a commit."""
    from qdrant_client import QdrantClient

    from codesearch import store
    from codesearch.config import get_settings
    from codesearch.history import update_history

    settings = get_settings()
    embedder = _load_embedder(settings.embedding_model)
    token = settings.github_token
    try:
        report = update_history(
            repo,
            rev,
            name,
            embedder=embedder,
            engine=store.get_engine(),
            qdrant=QdrantClient(url=settings.qdrant_url),
            collection=settings.qdrant_history_collection,
            use_github=use_github,
            token=token.get_secret_value() if token else None,
            full=full,
            echo=typer.echo,
        )
    except (GitError, store.RepositoryBusyError) as error:
        _fail(str(error))
    typer.echo(
        f"history at {report.head_sha[:12]}: {report.commits} commits ({report.added} new), "
        f"{report.issues} issues and pull requests ({report.fetched} fetched), "
        f"{report.written} commits indexed ({report.embedded} embedded), "
        f"in {report.seconds:.1f}s"
    )
    typer.echo(f"GitHub: {report.github}")


@app.command()
def add(
    url: Annotated[str, typer.Argument(help="The repository's https address.")],
    name: Annotated[
        str | None,
        typer.Option("--repo", help="Name to index it under; the last part of the address."),
    ] = None,
) -> None:
    """Clone a repository from its address, index its code and read its history.

    What the page's "Add a repository" does, in the terminal.
    """
    from codesearch import repositories, store

    context = _repository_context()
    try:
        url, name, target = repositories.prepare_add(context, url, name)
        typer.echo(f"adding {name} from {url} into {target}")
        typer.echo(repositories.add(context, url, name, target, _progress_printer()))
    except (repositories.RepositoryError, GitError, store.RepositoryBusyError) as error:
        _fail(str(error))


@app.command()
def update(
    name: Annotated[str, typer.Argument(help="Name the repository is indexed under.")],
) -> None:
    """Fetch what is new in a repository, then bring its index and its history up to it."""
    from codesearch import repositories, store

    context = _repository_context()
    try:
        typer.echo(repositories.update(context, name, _progress_printer()))
    except (repositories.RepositoryError, GitError, store.RepositoryBusyError) as error:
        _fail(str(error))


@app.command()
def remove(
    name: Annotated[str, typer.Argument(help="Name the repository is indexed under.")],
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Delete a repository's index and history, and its clone if it is under the repositories."""
    from codesearch import repositories, store

    context = _repository_context()
    try:
        repositories.known(context, name)
        if not yes:
            typer.confirm(f"Remove {name}? Its index and history are deleted.", abort=True)
        typer.echo(repositories.remove(context, name, _progress_printer()))
    except (repositories.RepositoryError, GitError, store.RepositoryBusyError) as error:
        _fail(str(error))


@app.command()
def changes(
    query: Annotated[
        str, typer.Argument(help="A question about a change, or the name of a definition or file.")
    ],
    name: NameOption,
    mode: Annotated[
        str, typer.Option(help="symbol, keyword, semantic, hybrid or rerank.")
    ] = "rerank",
    limit: Annotated[int, typer.Option(min=1, max=50)] = 10,
) -> None:
    """Find the commits and pull requests that made a change.

    A question in plain words is searched for; a bare name such as
    `Client.send` lists the commits that changed that definition, newest first.
    """
    from codesearch import store

    _check_mode(mode)
    searcher = _open_history_searcher(name, with_reranker=mode == "rerank")
    modes = {
        "symbol": searcher.symbol,
        "keyword": searcher.keyword,
        "semantic": searcher.semantic,
        "hybrid": searcher.hybrid,
        "rerank": lambda text, limit: searcher.hybrid(text, limit, rerank=True),
    }
    hits = modes[mode](query, limit)
    if not hits:
        typer.echo("no commit found")
    with store.get_engine().connect() as connection:
        shas = [hit.sha for hit in hits]
        rows = store.fetch_commits(connection, name, shas)
        changed = store.load_commit_changes(connection, name, shas)
    for hit in hits:
        row = rows[hit.sha]
        typer.echo(
            f"{hit.score:8.3f}  {hit.sha[:10]}  {row['authored_at']:%Y-%m-%d}  {row['subject']}"
        )
        if row["pr_url"]:
            typer.echo(f"{'':10}{row['pr_url']}")
        for path, names in list(changed.get(hit.sha, {}).items())[:_SHOWN_FILES]:
            shown = ", ".join(names[:_SHOWN_NAMES])
            more = f" (+{len(names) - _SHOWN_NAMES} more)" if len(names) > _SHOWN_NAMES else ""
            typer.echo(f"{'':10}{path}{': ' + shown + more if names else ''}")
        hidden = len(changed.get(hit.sha, {})) - _SHOWN_FILES
        if hidden > 0:
            typer.echo(f"{'':10}and {hidden} more files")


@app.command("eval-chains")
def evaluate_chains_benchmark(
    benchmark: Annotated[
        Path, typer.Argument(help="TOML file of questions about chains of calls.")
    ],
    name: NameOption,
    sources: Annotated[
        int, typer.Option(min=3, max=20, help="How many sources an answer is written from.")
    ] = 8,
    output: Annotated[Path | None, typer.Option(help="Write the report to this file.")] = None,
    answers: Annotated[
        bool,
        typer.Option(
            "--answers",
            help="Also have the answer model answer every question, and check what it cites. "
            "Needs --output; a run that was interrupted continues where it stopped.",
        ),
    ] = False,
    resume: Annotated[
        bool,
        typer.Option(help="Keep the sources and the answers an interrupted run already recorded."),
    ] = True,
) -> None:
    """Measure whether the sources of an answer hold the calls a question asks about."""
    import dataclasses
    import gc
    import json

    from codesearch import llm
    from codesearch.answering import answer_question
    from codesearch.evaluation import (
        ChainAnswer,
        chain_coverage,
        load_chains,
        load_gathered,
        render_chain_answers,
        render_chain_records,
        render_chain_report,
        save_gathered,
    )

    if answers and output is None:
        _fail("--answers needs --output, to keep the answers as they are written")
    chains = load_chains(benchmark)
    model = _answer_model() if answers else None
    done: list[ChainAnswer] = []
    log_path = Path()
    if model is not None and output is not None:
        slug = model.name.replace(":", "-")
        log_path = output.with_name(f"{output.stem}-answers-{slug}.jsonl")
        if resume and log_path.exists():
            known = {chain.id for chain in chains}
            for line in log_path.read_text(encoding="utf-8").splitlines():
                fields = json.loads(line)
                if fields["id"] in known:
                    done.append(ChainAnswer(**fields))
    kept = {record.id for record in done}
    pending = [chain for chain in chains if model is not None and chain.id not in kept]

    commit, targets = _chain_targets(name, chains)
    key = f"{commit} {sources}"
    given: Gathered = {}
    if model is not None and output is not None and resume:
        given = load_gathered(output.with_name(f"{output.stem}-sources.json"), key)
    if model is None or any(chain.id not in given for chain in pending):
        # The search models are used and let go of inside this call. What each
        # answer is written from is gathered there too, before the answer model
        # is loaded: on a laptop the two do not fit in memory together.
        results, given = _search_chains(name, chains, targets, sources, chains if model else [])
        gc.collect()
        title = f"Chains of calls in {name} at {commit[:12]}"
        report = render_chain_report(title, chains, sources, results)
        typer.echo("\n" + report)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(report, encoding="utf-8")
            output.with_suffix(".jsonl").write_text(
                render_chain_records(chains, results), encoding="utf-8"
            )
            if model is not None:
                save_gathered(output.with_name(f"{output.stem}-sources.json"), key, given)
    else:
        typer.echo(
            "the sources of every question are kept from an earlier run: not searching again"
        )
    if model is None or output is None:
        return

    typer.echo(f"{len(done)} answers kept from an earlier run, {len(pending)} to ask {model.name}")
    records = list(done)
    with log_path.open("a" if done else "w", encoding="utf-8") as log:
        for chain in pending:
            numbered, followed = given[chain.id]
            try:
                answer = answer_question(chain.text, numbered, model=model, followed=followed)
            except llm.ModelError as error:
                typer.echo(f"{chain.id}: {error}")
                continue  # asked again by the next run
            record = ChainAnswer(
                id=chain.id,
                category=chain.category,
                given=chain_coverage([source.hit for source in numbered], targets[chain.id]),
                answered=answer.answered,
                cited=chain_coverage(
                    [source.hit for source in answer.citations], targets[chain.id]
                ),
                model=model.name,
                input_tokens=answer.input_tokens,
                output_tokens=answer.output_tokens,
                text=answer.text,
            )
            records.append(record)
            log.write(json.dumps(dataclasses.asdict(record)) + "\n")
            log.flush()
            typer.echo(f"{chain.id}: cites {record.cited:.0%} of what it needs")
    order = {chain.id: position for position, chain in enumerate(chains)}
    records.sort(key=lambda record: order[record.id])
    section = render_chain_answers(model.name, records, chains)
    typer.echo("\n" + section)
    log_path.with_suffix(".md").write_text(section, encoding="utf-8")


def _chain_targets(name: str, chains: Sequence[Chain]) -> tuple[str, dict[str, ChainTargets]]:
    """The indexed commit, and where in it the definitions each chain question needs are."""
    from codesearch import store
    from codesearch.evaluation import resolve_chain_targets

    with store.get_engine().connect() as connection:
        snapshot = store.find_snapshot(connection, name)
        if snapshot is None:
            _fail(f"{name!r} is not indexed; run `codesearch index <path> --repo {name}`")
        try:
            targets = {c.id: resolve_chain_targets(connection, snapshot.id, c) for c in chains}
        except ValueError as error:
            _fail(f"the benchmark does not match the index: {error}")
    return snapshot.commit_sha, targets


def _search_chains(
    name: str,
    chains: Sequence[Chain],
    targets: Mapping[str, ChainTargets],
    sources: int,
    to_answer: Sequence[Chain],
) -> tuple[dict[str, ChainResult], Gathered]:
    """Measure the sources of every chain question, and gather those of the ones to answer."""
    from codesearch import store
    from codesearch.answering import number_sources
    from codesearch.evaluation import Search, evaluate_chains
    from codesearch.search import Hit

    searcher = _open_searcher(name, with_reranker=True)
    engine = store.get_engine()

    # Both ways start from the same reranked search, which is the slow part: do it once.
    searched: dict[str, list[Hit]] = {}

    def search(text: str) -> list[Hit]:
        if text not in searched:
            searched[text] = searcher.hybrid(text, sources, rerank=True)
        return searched[text]

    modes: dict[str, Search] = {
        "search": search,
        "search, then the calls from or between what the question names": lambda text: (
            searcher.with_calls(text, search(text), sources)[0]
        ),
    }
    results = evaluate_chains(chains, targets, modes, echo=typer.echo)
    given: Gathered = {}
    for chain in to_answer:
        hits, followed = searcher.with_calls(chain.text, search(chain.text), sources)
        with engine.connect() as connection:
            rows = store.fetch_chunks(connection, [hit.chunk_id for hit in hits])
        texts = [str(rows[hit.chunk_id]["text"]) for hit in hits]
        given[chain.id] = (number_sources(hits, texts), followed)
    return results, given


@app.command("eval-history")
def evaluate_history_benchmark(
    benchmark: Annotated[
        Path, typer.Argument(help="TOML file of questions and the pull requests that answer them.")
    ],
    name: NameOption,
    rerank: Annotated[
        bool, typer.Option(help="Also measure hybrid search with the reranker.")
    ] = True,
    output: Annotated[Path | None, typer.Option(help="Write the report to this file.")] = None,
) -> None:
    """Measure history search: does a question about a change find the commit that made it?"""
    from codesearch import store
    from codesearch.evaluation import (
        HistorySearch,
        evaluate_history,
        load_questions,
        render_ranks,
        render_report,
        resolve_commit_targets,
    )

    questions = load_questions(benchmark)
    searcher = _open_history_searcher(name, with_reranker=rerank)
    with store.get_engine().connect() as connection:
        state = store.history_state(connection, name)
        assert state is not None
        try:
            targets = {q.id: resolve_commit_targets(connection, name, q) for q in questions}
        except ValueError as error:
            _fail(f"the benchmark does not match the stored history: {error}")

    modes: dict[str, HistorySearch] = {
        "keyword": searcher.keyword,
        "semantic": searcher.semantic,
        "hybrid": searcher.hybrid,
    }
    if rerank:
        modes["hybrid + rerank"] = lambda text: searcher.hybrid(text, rerank=True)
    results = evaluate_history(questions, targets, modes, echo=typer.echo)
    report = render_report(f"History of {name} up to {state.head_sha[:12]}", questions, results)
    typer.echo("\n" + report)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")
        output.with_suffix(".jsonl").write_text(render_ranks(questions, results), encoding="utf-8")


@app.command()
def verify(
    name: NameOption,
    repair: Annotated[
        bool,
        typer.Option("--repair", help="Delete stray points and mark what is missing to be redone."),
    ] = False,
) -> None:
    """Check that PostgreSQL and the search index agree about a repository.

    Exits with status 1 when they do not. With --repair the differences are
    prepared for the next `index` or `history` run, which rewrites them.
    """
    from qdrant_client import QdrantClient

    from codesearch import store
    from codesearch.config import get_settings
    from codesearch.verify import check_history, check_index, repair_history, repair_index

    settings = get_settings()
    engine = store.get_engine()
    qdrant = QdrantClient(url=settings.qdrant_url)
    checks = (
        (check_index, repair_index, settings.qdrant_collection, "index"),
        (check_history, repair_history, settings.qdrant_history_collection, "history"),
    )
    found_any = consistent = True
    for check, fix, collection, command in checks:
        found = check(name, engine, qdrant, collection)
        if found is None:
            continue
        found_any = False
        state = "consistent" if found.consistent else "NOT consistent"
        typer.echo(f"{found.what}: {found.expected} rows, {found.points} points, {state}")
        if found.updating_to:
            typer.echo(f"  an update to {found.updating_to[:12]} did not finish")
        if found.pending:
            typer.echo(f"  {len(found.pending)} files left half written: {_some(found.pending)}")
        if found.missing:
            typer.echo(f"  {len(found.missing)} rows have no point: {_some(found.missing)}")
        if found.orphans:
            typer.echo(f"  {len(found.orphans)} points have no row: {_some(found.orphans)}")
        if not found.consistent:
            consistent = False
            if repair:
                fix(name, engine, qdrant, collection)
                typer.echo(f"  prepared for repair; run `codesearch {command}` to finish it")
    if found_any:
        _fail(f"nothing is stored for {name!r}")
    if not consistent:
        raise typer.Exit(code=1)


def _some(items: Sequence[str], shown: int = 3) -> str:
    more = f" and {len(items) - shown} more" if len(items) > shown else ""
    return ", ".join(items[:shown]) + more


@app.command("profile")
def profile_search(
    benchmark: Annotated[Path, typer.Argument(help="TOML file of questions to run.")],
    name: NameOption,
    history: Annotated[
        bool, typer.Option("--history", help="Profile history search instead of code search.")
    ] = False,
    output: Annotated[Path | None, typer.Option(help="Write the report to this file.")] = None,
) -> None:
    """Measure where the time of a search goes, stage by stage.

    Every question of the benchmark is run once through hybrid search with
    the reranker. The answers are not checked here; `eval` does that.
    """
    from codesearch.evaluation import load_questions, profile, render_profile
    from codesearch.timing import Stages

    questions = load_questions(benchmark)
    searcher = (
        _open_history_searcher(name, with_reranker=True)
        if history
        else _open_searcher(name, with_reranker=True)
    )

    def search(text: str, stages: Stages) -> object:
        return searcher.hybrid(text, rerank=True, stages=stages)

    # The first call after loading is slower than every later one, and would
    # count as if it were typical. It is made here and thrown away.
    search(questions[0].text, Stages())
    samples = profile(questions, search)
    kind = "History search" if history else "Code search"
    report = render_profile(f"{kind} on {name}: time per stage", len(questions), samples)
    typer.echo(report)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")


def _open_history_searcher(repo_name: str, with_reranker: bool) -> HistorySearcher:
    from qdrant_client import QdrantClient

    from codesearch import store
    from codesearch.config import get_settings
    from codesearch.models import LocalEmbedder, LocalReranker
    from codesearch.search import HistorySearcher

    settings = get_settings()
    engine = store.get_engine()
    with engine.connect() as connection:
        state = store.history_state(connection, repo_name)
    if state is None:
        _fail(
            f"no history is stored for {repo_name!r}; "
            f"run `codesearch history <path> --repo {repo_name}`"
        )
    return HistorySearcher(
        engine=engine,
        qdrant=QdrantClient(url=settings.qdrant_url),
        collection=settings.qdrant_history_collection,
        repo=repo_name,
        embedder=LocalEmbedder(state.embedding_model),
        reranker=LocalReranker(settings.reranker_model) if with_reranker else None,
    )


def _open_searcher(repo_name: str, with_reranker: bool) -> Searcher:
    from qdrant_client import QdrantClient

    from codesearch import store
    from codesearch.config import get_settings
    from codesearch.models import LocalEmbedder, LocalReranker
    from codesearch.search import Searcher

    settings = get_settings()
    engine = store.get_engine()
    with engine.connect() as connection:
        snapshot = store.find_snapshot(connection, repo_name)
    if snapshot is None:
        _fail(f"{repo_name!r} is not indexed; run `codesearch index <path> --repo {repo_name}`")
    return Searcher(
        engine=engine,
        qdrant=QdrantClient(url=settings.qdrant_url),
        collection=settings.qdrant_collection,
        snapshot_id=snapshot.id,
        embedder=LocalEmbedder(snapshot.embedding_model),
        reranker=LocalReranker(settings.reranker_model) if with_reranker else None,
    )


def _check_mode(mode: str) -> None:
    if mode not in _MODES:
        _fail(f"unknown mode {mode!r}; choose one of {', '.join(_MODES)}")


def _breakdown(counter: Counter[str]) -> str:
    return "(" + ", ".join(f"{name} {count}" for name, count in sorted(counter.items())) + ")"


def _load_embedder(model: str) -> LocalEmbedder:
    """Load the embedding model for a long job, saying where it runs."""
    from codesearch.models import DeviceUnavailableError, LocalEmbedder

    typer.echo(f"loading {model}")
    try:
        embedder = LocalEmbedder(model)
    except DeviceUnavailableError as error:
        _fail(str(error))
    typer.echo(f"the model runs on: {embedder.device}")
    return embedder


def _repository_context() -> RepositoryContext:
    """What adding, updating and removing work with; the model is loaded once it is needed."""
    from functools import cache

    from qdrant_client import QdrantClient

    from codesearch import store
    from codesearch.config import get_settings
    from codesearch.repositories import Context

    settings = get_settings()

    @cache
    def embedder() -> LocalEmbedder:
        return _load_embedder(settings.embedding_model)

    return Context(settings, store.get_engine(), QdrantClient(url=settings.qdrant_url), embedder)


def _progress_printer() -> Progress:
    """Prints each stage of a long job, and how far along it is every few seconds."""
    shown: str | None = None
    shown_at = 0.0

    def show(stage: str, done: int, total: int | None) -> None:
        nonlocal shown, shown_at
        now = time.monotonic()
        finished = total is not None and done >= total
        if stage == shown and now - shown_at < 3 and not finished:
            return
        shown, shown_at = stage, now
        amount = f" {done:,}/{total:,}" if total else (f" {done:,}" if done else "")
        typer.echo(f"  {stage}{amount}")

    return show


def _answer_model() -> ChatModel:
    """The model the settings choose for answers, or stop with what is missing."""
    from codesearch import llm
    from codesearch.config import get_settings

    model = llm.from_settings(get_settings())
    if model is None:
        _fail(
            "answers are set to come from the paid API (CODESEARCH_ANSWER_PROVIDER=anthropic), "
            "which needs ANTHROPIC_API_KEY; without that setting a free local model is used"
        )
    problem = model.unavailable()
    if problem is not None:
        _fail(problem)
    return model


def _fail(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code=1)
