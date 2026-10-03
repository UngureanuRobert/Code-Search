# codesearch

Search and question answering over git repositories that treats code as code:
it indexes functions, classes and imports rather than windows of text, combines
exact and semantic search, and cites `file:line` at a pinned commit.

> **Status: in progress.** Indexing, three search modes, their combination with
> a reranker, and a retrieval benchmark work today. Answers written by an LLM,
> the reference graph and incremental indexing are planned; see the
> [roadmap](#roadmap). Nothing in this README describes a feature that does
> not exist yet without saying so.

## Results so far

`encode/httpx` at tag 0.28.1 (89 files, 1,425 symbols, 1,276 chunks), 75
questions, from [benchmarks/results/httpx.md](benchmarks/results/httpx.md):

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| symbol | 48.0% | 49.3% | 49.3% | 0.484 | 4 |
| keyword (BM25) | 32.0% | 56.0% | 72.0% | 0.427 | 13 |
| semantic | 40.0% | 80.0% | 82.7% | 0.567 | 92 |
| hybrid (fusion only) | 62.7% | 82.7% | 93.3% | 0.722 | 108 |
| hybrid + rerank | 73.3% | 88.0% | 94.7% | 0.801 | 7,793 |

A question counts as answered only if the right function, class or
documentation line is among the results; the right file is not enough.

What these numbers do and do not show:

- No setting was tuned on these questions: the fusion constant and the pool
  sizes are the conventional ones.
- The questions were written alongside the code and have not yet been
  reviewed by anyone independent. Treat the absolute numbers with care.
- 75 questions is a small sample: one question is 1.3 points.
- The models ran on a laptop CPU, which is why reranking takes 7.8 s per query.
- Weak spots: documentation is chunked by line windows, not by heading, and
  semantic search finds only half of the documentation answers; fusion alone
  is worse than semantic search on questions that mention a name.

## What works today

Given a commit of a local repository, codesearch reads files straight from the
git object database and, for each Python file, extracts:

- **symbols**: classes, functions, methods and module/class-level variables,
  with qualified name, exact span, signature, docstring, decorators and bases;
- **imports**: every imported name, including relative and function-local ones;
- **chunks**: retrieval units cut along the syntax tree, so that a chunk is one
  whole definition wherever it fits a size budget.

Files that do not parse still yield whatever surrounds the error. Files in
other languages are chunked by lines for now.

Run on this repository's own source (output shortened):

```console
$ codesearch inspect . src/codesearch/gitrepo.py
src/codesearch/gitrepo.py @ ad2ca7d0b17c  blob 176d29fc2081  language python

Symbols (20)
        28-29  class     GitError  |  class GitError(RuntimeError)
        42-96  class     GitRepo  |  class GitRepo
        51-60  method    GitRepo.resolve  |  def resolve(self, rev: str = "HEAD") -> str
        ...
Imports (8)
           19  dataclass <- dataclasses:dataclass
        ...
Chunks (16)
         1-25  module      -
        28-29  definition  GitError
        32-39  definition  TreeEntry
        42-42  part        GitRepo
        43-49  definition  GitRepo.__init__
        51-60  definition  GitRepo.resolve
        ...

$ codesearch stats .
files    10 analyzed, 1 without a grammar, 0 with syntax errors
symbols  159  (class 20, function 22, method 45, variable 72)
chunks   92  (definition 74, module 11, part 7)
```

The `42-42 part GitRepo` line is a known weak spot: a class too large for one
chunk, whose body starts with a method, leaves its `class` line alone.
[ADR 4](docs/adr/0004-chunk-along-the-syntax-tree.md) has the numbers and the
options; it will be settled by the retrieval benchmark.

## Design

Each decision is written up with its context, consequences and the
alternatives that were rejected:

1. [Index git objects at a commit, not the working tree](docs/adr/0001-index-git-objects-at-a-commit.md)
2. [Parse with tree-sitter](docs/adr/0002-tree-sitter-for-parsing.md)
3. [File analysis is a pure function of file content](docs/adr/0003-file-analysis-is-a-pure-function.md)
4. [Chunk along the syntax tree](docs/adr/0004-chunk-along-the-syntax-tree.md)

The short version: a file's analysis depends only on its bytes, so it is cached
by git blob SHA. Indexing a new commit then means analysing only the blobs that
have not been seen before, with no diff and no dependence on commit order.

## Roadmap

The full plan, with the architecture decisions and a completion criterion for
each phase, is in [docs/PLAN.md](docs/PLAN.md) (in Romanian).

| Phase | Scope | State |
|------:|-------|-------|
| 0 | Foundation: project, tests, CI, Docker Compose (PostgreSQL, Qdrant, Redis), API skeleton, migrations | done; CI has not run yet |
| 1 | Ingestion and parsing: git object reader, symbols, imports, references | done except references |
| 2 | Chunking and indexing: PostgreSQL schema, chunks with context headers, code-aware tokens, Qdrant (dense + sparse), three search modes | done |
| 3 | Benchmark: 50-80 questions written for this project, on `encode/httpx`; Recall@K, MRR, exact source hit | done; the questions have had no independent review |
| 4 | Hybrid search and reranking, measured against phase 3 | done |
| 5 | Answers with validated `file:line` citations | planned |
| 6 | Reference graph and impact analysis, with a confidence level on every edge | planned |
| 7 | Incremental indexing, GitHub webhook, background workers | planned |
| 8 | History: commits, pull requests and issues linked to files and symbols | planned |
| 9 | Web UI, tracing, Docker images | planned |

The benchmark comes before the retrieval improvements on purpose: every later
change has to show a measured gain over the baseline.

## Development

Requires [uv](https://docs.astral.sh/uv/) and git.

```console
$ uv sync                 # create the environment from uv.lock
$ uv run pytest           # tests, including a run over the Python standard library
$ uv run ruff check .     # lint
$ uv run ruff format .    # format
$ uv run mypy             # strict type checking
$ uv run pre-commit install   # optional: run the checks before every commit
```

### Services

```console
$ docker compose up -d           # PostgreSQL, Qdrant and Redis
$ uv run alembic upgrade head    # create or update the database schema
$ uv run codesearch serve         # API on http://127.0.0.1:8000, see /health
$ uv run pytest -m integration   # tests that talk to the real services
```

Copy `.env.example` to `.env` first if the defaults need changing.

On a machine that cannot run Docker Desktop (no Hyper-V or WSL 2), `dev/vm`
describes a VirtualBox machine that runs Docker instead. The services' ports
are forwarded to localhost, so everything above works unchanged except the
first command:

```console
$ cd dev/vm && vagrant up
$ vagrant ssh -c "cd /workspace && docker compose up -d"
```

### Layout

```
src/codesearch/
  domain.py       value objects: Span, Symbol, Import, Chunk, FileAnalysis
  text.py         LineIndex: byte offsets <-> lines, and the size measure
  gitrepo.py      read-only access to git objects
  languages/      per-language extractors and the registry
  chunking.py     tree-based chunker and the line-window baseline
  analysis.py     analyze(): bytes in, FileAnalysis out
  cli.py          the `codesearch` command
tests/
  invariants.py   properties every chunking must satisfy
docs/adr/         architecture decision records
```
