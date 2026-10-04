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

`encode/httpx` at tag 0.28.1 (89 files, 1,425 symbols, 1,512 chunks). A
question counts as answered only if the right function, class or
documentation section is among the results; the right file is not enough.

Main set, 75 questions ([report](benchmarks/results/httpx.md)):

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| symbol | 48.0% | 49.3% | 49.3% | 0.484 | 5 |
| keyword (BM25) | 29.3% | 53.3% | 64.0% | 0.391 | 16 |
| semantic | 46.7% | 81.3% | 88.0% | 0.609 | 112 |
| hybrid (fusion only) | 65.3% | 85.3% | 97.3% | 0.747 | 129 |
| hybrid + rerank | 77.3% | 90.7% | 97.3% | 0.837 | 6,943 |

Held-out set, 34 questions ([report](benchmarks/results/httpx-holdout.md)):

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| hybrid (fusion only) | 70.6% | 91.2% | 97.1% | 0.790 |
| hybrid + rerank | 79.4% | 94.1% | 97.1% | 0.860 |

How to read these numbers:

- **The main set has been looked at; the held-out set has not.** The first
  run on the main set (hybrid + rerank: 73.3% / 94.7% / MRR 0.801) showed two
  weak categories, which led to two changes: documents are now split at their
  headings, and lookalike name matches only count when the query is a single
  name. The held-out questions were written before those changes were
  measured and were run once, afterwards. They agree with the main set, which
  is the evidence that the changes are real improvements and not a fit to the
  first 75 questions.
- No numeric setting was tuned on either set: the fusion constant and the pool
  sizes are the conventional ones.
- Keyword search on its own got worse with the heading-based split (72.0% to
  64.0% Recall@10): prose sections now compete with code for plain-word
  queries. The combined modes improved anyway.
- Both sets were written alongside the code and have not yet been reviewed
  by anyone independent. Treat the absolute numbers with care.
- The samples are small: one question is 1.3 points in the main set and 2.9
  in the held-out set.
- The models ran on a laptop CPU, which is why reranking takes about 7 s per
  query.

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
| 5 | Answers with validated `file:line` citations | written and unit-tested; not yet run against the API |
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
