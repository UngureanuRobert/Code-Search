# codesearch

Search and question answering over git repositories that treats code as code:
it indexes functions, classes and imports rather than windows of text, combines
exact and semantic search, and cites `file:line` at a pinned commit.

> **Status.** Everything in the [roadmap](#roadmap) is built and measured:
> indexing (incremental, driven by a webhook), search, answers with checked
> citations, impact analysis, history (commits, pull requests, issues) and a
> web page over all of it. The numbers below come from one small repository
> and a laptop CPU, and each section says what they do not show.

![The search tab: a question, the time each stage took, and the results](docs/images/search.jpg)

## Try it

### Everything in Docker

PostgreSQL, Qdrant, Redis, the API with the web page, and the background
worker. Docker needs about 5 GB of memory, most of it for the two models.

```console
$ git clone https://github.com/pallets/itsdangerous repos/itsdangerous   # any repository; this one is small
$ docker compose --profile app up -d --build
$ docker compose exec api codesearch index /repos/itsdangerous --repo itsdangerous
$ docker compose exec api codesearch history /repos/itsdangerous --repo itsdangerous
```

Then open <http://127.0.0.1:8000>. The first build downloads PyTorch (the
image is 2.4 GB), and the first index downloads the embedding model.

`dev/from-zero.sh` does exactly this from an empty directory, with only what
is committed, and then asks the running application one question of each
kind. It passes. On a virtual machine with 6 CPU cores, 5 GB of memory and no
GPU:

- indexing the repository (19 files, 140 chunks) took 6 min 48 s, the model
  download included;
- reading its history (677 commits, 436 issues and pull requests) took 29
  minutes, nearly all of it embedding the commit texts on the CPU. Search and
  impact work before this step; only the History tab needs it.

Without a GPU, searching by name is immediate and searching by meaning with
the reranker takes several seconds.

The Ask tab calls a paid API and is switched off until there is a key: copy
`.env.example` to `.env`, set `ANTHROPIC_API_KEY`, and start again. The page
states the cost (about two cents a question) next to the button.

### The page

![The ask tab: an answer whose citations link to the sources below it](docs/images/ask.jpg)

**Ask**: the model answers from the eight best search results, and each `[n]`
links to the source it cites. The bar shows where the 45 seconds of this first
question went: 26 s loading the models, 13 s reranking, 6 s for the model's
answer. It cost two cents.

| | |
|---|---|
| ![Impact](docs/images/impact.jpg) | ![History](docs/images/history.jpg) |
| **Impact**: what depends on a definition, by distance, with how each link was found. | **History**: the commits behind a change, their pull request, and the definitions they changed. |

### From the command line

```console
$ codesearch search "how are redirects followed" --repo httpx
$ codesearch ask "How does the client pick a transport for a request?" --repo httpx
$ codesearch impact Client.send --repo httpx
$ codesearch changes "When was the proxies argument deprecated?" --repo httpx
$ codesearch changes Client.send --repo httpx      # the history of one definition
```

## Results so far

All on `encode/httpx` at tag 0.28.1: 89 files, 1,425 symbols, 1,512 chunks.

### Search

A question counts as answered only if the right function, class or
documentation section is among the results; the right file is not enough.

Main set, 75 questions ([report](benchmarks/results/httpx.md)):

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| symbol | 48.0% | 49.3% | 49.3% | 0.484 | 5 |
| keyword (BM25) | 32.0% | 54.7% | 69.3% | 0.416 | 10 |
| semantic | 48.0% | 85.3% | 92.0% | 0.636 | 75 |
| hybrid (fusion only) | 65.3% | 88.0% | 98.7% | 0.751 | 93 |
| hybrid + rerank | 78.7% | 92.0% | 98.7% | 0.851 | 7,351 |

Second set, 34 questions ([report](benchmarks/results/httpx-holdout.md)):

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| hybrid (fusion only) | 73.5% | 94.1% | 94.1% | 0.805 |
| hybrid + rerank | 79.4% | 91.2% | 97.1% | 0.855 |

How these numbers came about, in order:

1. **First run**, main set only: hybrid + rerank 73.3% / 94.7% Recall@1/@10,
   MRR 0.801. It showed two weak categories.
2. **Two changes** followed: documents are split at their headings, and
   lookalike name matches only vote when the query is a single name. The
   second set was written before those changes were measured and run once
   afterwards: 79.4% / 97.1%, MRR 0.860, against 77.3% / 97.3%, MRR 0.837 on
   the main set. The agreement is the evidence that the changes were real
   improvements and not a fit to the first 75 questions.
3. **Label audit**: every expected answer in both sets was checked against the
   code. Fifteen questions were missing answers that are just as correct,
   four repeated the words of the function they were looking for and were
   reworded, and a long documentation section now counts whichever of its
   chunks is returned. One search change came out of it: for a misspelt
   name, the nearest name is ranked first.
4. **Incremental indexing** replaced the corpus-average length in BM25 with a
   fixed reference, so that a chunk's vector depends on that chunk alone.
   Hybrid + rerank did not move. Fusion alone lost 5.4 points of Recall@1 on
   the main set (70.7% to 65.3%) and gained 2.7 of Recall@5. The tables above
   are after this step.

What to keep in mind:

- No numeric setting was tuned on either set: the fusion constant and the pool
  sizes are the conventional ones.
- Both sets have now been inspected, so neither is an untouched check any
  more. The next change to the search needs new questions.
- The questions and the audit were written alongside the code.
  No one independent has reviewed them.
- The samples are small: one question is 1.3 points in the main set and 2.9
  in the second.
- For a plain-words question only the implementing code counts. A test or a
  documentation page about the same thing is scored as a miss, and tests
  often rank above the implementation; that is a known weakness.
- The models ran on a laptop CPU, which is why reranking takes about 7 s per
  query.

### Answers

`codesearch ask` gives the eight best results to `claude-opus-5-5` and checks
every citation in the answer against them. The threshold was committed before
the results were read: at least 90% of answers cite a correct source.

| | Main set | Second set |
|---|---:|---:|
| Answers that cite a correct source | 98.7% (74/75) | 94.1% (32/34) |
| When a correct source was retrieved, it was cited | 100% (74/74) | 100% (32/32) |
| When none was retrieved, the model declined | 0/1 | 0/2 |
| Cost of the run | $1.69 | $0.73 |

- The three misses are the three questions where search did not put a correct
  source among the eight. The model answered from what it had instead of
  declining.
- The run reported three citations that matched no source. All three were the
  checker reading quoted code such as `guess_type(filename)[0]` as a citation.
  With that fixed, the same three questions asked again produced none. The
  original answers were not stored, so this is strong evidence rather than a
  replay; records keep the answer text from now on.

### Reference graph

Every call the resolver handles was compared with what
[Jedi](https://github.com/davidhalter/jedi), an independent analyzer that
infers types, finds for the same call
([report](benchmarks/results/graph-httpx.md)).

| How the target was found | Agree | Disagree | Precision |
|---|---:|---:|---:|
| same file | 221 | 16 | 93.2% |
| through imports, including re-exports | 1,042 | 11 | 99.0% |
| `self.method` on the enclosing class | 102 | 0 | 100% |
| on a base class | 28 | 0 | 100% |
| by a unique name, a guess | 239 | 8 | 96.8% |

Overall the two agree on 1,632 of the 1,667 calls both resolve (97.9%). Of the
calls Jedi resolves to a definition in the repository, the resolver finds
77.9%; the rest need type inference, which it does not do. The first
comparison gave 35%: names that reach a module through `from x import *` were
not followed, and httpx builds its whole public interface that way.

### Incremental indexing

- Four commits that add, change, move and delete files, applied one by one,
  leave PostgreSQL and Qdrant in exactly the state that indexing each commit
  from scratch produces (`tests/test_incremental.py`).
- httpx 0.28.0 to 0.28.1: 5 of 89 files processed, 0.9 s. A full rebuild with
  every embedding already cached takes 21.8 s; the first one, computing the
  embeddings on a laptop CPU, took 49 minutes.
- A signed push sent to the webhook was queued, picked up by a Celery worker
  and indexed 25 s later, nearly all of it loading the embedding model.

### Staying consistent

Indexing writes two stores that cannot share a transaction: PostgreSQL and
Qdrant.

- **An interrupted update repairs itself.** The writes are ordered so that
  stopping after any one of them leaves a state the next run recognises. A
  file is marked pending before its search points are touched and ready only
  once they are written, and only ready files count as indexed. A test stops
  an update at each of its five steps and then asks the next run for the same
  commit, an older one or a newer one: fifteen cases, each ending in exactly
  what indexing from scratch produces. With the protection switched off, five
  of them fail.
- **A search never finds a result without its text.** Points are deleted
  before the rows they belong to, and written after them.
- **One process at a time indexes a repository.** A second one waits, or is
  told the repository is busy.
- **Push messages can arrive late, twice or out of order.** The worker indexes
  where the branch is when it gets to the job, so they all lead to the same
  place, and a branch that was rewritten is followed.
- **`codesearch verify`** compares the two stores, and `--repair` prepares what
  differs to be written again. On the httpx index they agree: 1,512 chunks and
  1,512 points, 1,499 commits and 1,499 points.

### History

`codesearch history` reads a repository's commits, pull requests and issues;
`codesearch changes` answers "which change did this?".

- **Commits are linked to definitions, not only to files.** A commit's patch
  gives the lines it changed. Each changed file is parsed as it was before and
  after the commit, and every line belongs to the innermost function or class
  around it. Up to 0.28.1 httpx has 1,499 commits: 4,627 file changes and
  12,256 definition changes, read in 20 s. `codesearch changes Client.send`
  lists the commits that changed that method, newest first, from a table.
- **Checked against git.** For every one of those commits, the files the patch
  parser finds are exactly the files `git log --name-only` reports. A
  property-based test builds repositories out of random edits and checks that
  each commit is attributed to exactly the definitions it was built to change.
- **Pull requests and issues** come from the GitHub API, without a token:
  2,728 of them in 28 requests. 1,241 of the 1,244 commits that name a pull
  request have its text, and 585 links lead from a commit to an issue.
- **It follows the repository.** Only commits that are not stored yet are
  read, and only texts that changed are embedded; a full rebuild with every
  embedding cached takes 18 s. After a force push, the commits that are no
  longer part of the branch are dropped. The background job that indexes a
  pushed commit brings the history up to it as well.

Search over history was measured on two sets of questions.

**Changelog set**, 72 questions of the form "which change did X?", reworded
from httpx's own changelog, which credits a pull request for each entry
([questions](benchmarks/httpx-history.toml),
[report](benchmarks/results/history-httpx.md)):

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| keyword (BM25) | 43.1% | 79.2% | 86.1% | 0.583 | 8 |
| semantic | 65.3% | 91.7% | 95.8% | 0.757 | 121 |
| hybrid (fusion only) | 68.1% | 91.7% | 94.4% | 0.777 | 165 |
| hybrid + rerank | 75.0% | 93.1% | 97.2% | 0.833 | 11,716 |

**Issue set**, 263 questions, none written or chosen by hand. A question is
the opening of an issue as its reporter wrote it; the answer is the commit
that says it closes that issue
([generator](benchmarks/build_issue_questions.py),
[report](benchmarks/results/history-httpx-issues.md)):

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| keyword (BM25) | 25.9% | 47.1% | 52.9% | 0.348 | 8 |
| semantic | 38.0% | 65.8% | 74.5% | 0.500 | 490 |
| hybrid (fusion only) | 33.1% | 63.1% | 72.6% | 0.455 | 533 |
| hybrid + rerank | 50.6% | 75.7% | 80.6% | 0.611 | 14,672 |

How these numbers came about:

1. **First measurement**, with the design fixed beforehand. Hybrid + rerank:
   73.6% / 95.8% Recall@1/@10, MRR 0.821 on the changelog set and 50.6% /
   80.6%, MRR 0.611 on the issue set.
2. **One change** followed. "When was Python 3.7 support dropped?" was
   answered by no mode, although a commit is called "Drop support for Python
   3.7": the tokenizer discarded single digits, so `3.7` was not a keyword at
   all. Version numbers are now keywords when history is searched. The code
   index is left as it was, so its measurements above still stand. Both sets
   were measured again, and the tables are after this change. With the
   reranker, the changelog set rose to 75.0% / 97.2%, MRR 0.833, and the issue
   set did not move; without it, keyword search and fusion gained on both.

What to keep in mind:

- Fusion alone is not clearly better than semantic search. On the changelog
  set it is ahead at the top (68.1% against 65.3% Recall@1) and behind at
  Recall@10; on the issue set it is behind throughout. Keyword search is the
  weak partner here, and the consistent gain comes from the reranker.
- The changelog set flatters the system: a commit's subject often says what
  its changelog entry says. The issue set is the harder and more honest one,
  and there the right commit is first for about half of the questions.
- The content of patches is not indexed. A commit is found through its
  message, its pull request and the names of what it changed. Two changelog
  questions fail for that reason: the commits are called "Add missing
  argument" and "Concise URL instantiation".
- The issue set's answers are as good as the "Fixes #123" links people wrote,
  and some issues are design notes rather than reports.
- Both sets have been looked at now. The next change to history search needs
  new questions.
- Reranking takes 11 to 14 s per question on a laptop CPU, because commit
  texts are longer than code chunks. Embedding the 1,453 commit texts took
  about an hour and a half the first time, and the run died twice for lack of
  memory until batches were sized by the length of their longest text.

Two defects were found by tests that generate their own inputs, not by
reading the code:

- Git shows a function that did not change as removed and added back when
  the functions around it come and go. Such a function was being counted as
  changed; now a definition whose text is the same before and after is not.
- The chunker, written in phase 2, could exceed its size budget on
  broken code with several definitions on one line. Twenty thousand further
  random inputs pass after the fix, and the chunks of httpx are unchanged.

### Where the time goes

Every reply of the API says how long each stage took, and `codesearch profile`
runs a whole question set to see where the time goes on average. Hybrid search
with the reranker, on a laptop CPU
([code](benchmarks/results/timing-httpx.md),
[history](benchmarks/results/timing-history-httpx.md)):

Code search, 75 questions, 7,134 ms per question on average:

| Stage | Ran for | Mean ms | Median ms | Slowest ms | Share of the time |
|---|---:|---:|---:|---:|---:|
| classify | 75 | 0.0 | 0.0 | 0.1 | 0.0% |
| symbol search | 75 | 6.4 | 7.2 | 32.3 | 0.1% |
| keyword search | 75 | 7.9 | 7.9 | 23.2 | 0.1% |
| embed question | 75 | 86.0 | 90.7 | 192.1 | 1.2% |
| vector search | 75 | 8.9 | 9.2 | 17.7 | 0.1% |
| fusion | 75 | 0.2 | 0.3 | 0.3 | 0.0% |
| rerank | 47 | 11209.1 | 11197.0 | 14621.1 | 98.5% |

History search, 72 questions, 11,679 ms per question on average:

| Stage | Ran for | Mean ms | Median ms | Slowest ms | Share of the time |
|---|---:|---:|---:|---:|---:|
| keyword search | 72 | 8.1 | 8.0 | 11.4 | 0.1% |
| embed question | 72 | 134.6 | 133.4 | 208.4 | 1.2% |
| vector search | 72 | 11.8 | 9.6 | 28.2 | 0.1% |
| symbol search | 72 | 6.1 | 0.2 | 25.0 | 0.1% |
| fusion | 72 | 0.1 | 0.1 | 0.1 | 0.0% |
| rerank | 72 | 11518.4 | 11409.4 | 14012.6 | 98.6% |

- The reranker is all of it. Everything before it (finding names, matching
  keywords, embedding the question, the vector lookup and the fusion) takes
  about 110 ms together. The reranker reads thirty candidates with a
  cross-encoder, which on a CPU is eleven seconds.
- A question that is only a name skips the reranker (28 of the 75), which is
  why the average question is faster than the average rerank.
- The first search after the server starts also loads the models, about 13 s.
  That is reported as a stage of its own. Searching by name, impact and the
  history of a definition use no model and answer in 15 to 35 ms.
- These are CPU numbers. The models are behind two small interfaces so that
  they can run on a GPU instead; that has not been done here.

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
| 1 | Ingestion and parsing: git object reader, symbols, imports, references | done |
| 2 | Chunking and indexing: PostgreSQL schema, chunks with context headers, code-aware tokens, Qdrant (dense + sparse), three search modes | done |
| 3 | Benchmark: 50-80 questions written for this project, on `encode/httpx`; Recall@K, MRR, exact source hit | done; the questions have had no independent review |
| 4 | Hybrid search and reranking, measured against phase 3 | done |
| 5 | Answers with validated `file:line` citations | done |
| 6 | Reference graph and impact analysis, with a confidence level on every edge | done |
| 7 | Incremental indexing, GitHub webhook, background workers | done |
| 8 | History: commits, pull requests and issues linked to files and symbols | done |
| 9 | Web page, time per stage, Docker image | done |
| 10 | Hardening: safe writes to both stores, one indexer per repository, push order, `verify` | done |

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

The web page is in `web/` and needs [Node.js](https://nodejs.org/):

```console
$ cd web
$ npm ci                  # install what package-lock.json lists
$ npm test                # tests
$ npm run lint            # lint
$ npm run build           # type-check, then build into web/dist
$ npm run dev             # or: a development server that reloads on change
```

### Services

For development the three services run in Docker and the application on
the machine itself:

```console
$ docker compose up -d           # PostgreSQL, Qdrant and Redis
$ uv run alembic upgrade head    # create or update the database schema
$ uv run codesearch index path/to/repository --repo NAME
$ uv run codesearch serve         # API and, once built, the page on http://127.0.0.1:8000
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
  domain.py       value objects: Span, Symbol, Import, Reference, Chunk, FileAnalysis
  text.py         LineIndex: byte offsets <-> lines, and the size measure
  gitrepo.py      read-only access to git objects and to the commit log
  languages/      per-language extractors and the registry
  chunking.py     tree-based chunker, Markdown sections, the line-window baseline
  analysis.py     analyze(): bytes in, FileAnalysis out
  store.py        PostgreSQL: the source of truth for the index and the history
  lexical.py      code-aware tokens and BM25 weights
  models.py       embedder and reranker behind two small interfaces
  indexer.py      bring a repository's index to a commit, incrementally
  graph.py        resolve references into edges; impact analysis
  graphcheck.py   compare the graph with Jedi
  history.py      commits, the definitions they changed, pull requests, issues
  verify.py       compare PostgreSQL with the search index, and repair differences
  github.py       read issues and pull requests from the GitHub API
  search.py       symbol, keyword and semantic search, fusion, reranking
  answering.py    answers from retrieved sources, with checked citations
  evaluation.py   benchmarks: questions, hit rules, Recall@K, MRR
  service.py      what the application can do, behind one object
  timing.py       how long each stage of a request took
  api.py          HTTP API: the calls the page makes, health, the GitHub webhook
  worker.py       Celery job that indexes a pushed commit
  cli.py          the `codesearch` command
web/              the page: React and TypeScript, built with Vite
migrations/       database schema, one hand-written SQL step per change
benchmarks/       question sets and the reports they produced
tests/
  invariants.py   properties every chunking must satisfy
docs/adr/         architecture decision records
```
