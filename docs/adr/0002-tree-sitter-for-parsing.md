# 2. Parse with tree-sitter

Status: accepted

## Context

Code is not prose. To cite a function, to answer "who uses this class", or to
split a file where a person would, the indexer needs the syntax tree. For
Python the standard library's `ast` module is the obvious tool, but the project
is meant to cover more than one language, and real repositories contain files
that do not parse.

## Decision

Use tree-sitter for every language, starting with Python. Each language
provides one small extractor that walks the tree and emits symbols and
imports. Everything else, chunking included, is written once against the
generic tree.

Grammars are installed as individual pinned packages (`tree-sitter-python`),
not as a bundle of every grammar that exists.

## Consequences

- **Error tolerance.** A file with a syntax error still yields the definitions
  around the error. `ast.parse` raises and yields nothing. Python 2 files,
  templates and half-edited code are all common in real repositories.
- **Independence from the running interpreter.** `ast` parses with the grammar
  of the Python it runs on, so new syntax fails on an older interpreter.
- **Exact positions and comments.** The tree covers every byte, comments
  included. `ast` discards comments, and they are worth retrieving.
- **One framework for all languages.** Adding a language means a grammar
  package and an extractor.
- The tree is syntactic only. It knows nothing about types or name binding;
  resolving a reference to its definition is built on top (`codesearch.graph`).
- The tree is lower level than `ast`, so an extractor is more code.

## A defect in tree-sitter 0.26.0

Reading `.row` or `.column` from a `Point` (what `node.start_point` and
`node.end_point` return) corrupts the interpreter's memory in 0.26.0. The
process dies with an access violation some time later, in unrelated code.
This was found here by running the pipeline over the standard library, on
CPython 3.12.15, Windows x64. Shortest reproduction:

```python
from tree_sitter import Point

for _ in range(2_000_000):
    Point(1, 2).row  # crashes on 0.26.0, runs to completion on 0.25.2
```

Upstream cause: 0.26.0 turned `Point` from a Python `NamedTuple` into a C
type whose getters return a borrowed reference. It is fixed by
[py-tree-sitter#466](https://github.com/tree-sitter/py-tree-sitter/pull/466)
(merged 2026-07-08), but on 2026-10-03 the newest release on PyPI was still
0.26.0. See also
[py-tree-sitter#472](https://github.com/tree-sitter/py-tree-sitter/issues/472).

Two independent protections:

1. `pyproject.toml` excludes exactly that release (`tree-sitter>=0.25.2,!=0.26.0`),
   so the lock file resolves to 0.25.2 until a fixed version ships.
2. The code never uses `Point`. All positions are taken as byte offsets and
   converted to lines by `LineIndex`, which also leaves a single source of
   truth for line numbers. A test fails if the `Point` API is reintroduced.

The test suite passes on both 0.25.2 and 0.26.0.

## Alternatives considered

- **`ast` for Python, tree-sitter for the rest**: two code paths for the same
  job, and the Python path would be the less robust one.
- **Language servers (LSP) or SCIP indexers**: they give precise
  cross-references, but need a working build environment per repository and
  are slow to run. They remain an option for validating the reference graph.
