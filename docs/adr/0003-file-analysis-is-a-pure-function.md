# 3. File analysis is a pure function of file content

Status: accepted

## Context

Parsing, chunking and above all embedding are the expensive steps of indexing.
Between two commits of a repository almost every file is unchanged. Indexing
must not redo work for files it has already seen, and it should not depend on
commits arriving in order or on diffs being available.

## Decision

`analyze(source, language, config)` depends on nothing but its arguments. In
particular it does not receive the file's path.

To make that possible, everything it returns is file-local:

- qualified names are relative to the file (`Class.method`, not
  `pkg.module.Class.method`);
- relative imports are stored as written (`level=2, module="pkg"`), not
  resolved.

The module prefix and the import targets are added later, per snapshot, where
the path is known.

The result can then be cached under
`(blob SHA, language, chunking config, ANALYZER_VERSION)`. `ANALYZER_VERSION`
is a constant that is bumped whenever extraction or chunking changes what it
produces.

## Consequences

- **Incremental indexing is a set difference.** A snapshot is a mapping from
  path to blob SHA. The files to analyze are the blob SHAs not seen before.
  No diff is needed, so this works between any two commits, in any order,
  including across branches and after a force push.
- **Moves and renames cost nothing.** The blob SHA is unchanged, so the
  analysis is reused.
- **Indexing is idempotent.** Re-running it for the same commit does no work
  and cannot produce a different result.
- Anything that needs the path or other files (module names, resolving
  imports, the reference graph) must live in a separate, per-snapshot step.
- Forgetting to bump `ANALYZER_VERSION` after a logic change would serve stale
  results. No test catches a forgotten bump; the version is raised by hand.

## The path in the searchable text

The path carries meaning (`auth/middleware.py`), so it is written at the top
of each chunk's searchable text (`searchable_text` in `codesearch.indexer`).
The embedding, though not the analysis, depends on the path, and a renamed
file is embedded again.
