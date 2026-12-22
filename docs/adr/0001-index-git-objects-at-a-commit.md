# 1. Index git objects at a commit, not the working tree

Status: accepted

## Context

The system answers questions about a repository and cites `file:line`. A
citation is only useful if the reader can open exactly the text the answer was
based on. A working tree cannot give that guarantee: it changes under the
indexer, it may hold uncommitted edits, and on Windows git may rewrite line
endings on checkout, which shifts every byte offset.

A benchmark built from real bug fixes, such as SWE-bench Lite, also needs many
different commits of the same repository indexed. Checking each one out would
be slow and would not allow two commits to be indexed at once.

## Decision

Read files from the git object database at an explicit commit SHA. List the
tree with `git ls-tree -r -z --long`, and read contents through one long-lived
`git cat-file --batch` process. Never touch the working tree.

Use the git command line rather than a binding (pygit2, GitPython, dulwich).

## Consequences

- An index is pinned to a commit, so a citation can become a permanent link.
- Any commit can be indexed without a checkout, including several at once.
- Every file comes with a content hash for free: its blob SHA. ADR 3 builds
  incremental indexing on this.
- Bytes are exactly what was committed. Line-ending conversion never applies.
- `git` must be installed wherever the indexer runs.
- Symlinks and submodules are skipped; neither has content of its own.

## Alternatives considered

- **pygit2**: in-process and fast, but adds a native dependency (libgit2) to
  build and ship. The two plumbing commands above cover everything needed, and
  their output formats are documented and stable.
- **GitPython**: a wrapper over the same command line. It would add a
  dependency without removing the subprocess.
- **Walking the working tree**: simplest, and rejected for the reasons above.
