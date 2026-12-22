# 4. Chunk along the syntax tree

Status: accepted. The handling of very small chunks is open (see below).

## Context

Retrieval returns chunks, so a chunk is the unit that gets embedded, ranked
and cited. The common approach, a fixed-size window with overlap, cuts
functions in half and puts the end of one function with the start of the
next. The embedding of such a chunk describes two things badly, and a citation
to it points at an arbitrary range of lines.

## Decision

Cut where the syntax tree says the code has boundaries. The rules:

1. A class or function that fits the budget is one chunk on its own, unless a
   definition enclosing it also fits, in which case the outer one wins. It is
   never merged with a neighbour.
2. A definition that does not fit is split at the boundaries of its children,
   recursively. Its parts are packed into chunks of similar size and never
   mixed with code outside the definition.
3. Everything else (imports, constants, script code) is packed with the code
   next to it.
4. Comment lines directly above a definition travel with it.

Chunks are whole lines, in file order, and do not overlap. Every non-blank
line is in exactly one chunk.

### Size is measured in non-whitespace bytes

The budget (`max_weight`, default 1500) counts non-whitespace bytes. A line
count is fooled by blank lines and long lines. A token count would tie the
chunker to one embedding model's tokenizer, and the embedding model is
something this project intends to compare, not fix in advance.

### Parts are balanced, not filled

Filling each chunk to the limit leaves the remainder as a tiny last chunk: a
function 5% over budget becomes one full chunk and one `return` statement.
Instead, with `n` the fewest chunks that can hold the code, each chunk aims
for `1/n` of the weight.

Inside a definition that is being split, a child larger than half the budget
is split further even if it would fit. Without that, a function body that just
fits leaves the `def` line stranded in a chunk of its own.

### The algorithm does not know any language

It works on any tree-sitter tree, given only the byte ranges of the definition
nodes (from the language's extractor) and the names of its comment node types.

## Consequences

- A chunk of kind `definition` is exactly one function or class, so its
  embedding describes one thing and its citation is that definition.
- Chunks vary widely in size, from a two-line method to the full budget.
- No overlap means no duplicate text in the index and no deduplication at
  query time. Context that overlap would have provided (which class is this
  method in?) is added explicitly when the chunk is embedded.

## Verification

The tests check the same properties on every chunking (`tests/invariants.py`):
order and no overlap, whole lines with exact text, no blank first or last
line, the budget, full coverage of non-blank lines, and a valid symbol on
every `definition` and `part` chunk. They are checked on hand-written cases,
on generated input (Hypothesis), and on the Python standard library.

The standard-library run found two bugs that the hand-written cases did not:
lines inside long strings were being dropped (a string's text belongs to no
child node once the string contains an escape sequence), and a crash in the
parser binding (ADR 2).

## Measurements

Python 3.12 standard library, 690 files, 11.5 MB, budget 1500:

| kind       | chunks | median weight | under 5% of budget |
|------------|-------:|--------------:|-------------------:|
| definition | 13,742 |           207 |              14.4% |
| module     |  3,346 |           386 |              23.5% |
| part       |  2,376 |           360 |              32.0% |

The line-window baseline produces 5,699 chunks for the same files, nearly all
of them at the full budget.

Throughput is about 2.3 MB/s on one core of a laptop CPU (i5-1235U), parsing,
extraction and chunking together.

## Small chunks between definitions

About 8% of all chunks (1,546 of 19,464) are `module` or `part` chunks under
5% of the budget. They are the lines left between definitions once each
definition has its own chunk: aliases (`__le__ = issubset`), registrations
(`dispatch[str] = save_str`), section comments, a `class Foo:` line whose body
starts with a method.

They are correct but may hurt retrieval: short documents are favoured by BM25
length normalisation, and a one-line embedding carries little signal. Options
were to merge them into a neighbouring definition, to index them lexically but
not embed them, or to leave them. They were left as they are. Each chunk's
searchable text now starts with its file path, which gives even a one-line
chunk some context; the choice itself has not been measured.

## Alternatives considered

- **Fixed windows with overlap**: kept as `chunk_lines`, the baseline that the
  tree-based chunker has to beat in the benchmark.
- **One chunk per function, the rest of the file as one chunk**: loses the
  position of module-level code and has no answer for a 2,000-line function.
- **Sibling merging as in cAST** ([Zhang et al., 2025](https://arxiv.org/abs/2506.15655)):
  the closest prior work. It also splits large tree nodes recursively, then
  merges sibling nodes up to the size limit, so several small functions can
  share a chunk. Here a definition stays alone, trading uniform size for a
  one-to-one mapping between chunks and definitions. Which is better for
  retrieval is a question for the benchmark.
