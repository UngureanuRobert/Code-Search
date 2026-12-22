# Code Search

Search and question answering over git repositories that treats code as code:
it indexes functions, classes and imports rather than windows of text, combines
exact and semantic search, and cites `file:line` at a pinned commit.

> **Status.** Everything in the [roadmap](#roadmap) is built and measured:
> indexing (incremental, driven by a webhook), search, answers with checked
> citations, impact analysis, history (commits, pull requests, issues) and a
> web page over all of it, where repositories are added, updated and removed.
> Most of the numbers below come from one small repository, `httpx`, and a
> laptop CPU; the larger `pytest` and a laptop GPU were measured later. Each
> section says what its numbers do not show.

![The search tab: a question, the time each stage took, and the results](docs/images/search.jpg)

## Try it

### Everything in Docker

PostgreSQL, Qdrant, Redis, the API with the web page, and the background
worker. Docker needs about 5 GB of memory, most of it for the two models.

```console
$ docker compose --profile app up -d --build
```

Then open <http://127.0.0.1:8000>, choose **Add a repository** and paste its
address, such as `https://github.com/pallets/itsdangerous`. The page clones it,
indexes its code, reads its history and shows how far along it is. The first
build downloads PyTorch (the image is 2.4 GB), and the first index downloads
the embedding model.

If another program uses port 8000 on this machine, `localhost:8000` can reach
that program instead. `codesearch serve` says so when it starts; the address
it prints, with `127.0.0.1`, is always this application.

The same from the command line, with a repository already cloned:

```console
$ git clone https://github.com/pallets/itsdangerous repos/itsdangerous
$ docker compose exec api codesearch index /repos/itsdangerous --repo itsdangerous
$ docker compose exec api codesearch history /repos/itsdangerous --repo itsdangerous
```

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

The Ask tab needs a language model to write the answer. By default that is a
free one on your own machine, served by [Ollama](https://ollama.com), so no
key and no account are needed:

```console
$ ollama pull qwen2.5-coder:3b
```

Nothing leaves the machine. If Ollama is not running or does not have the
model, asking says so at once, with the command that is missing. This was
tried with the application started from the command line next to Ollama, and
with `deploy/runpod/pod.sh answers` in a plain Ubuntu container. It was not
tried from inside the Docker containers, which would need
`CODESEARCH_OLLAMA_URL` to point at the machine Ollama runs on.

A paid API can write the answers instead (`CODESEARCH_ANSWER_PROVIDER=anthropic`
and a key in `.env`). The page says next to the button which of the two it is
and what an answer costs. [Answers](#answers) has what each was measured to
do.

### The page

**Repositories** are managed on the page. *Add a repository* takes an https
address; *Update* fetches what is new and indexes it; *Remove* asks first, then
deletes the index, the history and the clone. Each is a job with a progress
bar, and the other repositories can be searched while it runs. Clones contain
git's data only, no checked-out files: everything is read from there.

**Search** has five modes, named for what they do: *Smart* (recommended) looks
by name, by words and by meaning and rereads the best results to rank them;
*Fast* does the same without rereading; *By meaning*, *By keywords* and *By
exact name* are each of the three alone.

![The ask tab: an answer whose citations link to the sources below it](docs/images/ask.jpg)

**Ask**: the model answers from the eight best search results, and each `[n]`
links to the source it cites. With the free model an answer takes about a
minute on a laptop without a GPU. That minute is not
spent looking at a spinner: each stage appears as it ends, then the sources,
then the answer a claim at a time as the model writes it, and the checked
answer replaces it when it is complete (`/api/ask/stream`, server-sent events;
`/api/ask` returns the same answer in one piece).

| | |
|---|---|
| ![Impact](docs/images/impact.jpg) | ![History](docs/images/history.jpg) |
| **Impact**: what depends on a definition, by distance, with how each link was found. | **History**: ask which change did something; the pull requests, issues and commits behind it, and the definitions they changed. |

The History tab needs no command: the first time it is opened for a repository
its history is read, and a search typed meanwhile runs as soon as that is done.

### From the command line

```console
$ codesearch add https://github.com/pallets/flask   # clone, index, read the history
$ codesearch update flask                           # fetch what is new
$ codesearch remove flask                           # asks first
$ codesearch search "how are redirects followed" --repo httpx
$ codesearch ask "How does the client pick a transport for a request?" --repo httpx
$ codesearch impact Client.send --repo httpx
$ codesearch changes "When was the proxies argument deprecated?" --repo httpx
$ codesearch changes Client.send --repo httpx      # the history of one definition
```

### On a rented GPU

On a laptop CPU the two models are the slow part: indexing httpx took 49
minutes, and Django would take most of a day. `deploy/runpod/pod.sh` is for a
rented GPU machine that has no Docker inside, such as a RunPod pod. Its `setup`
installs everything and ends with `codesearch device`, which says where the
models will run and proves the GPU works before any time is spent on it. The
machine needs NVIDIA driver 580 or newer (CUDA 13.0). The top of the script
lists its other commands.

What has been run, and what has not:

- `dev/pod-check.sh` runs that script in a plain Ubuntu container, with the
  CPU build of PyTorch: install, the whole test suite against the services
  the script installed, index, history, a question of each kind, and a
  restart that has to find its data.
- The GPU build installs through the same script on a machine without a GPU;
  told to use the GPU anyway, every command refuses instead of running at CPU
  speed.
- Django (2,941 files, 34,970 commits) was indexed with a stand-in for the
  embedding model, to see that everything else holds at that size: the index
  in 150 s (36,377 chunks, 104,085 graph edges), the history in 20 minutes,
  both stores in agreement afterwards, and a search without the reranker in
  150 ms. It also showed that indexing held every vector in memory at once,
  which a small repository hides; vectors are now read back a batch at a time.
- The models have run on a laptop GPU, an NVIDIA RTX 2050 with 4 GB
  ([timings](#where-the-time-goes)), but the script has not been run on
  a real pod.

## Results so far

All on `encode/httpx` at tag 0.28.1: 89 files, 1,425 symbols, 1,512 chunks.
[A second repository](#a-second-repository-pytest) repeats the question sets
that nobody wrote by hand on `pytest-dev/pytest`, four times larger.

### Search

A question counts as answered only if the right function, class or
documentation section is among the results; the right file is not enough.

Main set, 75 questions ([report](benchmarks/results/httpx.md)):

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| symbol | 48.0% | 49.3% | 49.3% | 0.484 |
| keyword (BM25) | 32.0% | 54.7% | 68.0% | 0.418 |
| semantic | 48.0% | 85.3% | 92.0% | 0.636 |
| hybrid (fusion only) | 69.3% | 88.0% | 98.7% | 0.787 |
| hybrid + rerank | 85.3% | 96.0% | 98.7% | 0.898 |

Second set, 34 questions ([report](benchmarks/results/httpx-holdout.md)):

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| hybrid (fusion only) | 76.5% | 94.1% | 94.1% | 0.836 |
| hybrid + rerank | 79.4% | 94.1% | 97.1% | 0.866 |

Third set, 81 questions that nobody wrote for this project
([report](benchmarks/results/httpx-issues-code.md)). Each is the opening of a
real bug report, word for word, and the expected answers are the definitions
that the commit closing the report changed. It is hard on purpose: the
reporter describes a symptom, not the code, and a fix sometimes lands next to
the cause.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| semantic | 18.5% | 38.3% | 50.6% | 0.271 |
| hybrid (fusion only) | 22.2% | 40.7% | 51.9% | 0.306 |
| hybrid + rerank | 21.0% | 50.6% | 64.2% | 0.340 |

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
   Hybrid + rerank did not move (78.7% / 92.0% / 98.7%, MRR 0.851 on the main
   set). Fusion alone lost 5.4 points of Recall@1 there and gained 2.7 of
   Recall@5.
5. **Tests left out.** The audit had noted that tests often rank above the
   code they test. Counting showed how often: of the 30 candidates the
   reranker reads, 8 on average were tests. The combined search now leaves
   test files out unless the question mentions tests or is a bare name, and
   the page says when it did. Both sets had been inspected by then, so the
   third set was built first, and measured before and after with the same
   command:

   | Hybrid + rerank | Before | After |
   |---|---|---|
   | main set | 78.7% / 92.0% / 98.7%, MRR 0.851 | 85.3% / 96.0% / 98.7%, MRR 0.898 |
   | second set | 79.4% / 91.2% / 97.1%, MRR 0.855 | 79.4% / 94.1% / 97.1%, MRR 0.866 |
   | third set | 13.6% / 42.0% / 56.8%, MRR 0.261 | 21.0% / 50.6% / 64.2%, MRR 0.340 |

6. **Two suspects cleared.** On the third set the right answer is missing
   from those 30 candidates for a third of the questions, and a fifth of
   what the reranker reads is cut at its 512-token limit. Both were measured
   with tests already left out. Reading 50 candidates: 86.7% / 98.7% on the
   main set, 79.4% / 94.1% on the second, 21.0% / 65.4% on the third
   (Recall@1/@10): one question gained here, one lost there, for two thirds
   more time. Reading up to 1,024 tokens: 84.0% / 98.7%, 79.4% / 97.1% and
   23.5% / 65.4%, again within a question or two either way. Neither was
   adopted. What limits the third set is not how much the reranker reads.

What to keep in mind:

- No numeric setting was tuned on any set: the fusion constant and the pool
  sizes are the conventional ones, and the two alternatives tried in step 6
  were rejected.
- The first two sets were written and audited alongside the code, and no
  one independent has reviewed them. The third is generated
  from GitHub and git by `benchmarks/build_issue_code_questions.py`, with no
  question picked or dropped by hand.
- None of the three sets has a test as an expected answer; the third leaves
  tests out of its answers by construction. So they show what leaving tests
  out gains and cannot show what it costs someone who is looking for a test.
  The rule that keeps tests in is covered by tests of its own
  (`tests/test_code_only_search.py`), not by a benchmark.
- On bug reports the reranker earns its time in the first five and ten
  results and adds nothing at the very top: fusion alone puts the right
  definition first just as often (22.2% against 21.0%). It was
  probably trained on questions and their answers, and a bug report is
  neither.
- The samples are small: one question is 1.3 points in the main set, 2.9 in
  the second and 1.2 in the third.
- For a plain-words question only the implementing code counts. A
  documentation page about the same thing is scored as a miss.
- The keyword row moved by one question when the index was rewritten for
  step 5, though keyword search itself did not change. The likely cause,
  not verified: Qdrant keeps term statistics per storage segment, and a
  rewrite spreads the chunks over the segments differently.
- The models ran on a laptop CPU; [Where the time goes](#where-the-time-goes)
  has the timings. The time column of these three reports was taken with
  other work running on the machine and overstates them.

### Answers

`codesearch ask` gives the eight best results to `claude-opus-5-5` and checks
every citation in the answer against them. The threshold was fixed before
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
- These numbers are from before the search left test files out (step 5
  above). The model now receives code where it used to receive some tests,
  and search finds a correct source among the first eight for more
  questions, so the answers should be no worse. That was not measured: the
  run costs about $2.50.

**With a free model.** The same questions and the same eight sources, with
the answer written on the laptop itself by a model served by
[Ollama](https://ollama.com). Two were measured: a 3B model on both sets
(reports: [main](benchmarks/results/answers-httpx-qwen2.5-coder-3b.md),
[second](benchmarks/results/answers-httpx-holdout-qwen2.5-coder-3b.md)) and a
4B one on the second
([report](benchmarks/results/answers-httpx-holdout-qwen3.5-4b.md)).

| | Claude Opus | qwen3.5:4b | qwen2.5-coder:3b |
|---|---:|---:|---:|
| Answered, citing a correct source: second set | 94.1% (32/34) | 91.2% (31/34) | 79.4% (27/34) |
| The same, when a correct source was retrieved | 100% (32/32) | 96.9% (31/32) | 84.4% (27/32) |
| Main set, measured before claims (see below) | 98.7% (74/75) | not run | 85.3% (64/75) |
| Citations that match no source | 0 | 0 | 0 |
| An answer takes | about 6 s | about 65 s on a laptop CPU | about 45 s |
| Size of the model | | 3.3 GB | 1.9 GB |
| Cost of the run | $0.73 | nothing | nothing |

- The 4B model comes within one question of Claude on what can be checked
  automatically. It is not the default, because in 16 GB of memory it does not
  fit next to the two search models: it was measured alone, from sources kept
  by an earlier run. Where there is more memory, or a GPU, set
  `CODESEARCH_OLLAMA_MODEL=qwen3.5:4b`.
- An answer is a list of claims, and the model cannot write a claim without
  the one source that shows it: the form of the reply is enforced while it is
  generated. It used to be free text with a list of citations. Claude and the
  4B model marked in their text which source supported what; the 3B model
  marked nothing, and in a quarter of its answers listed all eight sources,
  which made "cites a correct source" partly luck. Its second-set score in
  that form was 85.3% (29/34). One source per claim gives 79.4% (27/34):
  lower, and this time each claim can be checked. It now cites 2.3 sources an
  answer, and never all eight. Its main-set number above and its numbers on
  the questions about calls are from the earlier form and were not measured
  again.
- Of the 7 questions the 3B model loses on the second set, in 2 search found
  no correct source (Claude loses the same two), in 3 it cited a source other
  than the one the benchmark expects, and in 2 it wrote a correct answer but
  marked it as none, which is not counted. It now decides that last, once the
  claims are written; asked first, it declared "no answer" more often.
  Neither model invented a citation.
- A citation that checks out says where to look, not that every sentence is
  right, and this is where a 3B model differs most from Claude. One answer
  read in full (how `Response.close` ends up in `SyncByteStream.close`) had
  the chain right and cited it, and added two things that are not so: that
  `SyncByteStream.close` raises `NotImplementedError`, and that
  `SyncByteStream` is a subclass of `ByteStream`. With a model this small,
  open the lines it cites.
- A correct source is among the eight for 73 of the 75 questions and 32 of
  the 34, as it was before calls were put among the sources.
- What is free is the model, not the electricity or the wait: without a GPU
  an answer takes most of a minute, where Claude takes six seconds. A larger
  free model on a rented GPU is set up by one command
  (`deploy/runpod/pod.sh answers MODEL`) and was not measured.

### Reference graph

Every call the resolver handles was compared with what
[Jedi](https://github.com/davidhalter/jedi), an independent analyzer that
infers types, finds for the same call
([report](benchmarks/results/graph-httpx.md)).

| How the target was found | Agree | Disagree | Precision |
|---|---:|---:|---:|
| same file | 266 | 13 | 95.3% |
| through imports, including re-exports | 1,042 | 11 | 99.0% |
| `self.method` on the enclosing class | 102 | 0 | 100% |
| on a base class | 28 | 0 | 100% |
| through what a variable or an attribute holds | 614 | 0 | 100% |
| by a unique name, a guess | 4 | 3 | 57.1% |

Overall the two agree on 2,056 of the 2,083 calls both resolve (98.7%). Of the
calls Jedi resolves to a definition in the repository, the resolver finds
98.3%. How that number came about:

1. **35%** at first: names that reach a module through `from x import *` were
   not followed, and httpx builds its whole public interface that way.
2. **77.9%** with those followed. All 429 calls still missed had one shape, a
   method called on a variable: `client.get(...)`, `response.read()`. Several
   classes have a `get` and a `read`, so the name alone settles nothing.
3. **94.3%** by reading what the variable holds off the code around it: an
   annotation (`request: Request`), the call that made it
   (`client = httpx.Client()`, `with httpx.Client() as client`), or the return
   annotation of that call (`response = client.get(url)`). This is no type
   checker. At this step the order of statements was not followed, so a name
   counted only if everything that binds it says what it binds: one
   assignment that says nothing and the name was unknown.
4. **94.9%** with two things the chains of calls below turned out to need.
   What a class assigns to its own attributes is kept
   (`self.headers = Headers(...)`), so that `response.headers.get(...)` in
   another file leads to `Headers.get`, and so does `self.headers.get(...)`
   in a subclass that never assigns it. And a variable may hold one of several
   classes (`stream: SyncByteStream | AsyncByteStream`, or an attribute that
   different methods assign different things): a call on it then counts only
   if every one of those classes that has the method leads to the same place.

5. **97.1%** by looking a name up in the enclosing functions before the
   module, as Python does. More than half of what was still missed was a
   function defined inside another one and called by name.
6. **98.1%** by following the order of statements, as far as their layout
   shows it. A name holds what was bound to it last before the call: in
   `url = URL(url)` followed by `url = url.copy_with(...)`, the second line
   calls `URL.copy_with`, whatever the parameter `url` was annotated as. A
   binding under an `if` or inside a loop may not have happened, so it adds an
   alternative instead of replacing what was there, and in a loop what is
   bound further down comes round again. On the same footing:
   `headers, stream = encode_request(...)` gives `stream` the second item of
   the tuple that function declares; `a if test else b` gives one of the two;
   `assert isinstance(x, T)`, `if isinstance(x, T):` and
   `if not isinstance(x, T): raise` say what `x` holds from there on, for a
   name or for an attribute such as `request.stream`. An attribute a class
   assigns in terms of itself (`self.url = self.url.copy_with(...)`) holds
   what its other assignments say.

None of the 614 links found through what a variable holds disagrees with
Jedi, which is what the strictness is for: if one of the bindings that may be
in force says nothing, the name is unknown there. For one call Jedi names
three definitions, because the object may be of three classes; naming one of
them counts as agreeing.

What it shows about the guesses: nearly all calls that used to be resolved by
a unique name are now resolved properly, and of the 7 that are left, 3 are
wrong. There were 12, 8 of them wrong, until a method name that Python's own
lists, dicts, sets, strings and files also have (`append`, `get`, `read`) was
no longer guessed: on an object nothing describes, such a call is far more
often on one of those than on the one class in the repository with that
method. The page marks the guesses, and they are the first thing to doubt in
an impact report. Of the 8 calls still missed, 6 are on a loop variable
(`for child in self.children: child.decode(...)`), which takes the types
inside a container; the rest are in tests, on a fixture that nothing annotates
or four calls deep, further than a description is followed.

An index stores what the analyzer made of each file, and reads it back for
the files that did not change. It also records which version of the analyzer
wrote it: an index written by another version is rebuilt on its next update
rather than read with a meaning it was not written with.

### Following calls

Some questions cannot be answered by finding text that resembles them. "How
does a call to `Client.get` end up in `HTTPTransport.handle_request`?" needs
the functions in between, which the question does not name. "What happens
when `Client.send` is called?" needs the functions it calls. So before an
answer is written, the call graph is asked:

- when a question names two definitions that calls lead between, the code
  along those calls is put first among the sources, each function at the
  piece where it makes the next call;
- when it names one function, that function comes first and what it calls
  comes after it, in the order of the calls.

The model is told which sources came from the graph and how they are laid
out, and the page marks them.

Measured on 90 such questions ([questions](benchmarks/httpx-chains.toml),
[report](benchmarks/results/httpx-chains.md)), with the 8 sources an answer
gets. Which function calls which was decided by Jedi, not by this project's
graph, so the graph is measured against paths it did not produce:

| Sources from | Everything needed is there | One function between | Two between | What a function calls |
|---|---:|---:|---:|---:|
| search alone | 34.4% | 75.0% | 5.0% | 0.0% |
| search, then the calls | 97.8% | 100% | 100% | 93.3% |

- Following the calls takes 4 seconds for the 90 questions together. No model
  is involved, so an answer costs what it did: one call, eight sources.
- All 60 chains between two functions are whole. Before the order of
  statements was followed (step 6 above) it was 58 of 60, and the two missed
  both ended in `self.stream.close()`: `stream` gets its value from
  `headers, stream = encode_request(...)`, and only the order of the
  statements says that this is what `self.stream = stream` then assigns.
- The two questions left are about functions that call seven and eight
  others. The graph has every one of them; five fit beside the function itself
  and the two search results that are always kept.
- A guess by name is never followed. A chain built on one would present the
  guess as how the code runs.
- The questions come from templates and name their functions exactly. A
  question that names none ("what happens when I make a request?") is answered
  from search alone, as before.

Then the answers. A free model small enough for a laptop without a GPU
(`qwen2.5-coder:3b`, 3 billion parameters, served by Ollama) answered the 90
questions from those sources
([report](benchmarks/results/httpx-chains-answers-qwen2.5-coder-3b.md)):

| | All | One function between | Two between | What a function calls |
|---|---:|---:|---:|---:|
| Answered | 100% (90/90) | 100% | 100% | 100% |
| Names, in its text, every function it has to | 93.3% (84/90) | 100% | 100% | 80.0% |
| Cites every one of them | 87.8% (79/90) | 92.5% | 95.0% | 76.7% |

(Measured before answers were made of claims, when the model listed its
sources apart from its text; see [Answers](#answers).)

- An answer takes about 50 seconds on that laptop: 2,200 tokens to read at 57
  a second, 175 to write at 15 a second. It costs nothing and nothing leaves
  the machine.
- The prompt tells the model what the graph found, by name: "`Client.get`
  calls `Client.request`, which calls `Client.send`". At first it only said
  that the first sources were a chain, in order. On the 26 questions answered
  both ways, that gave 16 answers, 14 of which named the right functions, and
  3 that never ended; with the names, 26 answers, all 26 naming them, none
  unfinished. A model this small does not work a chain out from eight pieces
  of code, but it explains one it is given and cites the code for it.
- A small model sometimes starts well and then repeats one sentence until it
  is stopped. The text of a local answer is limited in length while it is
  written, what it repeats is dropped, and an answer that was cut off anyway
  is asked for once more with a little chance in its choice of words (and a
  fixed seed, so that it is still repeatable). Penalising repetition was
  tried and made the model avoid the very names the answer is about.
- Lists of what a function calls are where it is weakest: it names the
  functions the prompt lists but cites fewer of their sources, and of 7 or 8
  calls only 5 have a source at all.
- The names in the prompt come from this project's graph. Where the graph is
  wrong the answer will be too; how often that is, is in the table above.
  And a name in the text and a citation are what can be checked without
  reading: whether the sentences around them are right was read for a few
  answers, not measured.
- The 4B model (`qwen3.5:4b`) was asked the first 53 of these questions, all
  of them chains between two functions, before the run was stopped: it
  answered all 53 and cited every function in each, where the 3B model cites
  them all in 49 of the same 53
  ([report](benchmarks/results/httpx-chains-answers-qwen3.5-4b.md)). It was
  stopped because with a long question in memory the model takes 5 GB, and on
  a 16 GB laptop that left other programs without memory.
- Claude was not asked these questions: 90 paid answers, about $2.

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
- Requests take turns at the two models, one at a time, because they use every
  core or all of a small GPU. Nothing else waits for them: a search by name
  answers in its milliseconds while another request is reranking, and a search
  that did have to wait says so in a stage of its own, "wait for models".
- These are CPU numbers. On a laptop GPU, an NVIDIA RTX 2050 with 4 GB, the
  same benchmarks give the same results with reranking, at 2.5 s a question
  for code instead of 11.3 s, and 3.3 s for history instead of 11.7 to 14.7 s.
- Two processes that each load the models do not fit in 4 GB of GPU memory
  at once. Windows then moves part of it to system memory, and reranking
  becomes many times slower, so long jobs there run one after the other.

### A second repository: pytest

The question sets that nobody wrote by hand were generated again, by the same
scripts and with no question picked or dropped, for `pytest-dev/pytest` at
`67b5a463f2d6` (10.0.0.dev0): 288 files, 8,405 symbols, 6,709 chunks and
17,942 commits, about four times httpx. Nothing was tuned on them, and each
was measured once, with reranking on the GPU.

Code, 342 questions from bug reports: where is the code a report is about?
([questions](benchmarks/pytest-issues-code.toml),
[report](benchmarks/results/pytest-issues-code.md)):

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| symbol | 5.6% | 11.7% | 12.9% | 0.077 |
| keyword (BM25) | 8.5% | 18.1% | 24.0% | 0.126 |
| semantic | 12.0% | 26.3% | 32.5% | 0.177 |
| hybrid (fusion only) | 16.7% | 35.7% | 43.6% | 0.247 |
| hybrid + rerank | 22.5% | 38.9% | 48.0% | 0.292 |

History, 1,194 questions from issues: which commit fixed this?
([questions](benchmarks/pytest-history-issues.toml),
[report](benchmarks/results/history-pytest-issues.md)):

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| keyword (BM25) | 17.1% | 30.9% | 36.2% | 0.228 |
| semantic | 21.8% | 38.0% | 45.7% | 0.287 |
| hybrid (fusion only) | 26.4% | 43.6% | 51.3% | 0.342 |
| hybrid + rerank | 41.5% | 56.3% | 58.5% | 0.477 |

What to keep in mind:

- Each layer adds here too. For code, fusion lifts Recall@1 from 12.0% to
  16.7% and the reranker to 22.5%; for history, from 21.8% to 26.4% and then
  41.5%. On pytest's history, fusion is ahead of semantic search alone at
  every depth, which on httpx it was not.
- Against httpx's sets of the same kind, the right definition comes first as
  often (22.5% against 21.0%) and is among the first ten less often (48.0%
  against 64.2%): there are four times as many places to look. The right
  commit comes first for 41.5% of pytest's issues, against 50.6% of httpx's.
- Many of pytest's early issues were moved from Bitbucket and open with
  "Originally reported by: ...". The generator keeps every issue as written,
  so those questions start with that line.
- Questions in plain words have not been written for pytest. A few asked by
  hand gave mixed results: one about how conftest files are found returned
  the hook specifications that mention them, not the code that finds them.
- Written answers were measured on httpx only, not on pytest. The question sets
  are in English; questions in other languages were not measured.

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

| Phase | Scope | State |
|------:|-------|-------|
| 0 | Foundation: project, tests, CI, Docker Compose (PostgreSQL, Qdrant, Redis), API skeleton, migrations | done |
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
| 11 | Better results: test files left out of the combined search; calls on a variable resolved through what it holds | done |
| 12 | Running on a rented GPU: device setting, GPU build of PyTorch, an install script for a machine without Docker | done, except on a rented GPU; the models have run on a laptop one |
| 13 | Following calls: the calls a question asks about are among the sources of its answer. Answers from a free model on the machine itself, measured against the paid one | done; a larger free model on a GPU not measured |
| 14 | Ready for use by more than one person: requests wait only for the models, not for each other; answers shown as they are written; failures that pass by themselves retried; faults found in a review fixed | done; see below |
| 15 | A product name that says what it is (Code Search). Repositories added, updated and removed from the page, with progress; history read by itself on first use; commits shown with their pull requests and issues; search modes named in plain words; examples made from each repository | done |
| 16 | Every bug found fixed, then the whole application checked end to end, on a second repository (pytest) too | done; see below |

Phase 14 fixed what a review of the whole code found, each with a test:

- a reply from Claude without text, or with JSON cut short, failed the request
  instead of being reported as an answer cut off;
- the fallback model and the prices were fixed to the default model: set to
  another one, every question failed or was priced wrong. Models are now priced
  from a list (`CODESEARCH_ANSWER_INPUT_PRICE` and `_OUTPUT_PRICE` for others),
  and only a model that can decline is given a fallback;
- connections to PostgreSQL that died with a restart of the database failed the
  next requests; they are tried before use;
- one lock covered whole requests, so a search by name waited behind someone
  else's reranking; it now covers the models alone;
- a hit whose row was missing failed an answer instead of being left out, as it
  is from a search;
- the background job: Redis handed a job that ran longer than an hour to a
  second worker, and a fetch or a database that was out of reach for a moment
  lost the push. The visibility timeout is a day, and such failures are retried
  six times with growing pauses;
- a GPU that ran out of memory failed the indexing; the batch is now halved
  until it fits;
- a search by name put only `tests/` at the top level after the code, not the
  test files elsewhere that every other search recognises;
- `.env`, `repos/` and the page were looked for in the directory a command ran
  from; they are found in the project wherever it runs from;
- `search` and `changes` loaded the models before saying that `--mode` was
  wrong;
- what a function calls was looked up by reading every edge of the snapshot;
  an index serves it now (migration 0012).

Phase 16 fixed what a second, larger repository (`pytest-dev/pytest`, with
its code under `src/`) and a hunt for hidden faults turned up, each with a
test that failed before:

- imports in a `src/` layout (`from _pytest.pathlib import ...`) were not
  followed: pytest's graph had 7,826 links and has 16,519. Checked against
  Jedi on pytest, the resolver found 37.3% of the calls and finds
  93.8%, with a precision of 96.2%
  ([report](benchmarks/results/graph-pytest.md));
- a function used through a module-level alias
  (`checked_call = _maker.checked_call`) had no dependents in Impact;
- the rule that leaves tests out fired on the word "test", and on pytest
  nearly every question has it. It now looks at how the question uses the
  word, and tells a project about testing from its own names;
- keyword search weighed a word by how rare it was across every indexed
  repository, so adding one reordered the results of all the others: with
  pytest added, 74 of the 335 history questions on httpx moved. Each
  repository now counts its own words (migration 0014), and the httpx results
  are again exactly those measured with httpx alone;
- "Merge pull request #1 from someone/branch" and "Fix the tests (#3)" were
  linked to this repository's #1 and #3, though the numbers were a fork's.
  They are told apart by date: a merge happens while its pull request is open,
  and no commit is made for a number after it was closed. On pytest 27 wrong
  links went, and none of the 1,322 commits of real pull requests changed;
- managing repositories from the page: removing one deleted a clone that
  another one used; a tag moved on the remote, or a renamed default branch,
  stopped every later update; a project moved elsewhere lost track of its
  clones; a plain folder was taken for a clone; a second address under a name
  already in use was silently ignored; links to commits could point at the
  wrong page;
- another site open in the same browser could call the API, and so could a
  page reaching 127.0.0.1 through a DNS name of its own (DNS rebinding); both
  are refused;
- a remote that asked for a password left Git Credential Manager waiting for
  a login window nobody saw, and every later job behind it;
- a job that was running when the server restarted stayed on the page as
  running; the page now says so and offers Update.

Then the whole application was used end to end. A repository was
added from the page, searched, asked about, its impact and history looked up,
updated and removed, after which nothing of it was left in either store. The
server was stopped half way through a download and half way through reading
the history, and Update finished the job with both stores in agreement. A
real push went through a signed webhook to a Celery worker, its messages
late, twice and out of order, and the index ended at the tip. The page was
checked at phone width, the guards against other sites with real requests,
and `dev/from-zero.sh` ran from a clean copy in Docker. After all of it the
benchmarks of hybrid + rerank are the same on every set, with one question
better among the bug reports, and 587 tests pass.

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

`uv sync` installs the CPU build of PyTorch, which is all a machine without a
GPU can use and a fraction of the size. With an NVIDIA GPU it is
`uv sync --no-default-groups --group gpu --group dev`, and from then on
`uv run --no-sync`, or `uv run` puts the default build back. `CODESEARCH_DEVICE`
chooses where the models run: `auto` (the default), `cpu`, or `cuda`, which
fails if the GPU cannot be used.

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
  llm.py          the model that writes an answer: Claude, or one served by Ollama
  evaluation.py   benchmarks: questions, hit rules, Recall@K, MRR
  repositories.py add, update and remove repositories, as background jobs
  service.py      what the application can do, behind one object
  timing.py       how long each stage of a request took
  api.py          HTTP API: the calls the page makes, health, the GitHub webhook
  worker.py       Celery job that indexes a pushed commit
  cli.py          the `codesearch` command
web/              the page: React and TypeScript, built with Vite
migrations/       database schema, one hand-written SQL step per change
benchmarks/       question sets and the reports they produced
deploy/runpod/    install and run everything on a rented GPU machine that has no Docker
dev/              a VM that runs Docker, and scripts that check the quick start and the GPU installation from zero
tests/
  invariants.py   properties every chunking must satisfy
docs/adr/         architecture decision records
```
