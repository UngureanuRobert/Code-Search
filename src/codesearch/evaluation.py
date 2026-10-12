"""Retrieval benchmark: questions with known answers, scored per search mode."""

from __future__ import annotations

import dataclasses
import json
import re
import statistics
import time
import tomllib
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import Connection

from codesearch import store
from codesearch.answering import Answer, Source
from codesearch.search import CommitHit, Followed, Hit
from codesearch.timing import Stages

Search = Callable[[str], list[Hit]]
HistorySearch = Callable[[str], Sequence[CommitHit]]
CUTOFFS = (1, 5, 10)


@dataclass(frozen=True, slots=True)
class Question:
    id: str
    category: str
    text: str
    expect: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Target:
    """Where a correct answer lives: a definition, or one line of a document."""

    path: str
    start_line: int
    end_line: int
    qualname: str | None = None


@dataclass(frozen=True, slots=True)
class ModeResult:
    recall: Mapping[int, float]
    mrr: float
    milliseconds: float
    recall_by_category: Mapping[str, float]
    ranks: Mapping[str, int | None] = field(default_factory=dict)
    """Per question id, the position of the first correct result; None if there was none."""


def load_questions(path: Path) -> list[Question]:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    questions = [
        Question(item["id"], item["category"], item["text"], tuple(item["expect"]))
        for item in data["question"]
    ]
    ids = [question.id for question in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("question ids must be unique")
    return questions


def resolve_targets(connection: Connection, snapshot_id: int, question: Question) -> list[Target]:
    """Turn ``path::qualname`` and ``path#text on the line`` into line ranges.

    A target that cannot be found is an error, not a miss: a benchmark whose
    answers do not exist would silently report a lower score.
    """
    targets = []
    for spec in question.expect:
        if "::" in spec:
            path, qualname = spec.split("::", 1)
            span = store.find_symbol_span(connection, snapshot_id, path, qualname)
            if span is None:
                raise ValueError(f"{question.id}: no symbol {qualname!r} in {path}")
            targets.append(Target(path, span[0], span[1], qualname))
        else:
            path, _, needle = spec.partition("#")
            found = store.find_text_line(connection, snapshot_id, path, needle)
            if found is None:
                raise ValueError(f"{question.id}: {needle!r} not found in {path}")
            # Naming the section makes every chunk of a long section count,
            # just as every part of a long function does.
            line, section = found
            targets.append(Target(path, line, line, section))
    return targets


def is_hit(hit: Hit, target: Target) -> bool:
    """A result counts only if it is the right definition, not merely the right file.

    It must be the chunk of that symbol (whole, or one of its parts), or a
    chunk that contains the whole definition, as when a small class is kept
    in one piece and the target is one of its methods.
    """
    if hit.path != target.path:
        return False
    if target.qualname is not None and hit.symbol == target.qualname:
        return True
    return hit.start_line <= target.start_line and hit.end_line >= target.end_line


def first_hit_rank(hits: Sequence[Hit], targets: Sequence[Target]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if any(is_hit(hit, target) for target in targets):
            return rank
    return None


def evaluate(
    questions: Sequence[Question],
    targets: Mapping[str, Sequence[Target]],
    modes: Mapping[str, Search],
    echo: Callable[[str], None] = lambda message: None,
) -> dict[str, ModeResult]:
    """Run every question through every mode. Each mode must return at least 10 results."""

    def rank_with(search: Search) -> Callable[[Question], int | None]:
        return lambda question: first_hit_rank(search(question.text), targets[question.id])

    return _run(questions, {name: rank_with(search) for name, search in modes.items()}, echo)


@dataclass(frozen=True, slots=True)
class Chain:
    """A question that names definitions, and the calls an answer to it has to show.

    Either two definitions and the ways from the first to the second, or one
    definition (``end`` is then empty) and, as its single path, what it calls.
    """

    id: str
    category: str
    text: str
    start: str
    end: str
    paths: tuple[tuple[str, ...], ...]
    """Every shortest way from ``start`` to ``end``: the definitions in between, in order."""


@dataclass(frozen=True, slots=True)
class ChainResult:
    complete: float
    """Share of questions whose sources hold the start and every definition of one path."""
    links: float
    """Mean share of the definitions an answer needs that the sources hold."""
    complete_by_category: Mapping[str, float]
    coverage: Mapping[str, float] = field(default_factory=dict)
    """Per question id, the share of the needed definitions that was found."""


ChainTargets = tuple[Target, Sequence[Sequence[Target]]]


def load_chains(path: Path) -> list[Chain]:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    return [
        Chain(
            item["id"],
            item["category"],
            item["text"],
            item["start"],
            item.get("end", ""),
            tuple(tuple(way) for way in item["paths"]),
        )
        for item in data["chain"]
    ]


def resolve_chain_targets(connection: Connection, snapshot_id: int, chain: Chain) -> ChainTargets:
    """The line ranges of the start of a chain and of what lies between its ends."""

    def target(spec: str) -> Target:
        path, qualname = spec.split("::", 1)
        span = store.find_symbol_span(connection, snapshot_id, path, qualname)
        if span is None:
            raise ValueError(f"{chain.id}: no symbol {qualname!r} in {path}")
        return Target(path, span[0], span[1], qualname)

    return target(chain.start), [[target(spec) for spec in way] for way in chain.paths]


def chain_coverage(hits: Sequence[Hit], targets: ChainTargets) -> float:
    """How much of what explains a chain the sources hold: 1.0 for the start and one whole path.

    The end is not counted. The question names it, and to explain how a call
    gets there one has to read the callers, not the function reached.
    """
    start, paths = targets

    def held(target: Target) -> bool:
        return any(is_hit(hit, target) for hit in hits)

    return max((held(start) + sum(held(link) for link in way)) / (1 + len(way)) for way in paths)


def evaluate_chains(
    chains: Sequence[Chain],
    targets: Mapping[str, ChainTargets],
    modes: Mapping[str, Search],
    echo: Callable[[str], None] = lambda message: None,
) -> dict[str, ChainResult]:
    """For every way of gathering sources: do they hold the calls a question asks about?"""
    results = {}
    for name, search in modes.items():
        started = time.perf_counter()
        coverage = {
            chain.id: chain_coverage(search(chain.text), targets[chain.id]) for chain in chains
        }
        by_category: dict[str, list[bool]] = defaultdict(list)
        for chain in chains:
            by_category[chain.category].append(coverage[chain.id] == 1.0)
        results[name] = ChainResult(
            complete=sum(share == 1.0 for share in coverage.values()) / len(chains),
            links=sum(coverage.values()) / len(chains),
            complete_by_category={
                category: sum(found) / len(found) for category, found in by_category.items()
            },
            coverage=coverage,
        )
        echo(f"{name}: done in {time.perf_counter() - started:.0f}s")
    return results


def render_chain_report(
    title: str, chains: Sequence[Chain], sources: int, results: Mapping[str, ChainResult]
) -> str:
    counts: dict[str, int] = defaultdict(int)
    for chain in chains:
        counts[chain.category] += 1
    lines = [
        f"# {title}",
        "",
        f"{len(chains)} questions, {sources} sources each. A chain is whole when the sources",
        "hold the function the question starts from and every function of one path to the end.",
        "",
        "| Sources from | Whole chain | Links found | " + " | ".join(counts) + " |",
        "|---|---:|---:|" + "---:|" * len(counts),
    ]
    for name, result in results.items():
        cells = " | ".join(f"{result.complete_by_category[category]:.1%}" for category in counts)
        lines.append(f"| {name} | {result.complete:.1%} | {result.links:.1%} | {cells} |")
    listed = ", ".join(f"{count} {category}" for category, count in counts.items())
    lines += ["", f"Whole chains by how many functions lie between the two named: {listed}."]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True, slots=True)
class ChainAnswer:
    """How one question about calls fared once a model wrote the answer."""

    id: str
    category: str
    given: float
    """Share of the definitions the answer needs that were among its sources."""
    answered: bool
    cited: float
    """Share of them that the answer cites."""
    model: str
    input_tokens: int
    output_tokens: int
    text: str = ""


def chain_naming(text: str, chain: Chain) -> float:
    """Of the functions an answer has to talk about, the share its text names.

    A citation says where to look; this says whether the answer itself tells
    the reader which functions are involved. A method counts by the last part
    of its name (``aclose`` for ``Response.aclose``), which is how prose
    refers to it. Where there are several paths, the best told one counts.
    """

    def share(path: Sequence[str]) -> float:
        names = [name.rpartition("::")[2].rpartition(".")[2] for name in path]
        told = [
            re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text) is not None
            for name in names
        ]
        return sum(told) / len(told) if told else 1.0

    return max((share(path) for path in chain.paths), default=1.0)


def render_chain_answers(
    model: str, records: Sequence[ChainAnswer], chains: Sequence[Chain] = ()
) -> str:
    """What the answers did with the chains they were given, as a Markdown section.

    With ``chains``, the questions the records answer, it also says how many
    answers name in their text every function they have to.
    """
    categories = list(dict.fromkeys(record.category for record in records))
    asked = {chain.id: chain for chain in chains}
    named = {r.id: chain_naming(r.text, asked[r.id]) for r in records if r.id in asked}

    def row(name: str, value: Callable[[Sequence[ChainAnswer]], str]) -> str:
        groups = [[r for r in records if r.category == category] for category in categories]
        return (
            f"| {name} | {value(records)} | " + " | ".join(value(group) for group in groups) + " |"
        )

    given = [record for record in records if record.given == 1.0]
    lines = [
        f"## Answers written by {model}",
        "",
        f"{len(records)} questions; for {len(given)} of them the sources held everything needed.",
        "",
        "| | All | " + " | ".join(categories) + " |",
        "|---|---:|" + "---:|" * len(categories),
        row("Answered", lambda group: _share(sum(r.answered for r in group), len(group))),
        row(
            "Cites everything an answer needs",
            lambda group: _share(sum(r.cited == 1.0 for r in group), len(group)),
        ),
        row(
            "Of what an answer needs, cited on average",
            lambda group: f"{sum(r.cited for r in group) / len(group):.1%}" if group else "n/a",
        ),
        row(
            "When the sources held it all: cites it all",
            lambda group: _share(
                sum(r.cited == 1.0 for r in group if r.given == 1.0),
                sum(r.given == 1.0 for r in group),
            ),
        ),
    ]
    if named:
        lines.append(
            row(
                "Names in its text every function it has to",
                lambda group: _share(
                    sum(named[r.id] == 1.0 for r in group if r.answered and r.id in named),
                    sum(r.id in named for r in group),
                ),
            )
        )
    return "\n".join(lines) + "\n"


def render_chain_records(chains: Sequence[Chain], results: Mapping[str, ChainResult]) -> str:
    """One JSON line per question: the share of its chain each way of gathering sources found."""
    return "".join(
        json.dumps(
            {
                "id": chain.id,
                "category": chain.category,
                "coverage": {name: result.coverage[chain.id] for name, result in results.items()},
            }
        )
        + "\n"
        for chain in chains
    )


def resolve_commit_targets(connection: Connection, repo: str, question: Question) -> frozenset[str]:
    """Turn ``#123`` (a pull request) and commit hash prefixes into commit hashes.

    As with code, an expected answer that is not in the stored history is an
    error, not a miss.
    """
    shas: set[str] = set()
    for spec in question.expect:
        if spec.startswith("#"):
            found = store.commits_of_pull_request(connection, repo, int(spec[1:]))
        else:
            found = store.commits_with_prefix(connection, repo, spec)
        if not found:
            raise ValueError(f"{question.id}: no commit for {spec!r}")
        shas.update(found)
    return frozenset(shas)


def evaluate_history(
    questions: Sequence[Question],
    targets: Mapping[str, frozenset[str]],
    modes: Mapping[str, HistorySearch],
    echo: Callable[[str], None] = lambda message: None,
) -> dict[str, ModeResult]:
    """Run every question about a change through every mode of history search.

    A result counts if it is a commit that made the change: one of the
    expected commits, or a commit of one of the expected pull requests.
    """

    def rank_with(search: HistorySearch) -> Callable[[Question], int | None]:
        def rank(question: Question) -> int | None:
            hits = search(question.text)
            expected = targets[question.id]
            return next((n for n, hit in enumerate(hits, start=1) if hit.sha in expected), None)

        return rank

    return _run(questions, {name: rank_with(search) for name, search in modes.items()}, echo)


def _run(
    questions: Sequence[Question],
    modes: Mapping[str, Callable[[Question], int | None]],
    echo: Callable[[str], None],
) -> dict[str, ModeResult]:
    """Time each mode over all questions; a mode gives the rank of its first correct result."""
    results = {}
    for name, rank in modes.items():
        started = time.perf_counter()
        ranks = {question.id: rank(question) for question in questions}
        elapsed = time.perf_counter() - started
        results[name] = _summarize(questions, ranks, elapsed)
        echo(f"{name}: done in {elapsed:.0f}s")
    return results


def _summarize(
    questions: Sequence[Question], ranks: Mapping[str, int | None], elapsed: float
) -> ModeResult:
    total = len(questions)
    found = [rank for rank in ranks.values() if rank is not None]
    by_category: dict[str, list[bool]] = defaultdict(list)
    for question in questions:
        rank = ranks[question.id]
        by_category[question.category].append(rank is not None and rank <= max(CUTOFFS))
    return ModeResult(
        recall={k: sum(rank <= k for rank in found) / total for k in CUTOFFS},
        mrr=sum(1 / rank for rank in found if rank <= max(CUTOFFS)) / total,
        milliseconds=1000 * elapsed / total,
        recall_by_category={name: sum(hits) / len(hits) for name, hits in by_category.items()},
        ranks=dict(ranks),
    )


def render_ranks(questions: Sequence[Question], results: Mapping[str, ModeResult]) -> str:
    """One JSON line per question with the rank it got in each mode.

    The report gives averages; this is what shows which questions a mode gets wrong.
    """
    lines = [
        json.dumps(
            {
                "id": question.id,
                "category": question.category,
                "ranks": {name: result.ranks.get(question.id) for name, result in results.items()},
            }
        )
        for question in questions
    ]
    return "\n".join(lines) + "\n"


def profile(
    questions: Sequence[Question], search: Callable[[str, Stages], object]
) -> dict[str, list[float]]:
    """Run every question once and collect, per stage, how long it took each time."""
    samples: dict[str, list[float]] = {}
    for question in questions:
        stages = Stages()
        search(question.text, stages)
        for name, milliseconds in stages.items():
            samples.setdefault(name, []).append(milliseconds)
    return samples


def render_profile(title: str, questions: int, samples: Mapping[str, Sequence[float]]) -> str:
    """Where the time goes, as a Markdown table: one row per stage.

    A stage does not run for every question (a bare name is never reranked),
    so each row says how many questions it ran for. The share is of all the
    time spent, which is what matters for the average question.
    """
    everything = sum(sum(values) for values in samples.values())
    lines = [f"# {title}", "", f"{questions} questions.", ""]
    lines += [
        "| Stage | Ran for | Mean ms | Median ms | Slowest ms | Share of the time |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, values in samples.items():
        share = sum(values) / everything if everything else 0.0
        lines.append(
            f"| {name} | {len(values)} | {statistics.fmean(values):.1f} | "
            f"{statistics.median(values):.1f} | {max(values):.1f} | {share:.1%} |"
        )
    mean = everything / questions if questions else 0.0
    lines += ["", f"Mean time per question: {mean:,.0f} ms."]
    return "\n".join(lines) + "\n"


def render_report(
    title: str, questions: Sequence[Question], results: Mapping[str, ModeResult]
) -> str:
    """The results as Markdown tables."""
    lines = [f"# {title}", "", f"{len(questions)} questions.", ""]
    lines += [
        "| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        cells = " | ".join(f"{result.recall[k]:.1%}" for k in CUTOFFS)
        lines.append(f"| {name} | {cells} | {result.mrr:.3f} | {result.milliseconds:.0f} |")

    counts: dict[str, int] = defaultdict(int)
    for question in questions:
        counts[question.category] += 1
    lines += ["", "Recall@10 by question category:", ""]
    lines += ["| Category | Questions | " + " | ".join(results) + " |"]
    lines += ["|---|---:|" + "---:|" * len(results)]
    for category, count in counts.items():
        cells = " | ".join(
            f"{result.recall_by_category[category]:.0%}" for result in results.values()
        )
        lines.append(f"| {category} | {count} | {cells} |")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True, slots=True)
class AnswerRecord:
    """How one question fared once an LLM wrote the answer."""

    id: str
    category: str
    retrieved: bool
    """A correct source was among those given to the model."""
    answered: bool
    cited_correctly: bool
    """The answer cites at least one correct source."""
    rejected: int
    """Citations that matched no source and were dropped."""
    input_tokens: int
    output_tokens: int
    text: str = ""
    """The answer itself, kept so that it can be re-examined without paying for it again."""
    cited: tuple[int, ...] = ()
    model: str = ""
    """Which model wrote it, as recorded with the answer; empty in a record just made."""


def evaluate_answers(
    questions: Sequence[Question],
    targets: Mapping[str, Sequence[Target]],
    retrieve: Callable[[str], Sequence[Source]],
    answer: Callable[[str, Sequence[Source]], Answer | None],
    on_record: Callable[[AnswerRecord], None] = lambda record: None,
) -> list[AnswerRecord]:
    """Answer every question and check what each answer cites.

    ``answer`` gives None for a question the model could not be asked at all.
    No record is made of it: that is a failure of the machine, not an answer.
    """
    records = []
    for question in questions:
        sources = retrieve(question.text)
        result = answer(question.text, sources)
        if result is None:
            continue
        expected = targets[question.id]
        record = AnswerRecord(
            id=question.id,
            category=question.category,
            retrieved=any(is_hit(source.hit, target) for source in sources for target in expected),
            answered=result.answered,
            cited_correctly=any(
                is_hit(source.hit, target) for source in result.citations for target in expected
            ),
            rejected=len(result.rejected),
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            text=result.text,
            cited=tuple(source.number for source in result.citations),
        )
        records.append(record)
        on_record(record)
    return records


Gathered = dict[str, tuple[list[Source], Followed]]


def save_gathered(
    path: Path, key: str, gathered: Mapping[str, tuple[Sequence[Source], Followed]]
) -> None:
    """Keep what each question's answer is written from, so a later run need not search again.

    Asking a local model takes minutes a question and is interrupted sooner or
    later; the search before it takes long enough not to repeat every time.
    ``key`` names what the sources depend on: they are only read back for the same key.
    """
    questions = {
        key: {
            "followed": [followed.count, followed.layout, followed.calls],
            "sources": [
                {
                    "number": source.number,
                    "text": source.text,
                    "hit": dataclasses.asdict(source.hit),
                }
                for source in sources
            ],
        }
        for key, (sources, followed) in gathered.items()
    }
    path.write_text(json.dumps({"key": key, "questions": questions}), encoding="utf-8")


def load_gathered(path: Path, key: str) -> Gathered:
    """What `save_gathered` kept under this key; nothing if it was kept under another."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("key") != key:
        return {}
    return {
        key: (
            [Source(item["number"], Hit(**item["hit"]), item["text"]) for item in entry["sources"]],
            Followed(
                entry["followed"][0],
                entry["followed"][1],
                tuple(tuple(names) for names in entry["followed"][2]),
            ),
        )
        for key, entry in data["questions"].items()
    }


def _share(part: int, whole: int) -> str:
    return f"{part / whole:.1%} ({part}/{whole})" if whole else "n/a"


def render_answer_report(
    title: str, records: Sequence[AnswerRecord], input_price: float, output_price: float
) -> str:
    """The answer evaluation as Markdown. Prices are dollars per million tokens."""
    answered = [record for record in records if record.answered]
    # A model may say it has no answer and cite a source all the same: not an answer.
    good = [record for record in answered if record.cited_correctly]
    found = [record for record in records if record.retrieved]
    missing = [record for record in records if not record.retrieved]
    tokens_in = sum(record.input_tokens for record in records)
    tokens_out = sum(record.output_tokens for record in records)
    cost = (tokens_in * input_price + tokens_out * output_price) / 1_000_000
    rows = [
        ("Questions", str(len(records))),
        ("Answered", _share(len(answered), len(records))),
        (
            "Citation accuracy: answers that cite a correct source",
            _share(len(good), len(answered)),
        ),
        (
            "End to end: questions answered with a correct citation",
            _share(len(good), len(records)),
        ),
        (
            "When a correct source was retrieved: answered and cited it",
            _share(sum(record.retrieved for record in good), len(found)),
        ),
        (
            "When no correct source was retrieved: declined to answer",
            _share(sum(not record.answered for record in missing), len(missing)),
        ),
        ("Citations that matched no source", str(sum(record.rejected for record in records))),
        ("Tokens in / out", f"{tokens_in:,} / {tokens_out:,}"),
        ("Cost", f"${cost:.2f}"),
    ]
    lines = [f"# {title}", "", "| Measure | Value |", "|---|---:|"]
    lines += [f"| {name} | {value} |" for name, value in rows]
    return "\n".join(lines) + "\n"
