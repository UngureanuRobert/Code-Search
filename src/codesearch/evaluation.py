"""Retrieval benchmark: questions with known answers, scored per search mode."""

from __future__ import annotations

import time
import tomllib
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Connection

from codesearch import store
from codesearch.search import Hit

Search = Callable[[str], list[Hit]]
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
    results = {}
    for name, search in modes.items():
        ranks: dict[str, int | None] = {}
        started = time.perf_counter()
        for question in questions:
            ranks[question.id] = first_hit_rank(search(question.text), targets[question.id])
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
    )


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
