"""Checks the reference graph against Jedi, an independent Python analyzer.

The graph resolver here works from names, imports and class structure. Jedi
infers types, so it can say what ``obj.method()`` calls where the resolver can
only guess. Neither is ground truth, but where both give an answer they should
agree, and where Jedi resolves a call the resolver should not be silent.

For some calls Jedi names several definitions, because the object may be one
of several classes. Naming one of those counts as agreeing.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from codesearch.domain import ReferenceKind
from codesearch.graph import FileFacts, import_root, module_of, resolve_references

_UNRESOLVED = "(unresolved)"
_OUTSIDE = "(outside)"


@dataclass(frozen=True, slots=True)
class GraphCheck:
    by_confidence: Mapping[str, Counter[str]]
    """Per confidence level: how many calls agree, disagree or could not be checked."""
    missed: int
    """Calls that Jedi resolves inside the repository and the resolver leaves unresolved."""

    @property
    def agree(self) -> int:
        return sum(counts["agree"] for counts in self.by_confidence.values())

    @property
    def disagree(self) -> int:
        return sum(counts["disagree"] for counts in self.by_confidence.values())

    @property
    def recall(self) -> float:
        total = self.agree + self.disagree + self.missed
        return self.agree / total if total else 0.0


def check_against_jedi(
    root: Path, files: Sequence[FileFacts], sources: Mapping[str, str]
) -> GraphCheck:
    """Compare the resolver with Jedi on every call in ``files``.

    ``root`` must hold the same files on disk, because Jedi follows imports by
    reading them. ``sources`` maps each path to its text.
    """
    import jedi

    packages = {
        Path(facts.path).parent.as_posix()
        for facts in files
        if Path(facts.path).name in ("__init__.py", "__init__.pyi")
    }
    # The repository's own code comes first: pytest checked with pytest installed
    # would otherwise be compared with the installed copy, which is not "in the repository".
    sources_of = {
        where[0]
        for facts in files
        if (where := import_root(facts.path, packages)) is not None and where[1]
    }
    project = jedi.Project(
        str(root),
        sys_path=[
            *(str(root / directory) for directory in sorted(sources_of)),
            str(root),
            *jedi.get_default_environment().get_sys_path(),
        ],
    )
    scripts: dict[str, jedi.Script] = {}
    by_confidence: dict[str, Counter[str]] = {}
    missed = 0

    for path, reference, found in resolve_references(files):
        if reference.kind is not ReferenceKind.CALL:
            continue
        lines = sources[path].splitlines()
        last = reference.name.rpartition(".")[2]
        match = re.search(rf"\b{re.escape(last)}\s*\(", lines[reference.line - 1])
        if match is None:
            continue  # the name and its parenthesis are on different lines
        if path not in scripts:
            scripts[path] = jedi.Script(sources[path], path=str(root / path), project=project)
        expected = _jedi_targets(root, scripts[path], reference.line, match.start())

        if found is None:
            missed += bool(expected) and expected != [_OUTSIDE]
            continue
        (target_path, qualname), confidence = found
        # Jedi may name a module by its path or by what it is imported as.
        spellings = {f"{module_of(target_path)}.{qualname}"}
        imported_from = import_root(target_path, packages)
        if imported_from is not None:
            short = module_of(target_path[len(imported_from[0]) + 1 :])
            spellings.add(f"{short}.{qualname}")
        counts = by_confidence.setdefault(confidence, Counter())
        if not expected:
            counts["unchecked"] += 1  # Jedi could not resolve it either way
        elif any(
            name in spellings
            or f"{name}.__init__" in spellings
            or name.removesuffix(".__init__") in spellings
            for name in expected
        ):
            counts["agree"] += 1
        else:
            counts["disagree"] += 1
    return GraphCheck(by_confidence, missed)


def _jedi_target(root: Path, script: object, line: int, column: int) -> str | None:
    """Full name of the definition Jedi finds, "(outside)" if it is not in the repository.

    The first one, in the order of their names, where Jedi finds several.
    """
    found = _jedi_targets(root, script, line, column)
    return found[0] if found else None


def _jedi_targets(root: Path, script: object, line: int, column: int) -> list[str]:
    """Full names of the definitions Jedi finds in the repository, sorted.

    ``["(outside)"]`` if all it finds is elsewhere; nothing if it finds nothing.
    """
    try:
        names = script.goto(line, column, follow_imports=True)  # type: ignore[attr-defined]
    except Exception:
        return []  # Jedi gives up on some constructs; that is "could not check", not a miss
    found: set[str] = set()
    outside = False
    for name in names:
        module_path = name.module_path
        inside = module_path is not None and root in Path(module_path).parents
        if inside and name.type in ("function", "class") and name.full_name:
            found.add(str(name.full_name))
        outside = outside or not inside
    return sorted(found) or ([_OUTSIDE] if outside else [])


def render_graph_check(title: str, check: GraphCheck) -> str:
    lines = [f"# {title}", ""]
    lines += [
        "| Confidence | Agree | Disagree | Not checkable | Precision |",
        "|---|---:|---:|---:|---:|",
    ]
    order = ("local", "import", "self", "inherited", "typed", "name")
    for confidence in order:
        counts = check.by_confidence.get(confidence, Counter())
        judged = counts["agree"] + counts["disagree"]
        precision = f"{counts['agree'] / judged:.1%}" if judged else "n/a"
        lines.append(
            f"| {confidence} | {counts['agree']} | {counts['disagree']} "
            f"| {counts['unchecked']} | {precision} |"
        )
    judged = check.agree + check.disagree
    lines += [
        "",
        f"Overall precision where Jedi has an answer: "
        f"{check.agree / judged:.1%} ({check.agree}/{judged})."
        if judged
        else "",
        f"Recall: {check.recall:.1%}. Of the calls Jedi resolves to a definition in the "
        f"repository, the resolver finds the same one for {check.agree}, a different one "
        f"for {check.disagree}, and none for {check.missed}.",
    ]
    return "\n".join(lines) + "\n"
