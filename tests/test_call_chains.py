"""Chains of calls between two definitions, and how a benchmark scores finding them."""

from __future__ import annotations

from pathlib import Path

import pytest

from codesearch.answering import Source
from codesearch.evaluation import (
    ChainAnswer,
    Target,
    chain_coverage,
    chain_naming,
    evaluate_chains,
    load_chains,
    load_gathered,
    render_chain_answers,
    render_chain_records,
    render_chain_report,
    save_gathered,
)
from codesearch.graph import Node, call_chains
from codesearch.search import Followed, Hit


def node(name: str) -> Node:
    return (f"{name}.py", name)


def calls(*edges: tuple[str, str, int]) -> dict[Node, list[tuple[Node, int]]]:
    """A call graph from (caller, callee, line of the call) triples."""
    graph: dict[Node, list[tuple[Node, int]]] = {}
    for caller, callee, line in edges:
        graph.setdefault(node(caller), []).append((node(callee), line))
    return graph


def test_a_chain_lists_each_caller_and_the_line_of_its_call() -> None:
    graph = calls(("a", "b", 3), ("b", "c", 7), ("c", "d", 9))

    assert call_chains(graph, node("a"), node("c"), longest=4) == [[(node("a"), 3), (node("b"), 7)]]


def test_only_the_shortest_chains_are_given_and_all_of_them() -> None:
    graph = calls(
        ("a", "b", 1),
        ("a", "c", 2),
        ("b", "d", 3),
        ("c", "d", 4),
        ("a", "x", 5),  # a longer way round: a -> x -> y -> d
        ("x", "y", 6),
        ("y", "d", 7),
    )

    assert call_chains(graph, node("a"), node("d"), longest=4) == [
        [(node("a"), 1), (node("b"), 3)],
        [(node("a"), 2), (node("c"), 4)],
    ]


def test_a_direct_call_is_a_chain_of_one_step() -> None:
    graph = calls(("a", "b", 1), ("b", "c", 2), ("a", "c", 9))

    assert call_chains(graph, node("a"), node("c"), longest=4) == [[(node("a"), 9)]]


def test_a_chain_longer_than_asked_for_is_not_followed() -> None:
    graph = calls(("a", "b", 1), ("b", "c", 2), ("c", "d", 3))

    assert call_chains(graph, node("a"), node("d"), longest=3) != []
    assert call_chains(graph, node("a"), node("d"), longest=2) == []


def test_calls_only_lead_forwards() -> None:
    graph = calls(("a", "b", 1), ("b", "c", 2))

    assert call_chains(graph, node("c"), node("a"), longest=4) == []
    assert call_chains(graph, node("a"), node("a"), longest=4) == []
    assert call_chains(graph, node("a"), node("nowhere"), longest=4) == []


def test_functions_that_call_each_other_do_not_trap_the_search() -> None:
    graph = calls(("a", "b", 1), ("b", "a", 2), ("b", "c", 3))

    assert call_chains(graph, node("a"), node("c"), longest=4) == [[(node("a"), 1), (node("b"), 3)]]


def hit(path: str, symbol: str, lines: tuple[int, int] = (1, 9)) -> Hit:
    return Hit(f"{path}:{symbol}", path, lines[0], lines[1], "definition", symbol, 1.0)


def target(name: str) -> Target:
    return Target(f"{name}.py", 1, 9, name)


def test_a_chain_is_whole_when_the_start_and_one_path_are_among_the_sources() -> None:
    start, ways = target("a"), [[target("b")], [target("c"), target("d")]]

    assert chain_coverage([hit("a.py", "a"), hit("b.py", "b")], (start, ways)) == 1.0
    # The other way is whole too, and the end of the chain is not asked for.
    assert (
        chain_coverage([hit("d.py", "d"), hit("c.py", "c"), hit("a.py", "a")], (start, ways)) == 1.0
    )


def test_a_chain_with_a_link_missing_counts_for_the_part_that_was_found() -> None:
    start, ways = target("a"), [[target("b")], [target("c"), target("d")]]

    assert chain_coverage([hit("a.py", "a")], (start, ways)) == 0.5  # the start, not the link
    assert chain_coverage([hit("b.py", "b")], (start, ways)) == 0.5  # the link, not the start
    assert chain_coverage([hit("a.py", "a"), hit("c.py", "c")], (start, ways)) == pytest.approx(
        2 / 3
    )
    assert chain_coverage([hit("z.py", "z")], (start, ways)) == 0.0


CHAINS = """
[[chain]]
id = "chain-001"
category = "one between"
text = "How does a call to `a` end up calling `c`?"
start = "a.py::a"
end = "c.py::c"
paths = [["b.py::b"]]

[[chain]]
id = "chain-002"
category = "two between"
text = "How does a call to `a` end up calling `d`?"
start = "a.py::a"
end = "d.py::d"
paths = [["b.py::b", "c.py::c"]]
"""


def test_a_benchmark_of_chains_is_scored_per_way_of_gathering_sources(tmp_path: Path) -> None:
    path = tmp_path / "chains.toml"
    path.write_text(CHAINS, encoding="utf-8")
    chains = load_chains(path)
    targets = {
        "chain-001": (target("a"), [[target("b")]]),
        "chain-002": (target("a"), [[target("b"), target("c")]]),
    }
    modes = {
        "search": lambda text: [hit("a.py", "a")],
        "search, then calls": lambda text: [hit("a.py", "a"), hit("b.py", "b")],
    }

    results = evaluate_chains(chains, targets, modes)

    assert [chain.paths for chain in chains] == [(("b.py::b",),), (("b.py::b", "c.py::c"),)]
    assert results["search"].complete == 0.0
    assert results["search"].links == pytest.approx(5 / 12)
    followed = results["search, then calls"]
    assert followed.complete == 0.5
    assert followed.links == pytest.approx(5 / 6)
    assert followed.complete_by_category == {"one between": 1.0, "two between": 0.0}

    report = render_chain_report("Chains", chains, 8, results)
    assert "| search | 0.0% | 41.7% | 0.0% | 0.0% |" in report
    assert "| search, then calls | 50.0% | 83.3% | 100.0% | 0.0% |" in report
    records = render_chain_records(chains, results)
    assert '"id": "chain-002"' in records
    assert '"search, then calls": 0.6666666666666666' in records


def test_answers_about_chains_are_reported_by_what_they_cite() -> None:
    def record(name: str, category: str, given: float, cited: float) -> ChainAnswer:
        return ChainAnswer(name, category, given, cited > 0, cited, "qwen-test", 3000, 100)

    report = render_chain_answers(
        "qwen-test",
        [
            record("chain-001", "one between", 1.0, 1.0),
            record("chain-002", "one between", 1.0, 0.5),  # had it all, cited half
            record("chain-003", "what it calls", 0.5, 0.5),  # was not given it all
            record("chain-004", "what it calls", 1.0, 0.0),  # declined
        ],
    )

    assert "4 questions; for 3 of them the sources held everything needed." in report
    assert "| | All | one between | what it calls |" in report
    assert "| Answered | 75.0% (3/4) | 100.0% (2/2) | 50.0% (1/2) |" in report
    assert "| Cites everything an answer needs | 25.0% (1/4) | 50.0% (1/2) | 0.0% (0/2) |" in report
    assert "| Of what an answer needs, cited on average | 50.0% | 75.0% | 25.0% |" in report
    assert (
        "| When the sources held it all: cites it all | 33.3% (1/3) | 50.0% (1/2) | 0.0% (0/1) |"
        in report
    )


def test_an_answer_about_calls_is_also_checked_for_the_names_it_gives(tmp_path: Path) -> None:
    path = tmp_path / "chains.toml"
    path.write_text(CHAINS, encoding="utf-8")
    one, two = load_chains(path)

    assert chain_naming("`a` calls `b`, which calls `c` [1][2].", one) == 1.0
    assert chain_naming("`a` reaches `c` through a helper [1][2].", one) == 0.0
    # The last part of a name is enough, but only as a whole word.
    assert chain_naming("It goes through `Thing.b` and then `c`.", two) == 1.0
    assert chain_naming("It goes through `bb` and then `c`.", two) == 0.5

    def record(name: str, text: str, answered: bool = True) -> ChainAnswer:
        return ChainAnswer(name, "between", 1.0, answered, 1.0, "qwen-test", 3000, 100, text)

    report = render_chain_answers(
        "qwen-test",
        [
            record("chain-001", "`a` calls `b`, which calls `c`."),
            # Cites the right sources and says nothing of how: not what was asked for.
            record("chain-002", "See the sources."),
        ],
        [one, two],
    )
    assert "| Names in its text every function it has to | 50.0% (1/2) | 50.0% (1/2) |" in report


def test_the_sources_of_a_benchmark_are_kept_so_that_a_later_run_need_not_search(
    tmp_path: Path,
) -> None:
    path = tmp_path / "chains-sources.json"
    text = 'def a():\n    return b("é")\n'
    gathered = {
        "chain-001": (
            [
                Source(1, hit("a.py", "a"), text),
                Source(2, hit("b.py", "b", (4, 6)), "def b(x): ..."),
            ],
            Followed(2, "chain", (("a", "b"), ("a", "c", "b"))),
        ),
        "chain-002": ([Source(1, hit("a.py", "a"), text)], Followed()),
    }

    assert load_gathered(path, "26d48e0 8") == {}  # nothing kept yet
    save_gathered(path, "26d48e0 8", gathered)

    assert load_gathered(path, "26d48e0 8") == gathered
    # Another commit of the repository, or another number of sources: search again.
    assert load_gathered(path, "0d2dde3 8") == {}
    assert load_gathered(path, "26d48e0 5") == {}
