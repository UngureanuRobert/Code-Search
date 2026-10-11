"""The answer step, tested with a stand-in for the Anthropic client."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, cast

import anthropic

from codesearch.answering import (
    Source,
    answer_question,
    build_prompt,
    check_citations,
    number_sources,
)
from codesearch.search import Hit

HITS = [
    Hit("a", "pkg/client.py", 10, 20, "definition", "Client.send", 0.9),
    Hit("b", "docs/usage.md", 1, 8, "section", "Usage > Sending", 0.8),
]
SOURCES = number_sources(HITS, ["def send(self): ...\n", "## Sending\n\nCall send().\n"])


class FakeClient:
    """Records the request and returns a canned response, like the SDK client would."""

    def __init__(self, payload: dict[str, Any] | None, stop_reason: str = "end_turn") -> None:
        self.request: dict[str, Any] = {}
        content = (
            [] if payload is None else [SimpleNamespace(type="text", text=json.dumps(payload))]
        )
        self._response = SimpleNamespace(
            stop_reason=stop_reason,
            content=[SimpleNamespace(type="thinking", thinking=""), *content],
            model="claude-opus-5-5",
            usage=SimpleNamespace(input_tokens=1200, output_tokens=90),
        )
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **request: Any) -> Any:
        self.request = request
        return self._response


def ask(payload: dict[str, Any] | None, stop_reason: str = "end_turn") -> tuple[Any, FakeClient]:
    client = FakeClient(payload, stop_reason)
    answer = answer_question(
        "How is a request sent?",
        SOURCES,
        client=cast(anthropic.Anthropic, client),
        model="claude-opus-5-5",
    )
    return answer, client


def test_the_prompt_shows_each_source_with_its_number_and_location() -> None:
    prompt = build_prompt("How is a request sent?", SOURCES)

    assert '<source number="1" location="pkg/client.py, lines 10-20 (Client.send)">' in prompt
    assert '<source number="2" location="docs/usage.md, lines 1-8 (Usage > Sending)">' in prompt
    assert prompt.endswith("Question: How is a request sent?")
    assert prompt.startswith("<source ")  # nothing is said about a chain when there is none


def test_the_prompt_says_which_sources_are_a_chain_of_calls() -> None:
    prompt = build_prompt("How does `a` end up calling `b`?", SOURCES, chain=2)

    assert prompt.startswith("Sources 1 to 2 are consecutive steps of a chain of calls")
    assert "each calls the next" in prompt
    # One source alone is no chain to speak of.
    assert build_prompt("q", SOURCES, chain=1).startswith("<source ")


def test_valid_citations_come_back_as_sources() -> None:
    answer, client = ask({"answered": True, "answer": "It calls send [1].", "citations": [1]})

    assert answer.answered
    assert [source.hit.path for source in answer.citations] == ["pkg/client.py"]
    assert answer.rejected == ()
    assert (answer.input_tokens, answer.output_tokens) == (1200, 90)
    assert client.request["model"] == "claude-opus-5-5"
    assert client.request["output_config"]["format"]["type"] == "json_schema"


def test_citations_that_match_no_source_are_rejected() -> None:
    answer, _ = ask({"answered": True, "answer": "See [1] and [7].", "citations": [1, 7, 9]})

    assert [source.number for source in answer.citations] == [1]
    assert answer.rejected == (7, 9)
    assert answer.answered


def test_markers_in_the_text_count_even_if_the_list_omits_them() -> None:
    valid, rejected = check_citations("First [2], then [5].", [], SOURCES)

    assert [source.number for source in valid] == [2]
    assert rejected == (5,)


def test_an_answer_with_no_valid_citation_is_not_counted_as_answered() -> None:
    answer, _ = ask({"answered": True, "answer": "Trust me.", "citations": [4]})

    assert not answer.answered
    assert answer.citations == ()


def test_the_model_can_say_the_sources_are_not_enough() -> None:
    answer, _ = ask(
        {"answered": False, "answer": "The sources do not cover retries.", "citations": []}
    )

    assert not answer.answered
    assert "retries" in answer.text


def test_a_refusal_or_a_cut_off_response_is_reported_not_parsed() -> None:
    refused, _ = ask(None, stop_reason="refusal")
    cut_off, _ = ask(None, stop_reason="max_tokens")

    assert not refused.answered
    assert "declined" in refused.text
    assert not cut_off.answered
    assert "cut off" in cut_off.text


def test_sources_are_numbered_from_one() -> None:
    assert [source.number for source in SOURCES] == [1, 2]
    assert isinstance(SOURCES[0], Source)


def test_indexing_in_quoted_code_is_not_a_citation() -> None:
    # Both of these were once read as citations of sources 0 and 2.
    text = "It returns `mimetypes.guess_type(filename)[0]` [1], then reads auth_info[2] and `x[7]`."
    valid, rejected = check_citations(text, [1], SOURCES)

    assert [source.number for source in valid] == [1]
    assert rejected == ()


def test_adjacent_markers_are_all_read() -> None:
    valid, rejected = check_citations("Both do this [1][2], unlike [9].", [], SOURCES)

    assert [source.number for source in valid] == [1, 2]
    assert rejected == (9,)
