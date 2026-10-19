"""The answer step, tested with stand-ins for the Anthropic client and for Ollama."""

from __future__ import annotations

import io
import json
import urllib.error
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, cast

import anthropic
import httpx2
import pytest
from pydantic import SecretStr

from codesearch.answering import (
    Source,
    answer_question,
    build_prompt,
    check_citations,
    number_sources,
)
from codesearch.config import Settings
from codesearch.llm import (
    CLAUDE_TYPICAL_COST,
    ClaudeModel,
    ModelError,
    OllamaModel,
    bounded,
    context_window,
    from_settings,
    once,
)
from codesearch.search import Followed, Hit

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
        self.failure: Exception | None = None

    def _create(self, **request: Any) -> Any:
        self.request = request
        if self.failure is not None:
            raise self.failure
        return self._response


def ask(payload: dict[str, Any] | None, stop_reason: str = "end_turn") -> tuple[Any, FakeClient]:
    client = FakeClient(payload, stop_reason)
    model = ClaudeModel(cast(anthropic.Anthropic, client), "claude-opus-5-5")
    return answer_question("How is a request sent?", SOURCES, model=model), client


class FakeOllama:
    """Records the request and returns a canned reply, like the Ollama server would."""

    def __init__(self, *replies: Mapping[str, Any] | Exception) -> None:
        self.replies = list(replies)  # the last one is given again once they run out
        self.url = ""
        self.body: Mapping[str, Any] = {}
        self.bodies: list[Mapping[str, Any]] = []

    def __call__(self, url: str, body: Mapping[str, Any]) -> Mapping[str, Any]:
        self.url, self.body = url, body
        self.bodies.append(body)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def said(payload: Any, **extra: Any) -> dict[str, Any]:
    """What Ollama returns when the model wrote ``payload``."""
    return {
        "model": "qwen3.5:4b",
        "message": {"role": "assistant", "content": json.dumps(payload)},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 3100,
        "eval_count": 140,
        **extra,
    }


def ask_ollama(*replies: Mapping[str, Any] | Exception) -> tuple[Any, FakeOllama]:
    server = FakeOllama(*replies)
    model = OllamaModel("http://127.0.0.1:11434/", "qwen3.5:4b", post=server)
    return answer_question("How is a request sent?", SOURCES, model=model), server


def test_the_prompt_shows_each_source_with_its_number_and_location() -> None:
    prompt = build_prompt("How is a request sent?", SOURCES)

    assert '<source number="1" location="pkg/client.py, lines 10-20 (Client.send)">' in prompt
    assert '<source number="2" location="docs/usage.md, lines 1-8 (Usage > Sending)">' in prompt
    assert prompt.endswith("Question: How is a request sent?")
    assert prompt.startswith("<source ")  # nothing is said about a chain when there is none


def test_the_prompt_says_which_sources_are_a_chain_of_calls() -> None:
    prompt = build_prompt("How does `a` end up calling `b`?", SOURCES, Followed(2, "chain"))

    assert prompt.startswith("Sources 1 to 2 are consecutive steps of a chain of calls")
    assert "each calls the next" in prompt
    # One source alone is no chain to speak of.
    assert build_prompt("q", SOURCES, Followed(1, "chain")).startswith("<source ")


def test_the_prompt_says_which_sources_are_what_a_function_calls() -> None:
    prompt = build_prompt("What happens when `a` is called?", SOURCES, Followed(2, "calls"))

    assert prompt.startswith("Source 1 is the function the question names. Sources 2 to 2 are")
    assert "in the order of the calls" in prompt


def claims(*said: tuple[str, int | None], answered: bool = True) -> dict[str, Any]:
    """What the model writes: claims, each with the source that shows it, then the verdict."""
    return {
        "claims": [{"text": text, "source": source} for text, source in said],
        "answered": answered,
    }


def test_valid_citations_come_back_as_sources() -> None:
    answer, client = ask(claims(("It calls send.", 1)))

    assert answer.answered
    assert answer.text == "It calls send [1]."
    assert [source.hit.path for source in answer.citations] == ["pkg/client.py"]
    assert answer.rejected == ()
    assert (answer.input_tokens, answer.output_tokens) == (1200, 90)
    assert answer.cost == pytest.approx((1200 * 4.0 + 90 * 20.0) / 1_000_000)
    assert client.request["model"] == "claude-opus-5-5"
    assert client.request["output_config"]["format"]["type"] == "json_schema"


def test_citations_that_match_no_source_are_rejected() -> None:
    answer, _ = ask(claims(("Sending is here.", 1), ("And here.", 7), ("And here too", 9)))

    assert answer.text == "Sending is here [1]. And here [7]. And here too [9]"
    assert [source.number for source in answer.citations] == [1]
    assert answer.rejected == (7, 9)
    assert answer.answered


def test_markers_in_the_text_count_even_if_the_list_omits_them() -> None:
    valid, rejected = check_citations("First [2], then [5].", [], SOURCES)

    assert [source.number for source in valid] == [2]
    assert rejected == (5,)


def test_an_answer_with_no_valid_citation_is_not_counted_as_answered() -> None:
    answer, _ = ask(claims(("Trust me.", 4)))

    assert not answer.answered
    assert answer.citations == ()


def test_the_model_can_say_the_sources_are_not_enough() -> None:
    answer, _ = ask(claims(("The sources do not cover retries.", None), answered=False))

    assert not answer.answered
    assert answer.text == "The sources do not cover retries."  # nothing to cite for that


def test_each_claim_names_its_source_and_a_claim_said_twice_is_shown_once() -> None:
    answer, _ = ask(
        claims(
            ("`Client.send` sends the request.", 1),
            ("`Client.send` sends the request.", 1),  # a model repeating itself
            ("The guide shows how to call it [2].", 2),  # already marked: not marked again
            ("Mind the order", 2),
        )
    )

    assert answer.text == (
        "`Client.send` sends the request [1]. The guide shows how to call it [2]. "
        "Mind the order [2]"
    )
    assert [source.number for source in answer.citations] == [1, 2]
    assert answer.answered


def test_a_refusal_or_a_cut_off_response_is_reported_not_parsed() -> None:
    refused, _ = ask(None, stop_reason="refusal")
    cut_off, _ = ask(None, stop_reason="max_tokens")

    assert not refused.answered
    assert "declined" in refused.text
    assert not cut_off.answered
    assert "cut off" in cut_off.text


def test_a_failure_of_the_paid_api_becomes_a_message_fit_to_show() -> None:
    client = FakeClient(None)
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    client.failure = anthropic.APIConnectionError(request=request)
    model = ClaudeModel(cast(anthropic.Anthropic, client), "claude-opus-5-5")

    with pytest.raises(ModelError, match="could not reach the Anthropic API"):
        answer_question("How is a request sent?", SOURCES, model=model)


def test_a_local_model_is_asked_for_the_same_json_and_costs_nothing() -> None:
    answer, server = ask_ollama(said(claims(("It calls send.", 1))))

    assert answer.answered
    assert [source.hit.path for source in answer.citations] == ["pkg/client.py"]
    assert (answer.model, answer.input_tokens, answer.output_tokens) == ("qwen3.5:4b", 3100, 140)
    assert answer.cost == 0.0
    assert server.url == "http://127.0.0.1:11434/api/chat"
    assert server.body["model"] == "qwen3.5:4b"
    assert [message["role"] for message in server.body["messages"]] == ["system", "user"]
    assert server.body["messages"][1]["content"].endswith("Question: How is a request sent?")
    # The reply is held to the schema while it is generated, in one piece, without
    # the model thinking aloud first, and the same way every time.
    assert server.body["format"]["required"] == ["claims", "answered"]
    # Written in that order: whether it answered is decided once the claims are written.
    assert list(server.body["format"]["properties"]) == ["claims", "answered"]
    claim = server.body["format"]["properties"]["claims"]["items"]
    assert claim["required"] == ["text", "source"]  # no claim without its source
    assert (server.body["stream"], server.body["think"]) == (False, False)
    assert server.body["options"]["temperature"] == 0


def test_the_context_window_is_always_set_and_holds_the_prompt_and_the_answer() -> None:
    # Left to its default, Ollama would cut the start of a long prompt: the instructions.
    _, server = ask_ollama(said(claims(("No.", None), answered=False)))

    assert server.body["options"]["num_ctx"] == 8192
    assert context_window("s" * 300, "p" * 3_000) == 8192
    assert context_window("s" * 300, "p" * 30_000) == 16384  # about 10,000 tokens, plus the answer
    assert context_window("s" * 300, "p" * 600_000) == 32768  # never more than the largest


def test_a_local_answer_that_stops_early_or_is_not_json_is_reported_not_parsed() -> None:
    cut, _ = ask_ollama(said({"answered": True}, done_reason="length"))
    garbled, _ = ask_ollama({**said(None), "message": {"content": "{not json"}})
    not_an_object, _ = ask_ollama(said([1, 2, 3]))

    for answer in (cut, garbled, not_an_object):
        assert not answer.answered
        assert "cut off" in answer.text


def test_the_prompt_names_the_calls_the_graph_found() -> None:
    # A small model does not work a chain out from eight pieces of code; told
    # which function calls which, it explains it and cites the right sources.
    chain = Followed(2, "chain", (("Client.get", "Client.send", "Pool.request"),))
    prompt = build_prompt("How does `Client.get` reach `Pool.request`?", SOURCES, chain)
    assert prompt.startswith(
        "According to the repository's call graph, `Client.get` calls `Client.send`, "
        "which calls `Pool.request`. Sources 1 to 2 are consecutive steps"
    )

    two_ways = Followed(2, "chain", (("a", "b", "d"), ("a", "c", "d")))
    assert "`a` calls `b`, which calls `d`; and `a` calls `c`, which calls `d`. " in build_prompt(
        "How does `a` reach `d`?", SOURCES, two_ways
    )

    # Everything the function calls is named, though only some of it fits among the sources.
    calls = Followed(2, "calls", (("Client.send", "Client._auth", "Pool.request", "log"),))
    prompt = build_prompt("What happens when `Client.send` is called?", SOURCES, calls)
    assert prompt.startswith(
        "According to the repository's call graph, `Client.send` calls, in this order: "
        "`Client._auth`, `Pool.request`, `log`. Not all of them need be among the sources. "
        "Source 1 is the function the question names."
    )


def test_a_local_answer_is_kept_within_bounds_while_it_is_written() -> None:
    _, server = ask_ollama(said(claims(("No.", None), answered=False)))

    properties = server.body["format"]["properties"]
    assert properties["claims"]["maxItems"] == 6
    claim = properties["claims"]["items"]["properties"]
    assert claim["text"] == {"type": "string", "maxLength": 400}
    assert claim["source"] == {"type": ["integer", "null"]}
    assert properties["answered"] == {"type": "boolean"}
    assert bounded({"type": "object"}) == {"type": "object"}  # nothing to put a limit on
    # A limit the schema sets itself is kept.
    assert bounded({"type": "string", "maxLength": 20}) == {"type": "string", "maxLength": 20}


def test_what_a_local_model_repeats_is_dropped() -> None:
    start = "It calls `send` on the transport, which the URL picks."
    again = " The URL is what picks the transport here. The URL is what picks the transport here."
    answer, _ = ask_ollama(said(claims((start + again, 1))))
    # The second time it says the same sentence, the rest goes; the source comes at the end.
    assert answer.text == start + " The URL is what picks the transport here [1]."

    assert once("Yes. Yes. It does.") == "Yes. Yes. It does."  # too short to be a loop
    assert once("One thing [1].\n\nAnother thing [2].") == "One thing [1].\n\nAnother thing [2]."
    # A text that ran into the limit ends in the middle of a sentence: that one goes.
    long = "A whole sentence about the client. " * 12 + "And one that is cut sho"
    assert len(long) >= 400
    assert once(long[:400]) == "A whole sentence about the client."
    different = "".join(f"Sentence number {n} says something of its own. " for n in range(20))
    assert once(different[:400]).endswith("says something of its own.")
    assert len(once(different[:400])) > 350


def test_a_local_model_that_ran_on_until_stopped_is_asked_once_more() -> None:
    # What a small model does now and then: a good start, then one sentence over and over.
    looping = said(None, done_reason="length", eval_count=800)
    answer, server = ask_ollama(looping, said(claims(("It calls send.", 1))))

    assert answer.answered
    assert answer.text == "It calls send [1]."
    assert [body["options"]["temperature"] for body in server.bodies] == [0, 0.4]
    assert [body["options"]["seed"] for body in server.bodies] == [0, 1]  # repeatable, both
    assert (answer.input_tokens, answer.output_tokens) == (6200, 940)  # the work of both tries

    still_looping, server = ask_ollama(looping)
    assert not still_looping.answered
    assert "cut off" in still_looping.text
    assert len(server.bodies) == 2  # once more, not for ever

    _, server = ask_ollama(said(claims(("No.", None), answered=False)))
    assert len(server.bodies) == 1  # an answer that ended by itself is not asked for again


def server_error(code: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x", code, "error", cast(Any, {}), io.BytesIO(body))


def test_the_servers_own_stop_for_a_looping_model_gets_the_second_try_too() -> None:
    # What Ollama answered for one benchmark question, every time it was asked.
    stopped = server_error(500, b'{"error":"prediction aborted, token repeat limit reached"}')
    answer, server = ask_ollama(stopped, said(claims(("It calls send.", 1))))

    assert answer.answered
    assert [body["options"]["seed"] for body in server.bodies] == [0, 1]

    # Any other failure of the server is reported with what the server said.
    broken = FakeOllama(server_error(500, b'{"error":"model runner has unexpectedly stopped"}'))
    with pytest.raises(ModelError, match=r"HTTP 500\): model runner has unexpectedly stopped"):
        OllamaModel("http://127.0.0.1:11434", "qwen3.5:4b", post=broken).ask("s", "p", {})
    silent = FakeOllama(server_error(503, b"busy"))
    with pytest.raises(ModelError, match=r"HTTP 503\)$"):
        OllamaModel("http://127.0.0.1:11434", "qwen3.5:4b", post=silent).ask("s", "p", {})


def test_a_local_model_that_cites_nothing_real_is_not_counted_as_answered() -> None:
    answer, _ = ask_ollama(said(claims(("See there.", 6), ("And there.", "2"))))  # type: ignore[arg-type]

    assert not answer.answered
    assert answer.rejected == (6,)  # and a source that is not a number is not one


def test_trouble_reaching_the_local_model_says_what_to_do() -> None:
    down = FakeOllama(urllib.error.URLError("connection refused"))
    with pytest.raises(ModelError, match="start it with `ollama serve`"):
        OllamaModel("http://127.0.0.1:11434", "qwen3.5:4b", post=down).ask("s", "p", {})

    missing = FakeOllama(
        urllib.error.HTTPError("http://x", 404, "Not Found", cast(Any, {}), io.BytesIO(b""))
    )
    with pytest.raises(ModelError, match=r"run `ollama pull qwen3\.5:4b`"):
        OllamaModel("http://127.0.0.1:11434", "qwen3.5:4b", post=missing).ask("s", "p", {})


def test_a_local_model_that_died_is_an_error_and_not_an_answer_cut_short() -> None:
    # What Ollama returned when the model ran out of memory on the development machine.
    died = FakeOllama({"model": "", "message": {"role": "assistant", "content": ""}, "done": True})
    with pytest.raises(ModelError, match="probably ran out of memory"):
        OllamaModel("http://127.0.0.1:11434", "qwen3.5:4b", post=died).ask("s", "p", {})

    refused = FakeOllama({"error": "model requires more system memory than is available"})
    with pytest.raises(ModelError, match="requires more system memory"):
        OllamaModel("http://127.0.0.1:11434", "qwen3.5:4b", post=refused).ask("s", "p", {})


def test_a_local_model_says_at_once_when_it_cannot_be_asked() -> None:
    def served(*names: str) -> OllamaModel:
        listed = {"models": [{"name": name} for name in names]}
        return OllamaModel("http://127.0.0.1:11434/", "qwen2.5-coder:3b", get=lambda url: listed)

    def not_running(url: str) -> Mapping[str, Any]:
        raise urllib.error.URLError("connection refused")

    assert served("qwen2.5-coder:3b", "other:1b").unavailable() is None
    missing = served("other:1b").unavailable()
    assert missing == (
        "Ollama does not have the model qwen2.5-coder:3b; run `ollama pull qwen2.5-coder:3b`"
    )
    # A name without a tag means the one Ollama calls "latest".
    untagged = OllamaModel(
        "http://x", "mine", get=lambda url: {"models": [{"name": "mine:latest"}]}
    )
    assert untagged.unavailable() is None

    down = OllamaModel("http://127.0.0.1:11434", "qwen2.5-coder:3b", get=not_running).unavailable()
    assert down is not None
    for needed in ("not running at http://127.0.0.1:11434", "ollama.com", "`ollama serve`"):
        assert needed in down
    assert "`ollama pull qwen2.5-coder:3b`" in down

    # The paid model can only be tried by paying for a call.
    assert (
        ClaudeModel(cast(anthropic.Anthropic, FakeClient(None)), "claude-opus-5-5").unavailable()
        is None
    )


def test_the_settings_choose_the_model() -> None:
    # Built directly, so that neither the environment nor a local .env takes part.
    claude = from_settings(
        Settings.model_construct(answer_provider="anthropic", anthropic_api_key=SecretStr("k"))
    )
    nothing = from_settings(
        Settings.model_construct(answer_provider="anthropic", anthropic_api_key=None)
    )
    local = from_settings(Settings.model_construct(ollama_model="qwen3.5:4b"))
    # With nothing set at all, a free model on the machine itself answers.
    default = from_settings(Settings.model_construct())
    assert isinstance(default, OllamaModel)
    assert (default.name, default.local) == ("qwen2.5-coder:3b", True)

    assert isinstance(claude, ClaudeModel)
    assert (claude.name, claude.local) == ("claude-opus-5-5", False)
    assert claude.cost(4_545, 191) == pytest.approx(CLAUDE_TYPICAL_COST, abs=0.001)
    assert nothing is None  # the paid model without a key: asking is switched off
    assert isinstance(local, OllamaModel)
    assert (local.name, local.local, local.cost(10**6, 10**6)) == ("qwen3.5:4b", True, 0.0)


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
