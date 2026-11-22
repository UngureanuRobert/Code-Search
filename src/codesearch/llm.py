"""The language model that writes an answer.

Two are supported behind one small interface: Claude through Anthropic's API,
and any model served by Ollama on this machine or another. The rest of the
code does not know which one it is talking to.

Both are asked for JSON of a given shape and both enforce it while
generating, so the caller never parses free text.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import anthropic

from codesearch.config import Settings

logger = logging.getLogger(__name__)

# Thinking is on by default for Claude; a short answer still needs room for it.
_CLAUDE_MAX_TOKENS = 16000
# Dollars per million input and output tokens, from Anthropic's price list.
CLAUDE_PRICES: Mapping[str, tuple[float, float]] = {
    "claude-fable-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.0, 5.0),
}
# The default model's prices.
CLAUDE_INPUT_PRICE, CLAUDE_OUTPUT_PRICE = CLAUDE_PRICES["claude-opus-5-5"]
# What one answer took on average over the 109 benchmark questions ($2.42 in all with
# the default model): what a question is said to cost before it is asked.
TYPICAL_INPUT_TOKENS = 4545
TYPICAL_OUTPUT_TOKENS = 191
CLAUDE_TYPICAL_COST = 0.022
# The models whose safety classifiers can decline a question get a second model that
# answers it instead, inside the same call. Sent to any other model, the setting is refused.
_SERVER_FALLBACK = frozenset(
    {"claude-fable-5-1", "claude-fable-5", "claude-opus-5-5", "claude-opus-5"}
)
_FALLBACK_MODEL = "claude-opus-4-8"
_FALLBACK_BETA = "server-side-fallback-2026-06-01"

# Asking the server which models it has is a matter of milliseconds when it is there.
_OLLAMA_CHECK_SECONDS = 3
# A local model on a CPU reads a few dozen tokens a second: an answer takes minutes.
_OLLAMA_TIMEOUT_SECONDS = 1800
# Ollama cuts a prompt that does not fit its context window, silently and from
# the start, which would remove the instructions. So the window is always set,
# with room for the answer, and never left to the server's default.
_OLLAMA_MIN_CONTEXT = 8192
_OLLAMA_MAX_CONTEXT = 32768
# An answer is a paragraph or two. A small model that loses its way writes until
# it is stopped, at a few tokens a second, so it is stopped early; what it
# wrote is then reported as cut off, not shown as an answer.
_OLLAMA_ANSWER_TOKENS = 800
# The same failure is kept short where the server allows it. A text may not run
# past this many characters: a claim is a sentence or two, and this is three
# long ones. And a list may not run past this many items: an answer is a few
# claims, and a function that calls more than this is not explained in one.
_OLLAMA_ANSWER_CHARACTERS = 400
_OLLAMA_LISTED = 6
_SENTENCE = re.compile(r"[^.!?\n]+[.!?\n]*\s*")
# A small model sometimes starts an answer well and then repeats one sentence
# until it is stopped. Asked again with some chance in its choice of words it
# rarely does; the seed is fixed, so the second try is as repeatable as the first.
# (Penalising repetition instead makes it avoid the very names the answer is about.)
_OLLAMA_SECOND_TRY = {"temperature": 0.4, "seed": 1}
# What Ollama says when it stops a model that writes the same token over and over.
_REPEAT_LIMIT = "repeat limit"
# A rough figure for code and prose alike; only used to size the window.
_CHARACTERS_PER_TOKEN = 3


class ModelError(Exception):
    """The model could not be asked. The message is fit to show to the person asking."""


# Called with each piece of the reply as the model writes it, and with None when what
# was written so far does not count: the model is asked again and starts over.
OnText = Callable[[str | None], None]


@dataclass(frozen=True, slots=True)
class Reply:
    data: Mapping[str, Any] | None
    """The JSON the model wrote; None if it stopped before finishing or wrote something else."""
    stopped: Literal["done", "refused", "cut"]
    model: str
    input_tokens: int
    output_tokens: int


class ChatModel(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def local(self) -> bool:
        """Whether it runs on hardware of ours, which makes an answer free and slower."""
        ...

    def ask(
        self, system: str, prompt: str, schema: Mapping[str, Any], on_text: OnText | None = None
    ) -> Reply:
        """One question, answered as JSON that fits ``schema``. Raises `ModelError`.

        ``on_text`` is given the reply as it is written, a piece at a time.
        """
        ...

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        """What a call of that size costs, in dollars."""
        ...

    def unavailable(self) -> str | None:
        """Why it cannot be asked right now, in words fit to show; None if it can.

        Asked before a search is made for it: finding the sources takes a
        while, and there is no point if nothing can read them.
        """
        ...


class ClaudeModel:
    """Claude, through Anthropic's API."""

    local = False

    def __init__(
        self,
        client: anthropic.Anthropic,
        model: str,
        prices: tuple[float, float] | None = None,
    ) -> None:
        """``prices``, in dollars per million input and output tokens, override the list."""
        self.name = model
        self._client = client
        listed = CLAUDE_PRICES.get(model)
        if prices is None and listed is None:
            logger.warning(
                "the price of %s is not known here; costs are shown at the prices of the "
                "default model. Set CODESEARCH_ANSWER_INPUT_PRICE and "
                "CODESEARCH_ANSWER_OUTPUT_PRICE",
                model,
            )
        self._prices = prices or listed or (CLAUDE_INPUT_PRICE, CLAUDE_OUTPUT_PRICE)

    def ask(
        self, system: str, prompt: str, schema: Mapping[str, Any], on_text: OnText | None = None
    ) -> Reply:
        request: dict[str, Any] = {
            "model": self.name,
            "max_tokens": _CLAUDE_MAX_TOKENS,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"format": {"type": "json_schema", "schema": dict(schema)}},
        }
        if self.name in _SERVER_FALLBACK:
            # If the model's safety classifiers decline a request, retry it once on
            # the fallback model inside the same call instead of failing the question.
            request["betas"] = [_FALLBACK_BETA]
            request["fallbacks"] = [{"model": _FALLBACK_MODEL}]
        try:
            # Streamed whether or not anyone reads along: a long reply then never
            # runs into the time limit of one HTTP request.
            with self._client.beta.messages.stream(**request) as stream:
                for piece in stream.text_stream:
                    if on_text is not None:
                        on_text(piece)
                response = stream.get_final_message()
        except anthropic.AnthropicError as error:
            raise ModelError(explain_claude_failure(error)) from error
        usage = (response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "refusal":
            return Reply(None, "refused", response.model, *usage)
        if response.stop_reason == "max_tokens":
            return Reply(None, "cut", response.model, *usage)
        # A fallback in the middle of the reply leaves it in two text blocks, what the
        # first model wrote and the rest; together they are the whole reply.
        raw = "".join(block.text for block in response.content if block.type == "text")
        data, stopped = _json_object(raw)
        return Reply(data, stopped, response.model, *usage)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        input_price, output_price = self._prices
        return (input_tokens * input_price + output_tokens * output_price) / 1e6

    def unavailable(self) -> str | None:
        return None  # only a call can tell, and a call costs money


def explain_claude_failure(error: anthropic.AnthropicError) -> str:
    """A message for the person asking; never the raw error, which can carry request details."""
    if isinstance(error, anthropic.AuthenticationError):
        return "the Anthropic API key is missing or not valid; set ANTHROPIC_API_KEY in .env"
    if isinstance(error, anthropic.RateLimitError):
        return "the Anthropic API is rate limiting this key; try again in a minute"
    if isinstance(error, anthropic.APIStatusError):
        return f"the Anthropic API returned an error (HTTP {error.status_code})"
    if isinstance(error, anthropic.APIConnectionError):
        return "could not reach the Anthropic API; check the network connection"
    return "could not call the Anthropic API"


def _json_object(raw: str) -> tuple[Mapping[str, Any] | None, Literal["done", "cut"]]:
    """The object a reply holds, and whether it was written to the end.

    Text that is not JSON is a reply that stopped in the middle; JSON that is
    not an object is a reply that ended but says nothing usable.
    """
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None, "cut"
    return (data if isinstance(data, dict) else None), "done"


# Sends a JSON body to a URL and reads the reply, one JSON object per line as the
# server writes them.
Post = Callable[[str, Mapping[str, Any]], Iterable[Mapping[str, Any]]]


# Reads the JSON a URL answers with.
Get = Callable[[str], Mapping[str, Any]]


def get_json(url: str) -> Mapping[str, Any]:
    with urllib.request.urlopen(url, timeout=_OLLAMA_CHECK_SECONDS) as response:
        reply: Mapping[str, Any] = json.load(response)
    return reply


def post_json_lines(url: str, body: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    # The time limit is for each read: a reply may take minutes in all, but the
    # server sends a piece of it every fraction of a second.
    with urllib.request.urlopen(request, timeout=_OLLAMA_TIMEOUT_SECONDS) as response:
        for line in response:
            if line.strip():
                piece: Mapping[str, Any] = json.loads(line)
                yield piece


class OllamaModel:
    """A model served by Ollama: free, private, and as fast as the machine it runs on."""

    local = True

    def __init__(
        self, url: str, model: str, post: Post = post_json_lines, get: Get = get_json
    ) -> None:
        self.name = model
        self._server = url.rstrip("/")
        self._url = self._server + "/api/chat"
        self._post = post
        self._get = get

    def unavailable(self) -> str | None:
        try:
            listed = self._get(self._server + "/api/tags")
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
            return (
                f"answers are written by a free model served by Ollama, which is not running at "
                f"{self._server}. Install it from https://ollama.com, start it with "
                f"`ollama serve`, and get the model with `ollama pull {self.name}`"
            )
        names = {str(model.get("name")) for model in listed.get("models", ())}
        if not names & {self.name, f"{self.name}:latest"}:
            return f"Ollama does not have the model {self.name}; run `ollama pull {self.name}`"
        return None

    def ask(
        self, system: str, prompt: str, schema: Mapping[str, Any], on_text: OnText | None = None
    ) -> Reply:
        # The same question should get the same answer.
        reply = self._ask(system, prompt, schema, {"temperature": 0, "seed": 0}, on_text)
        if reply.stopped != "cut":
            return reply
        if on_text is not None:
            on_text(None)  # what the first try wrote is not the answer
        again = self._ask(system, prompt, schema, _OLLAMA_SECOND_TRY, on_text)
        # Both tries were work the machine did.
        return Reply(
            again.data,
            again.stopped,
            again.model,
            reply.input_tokens + again.input_tokens,
            reply.output_tokens + again.output_tokens,
        )

    def _ask(
        self,
        system: str,
        prompt: str,
        schema: Mapping[str, Any],
        sampling: Mapping[str, Any],
        on_text: OnText | None,
    ) -> Reply:
        body = {
            "model": self.name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            # A piece at a time, as it is written: someone can read along, and a
            # reply that takes minutes never waits in one silent request.
            "stream": True,
            # The reply is constrained to the schema as it is generated.
            "format": bounded(schema),
            # Models that think aloud first take several times longer on a CPU.
            "think": False,
            "options": {
                "num_ctx": context_window(system, prompt),
                "num_predict": _OLLAMA_ANSWER_TOKENS,
                **sampling,
            },
        }
        pieces: list[str] = []
        last: Mapping[str, Any] = {}
        try:
            for chunk in self._post(self._url, body):
                if chunk.get("error"):
                    said = str(chunk["error"])
                    if _REPEAT_LIMIT in said:
                        return Reply(None, "cut", self.name, 0, 0)
                    raise ModelError(f"Ollama could not answer: {said[:200]}")
                piece = str(chunk.get("message", {}).get("content", ""))
                if piece:
                    pieces.append(piece)
                    if on_text is not None:
                        on_text(piece)
                last = chunk
        except urllib.error.HTTPError as error:
            said = _server_message(error)
            if _REPEAT_LIMIT in said:
                # The server's own stop for a model that writes one token for
                # ever: the same failure as running into the length limit.
                return Reply(None, "cut", self.name, 0, 0)
            raise ModelError(self._explain(error, said)) from error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise ModelError(
                f"could not reach Ollama at {self._url.removesuffix('/api/chat')}; "
                "start it with `ollama serve`"
            ) from error
        # The last piece says how it ended and what it took.
        usage = (int(last.get("prompt_eval_count", 0)), int(last.get("eval_count", 0)))
        model = str(last.get("model") or self.name)
        content = "".join(pieces)
        if not content and not usage[1]:
            # What Ollama sends when the process running the model died, which
            # on a small machine means it ran out of memory. Not an answer cut short.
            raise ModelError(
                f"Ollama returned nothing for {self.name}: the model probably ran out of "
                "memory. Use a smaller one, or free some memory; Ollama's log says more"
            )
        if not last.get("done") or last.get("done_reason") == "length":
            return Reply(None, "cut", model, *usage)
        data, stopped = _json_object(content)
        return Reply(tidied(data) if data is not None else None, stopped, model, *usage)

    def _explain(self, error: urllib.error.HTTPError, said: str) -> str:
        if error.code == 404:
            return f"Ollama does not have the model {self.name}; run `ollama pull {self.name}`"
        return f"Ollama returned an error (HTTP {error.code})" + (f": {said[:200]}" if said else "")

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return 0.0


def _server_message(error: urllib.error.HTTPError) -> str:
    """What Ollama says went wrong, from the body of an error reply; empty if it does not say."""
    try:
        return str(json.loads(error.read()).get("error", ""))
    except (ValueError, AttributeError, OSError):
        return ""


def bounded(schema: Mapping[str, Any]) -> dict[str, Any]:
    """``schema`` with a limit on the length of every text and every list in it."""
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    limited = dict(schema)
    if "string" in kinds:
        limited = {"maxLength": _OLLAMA_ANSWER_CHARACTERS, **limited}
    if "array" in kinds:
        limited = {"maxItems": _OLLAMA_LISTED, **limited}
    if isinstance(schema.get("items"), Mapping):
        limited["items"] = bounded(schema["items"])
    if isinstance(schema.get("properties"), Mapping):
        limited["properties"] = {
            name: bounded(described) for name, described in schema["properties"].items()
        }
    return limited


def tidied(value: Any) -> Any:
    """Every text in a reply as `once` leaves it."""
    if isinstance(value, str):
        return once(value)
    if isinstance(value, list):
        return [tidied(item) for item in value]
    if isinstance(value, dict):
        return {key: tidied(item) for key, item in value.items()}
    return value


def once(text: str) -> str:
    """``text`` up to the first sentence it had already said, and without a last one cut short.

    What a model that fell into repeating itself wrote after that point says
    nothing new, and a text that ran into the limit ends mid-sentence.
    """
    seen: set[str] = set()
    kept = len(text)
    for sentence in _SENTENCE.finditer(text):
        said = sentence.group().strip()
        if len(said) > 30 and said in seen:
            kept = sentence.start()
            break
        seen.add(said)
    text = text[:kept]
    if len(text) >= _OLLAMA_ANSWER_CHARACTERS:
        ends = [match.end() for match in re.finditer(r"[.!?](\s|$)", text)]
        text = text[: ends[-1]] if ends else text
    return text.rstrip()


def context_window(system: str, prompt: str) -> int:
    """A context window that holds the whole prompt and the answer, in tokens."""
    needed = (len(system) + len(prompt)) // _CHARACTERS_PER_TOKEN + _OLLAMA_ANSWER_TOKENS
    window = _OLLAMA_MIN_CONTEXT
    while window < needed and window < _OLLAMA_MAX_CONTEXT:
        window *= 2
    return window


def from_settings(settings: Settings) -> ChatModel | None:
    """The model the settings choose; None if it is the paid one and there is no key."""
    if settings.answer_provider == "ollama":
        return OllamaModel(settings.ollama_url, settings.ollama_model)
    key = settings.anthropic_api_key
    if key is None or not key.get_secret_value():
        return None
    client = anthropic.Anthropic(api_key=key.get_secret_value())
    given = settings.answer_input_price, settings.answer_output_price
    prices = (given[0], given[1]) if given[0] is not None and given[1] is not None else None
    return ClaudeModel(client, settings.answer_model, prices)


def typical_cost(model: ChatModel) -> float:
    """What a question usually costs with ``model``, to say before it is asked."""
    return model.cost(TYPICAL_INPUT_TOKENS, TYPICAL_OUTPUT_TOKENS)
