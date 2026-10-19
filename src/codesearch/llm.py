"""The language model that writes an answer.

Two are supported behind one small interface: Claude through Anthropic's API,
and any model served by Ollama on this machine or another. The rest of the
code does not know which one it is talking to.

Both are asked for JSON of a given shape and both enforce it while
generating, so the caller never parses free text.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import anthropic

from codesearch.config import Settings

# Thinking is on by default for Claude; a short answer still needs room for it.
_CLAUDE_MAX_TOKENS = 16000
# Dollars per million tokens for the default Claude model. Change both if the model changes.
CLAUDE_INPUT_PRICE = 4.0
CLAUDE_OUTPUT_PRICE = 20.0
# What one answer cost on average over the 109 benchmark questions ($2.42 in all).
CLAUDE_TYPICAL_COST = 0.022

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
# A rough figure for code and prose alike; only used to size the window.
_CHARACTERS_PER_TOKEN = 3


class ModelError(Exception):
    """The model could not be asked. The message is fit to show to the person asking."""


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

    def ask(self, system: str, prompt: str, schema: Mapping[str, Any]) -> Reply:
        """One question, answered as JSON that fits ``schema``. Raises `ModelError`."""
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

    def __init__(self, client: anthropic.Anthropic, model: str) -> None:
        self.name = model
        self._client = client

    def ask(self, system: str, prompt: str, schema: Mapping[str, Any]) -> Reply:
        try:
            response = self._client.beta.messages.create(
                model=self.name,
                max_tokens=_CLAUDE_MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"format": {"type": "json_schema", "schema": dict(schema)}},
                # If the model's safety classifiers decline a request, retry it once on
                # the fallback model inside the same call instead of failing the question.
                betas=["server-side-fallback-2026-06-01"],
                fallbacks=[{"model": "claude-opus-4-8"}],
            )
        except anthropic.AnthropicError as error:
            raise ModelError(explain_claude_failure(error)) from error
        usage = (response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason == "refusal":
            return Reply(None, "refused", response.model, *usage)
        if response.stop_reason == "max_tokens":
            return Reply(None, "cut", response.model, *usage)
        raw = next(block.text for block in response.content if block.type == "text")
        return Reply(json.loads(raw), "done", response.model, *usage)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * CLAUDE_INPUT_PRICE + output_tokens * CLAUDE_OUTPUT_PRICE) / 1e6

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


# Sends a JSON body to a URL and returns the JSON reply.
Post = Callable[[str, Mapping[str, Any]], Mapping[str, Any]]


# Reads the JSON a URL answers with.
Get = Callable[[str], Mapping[str, Any]]


def get_json(url: str) -> Mapping[str, Any]:
    with urllib.request.urlopen(url, timeout=_OLLAMA_CHECK_SECONDS) as response:
        reply: Mapping[str, Any] = json.load(response)
    return reply


def post_json(url: str, body: Mapping[str, Any]) -> Mapping[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=_OLLAMA_TIMEOUT_SECONDS) as response:
        reply: Mapping[str, Any] = json.load(response)
    return reply


class OllamaModel:
    """A model served by Ollama: free, private, and as fast as the machine it runs on."""

    local = True

    def __init__(self, url: str, model: str, post: Post = post_json, get: Get = get_json) -> None:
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

    def ask(self, system: str, prompt: str, schema: Mapping[str, Any]) -> Reply:
        # The same question should get the same answer.
        reply = self._ask(system, prompt, schema, {"temperature": 0, "seed": 0})
        if reply.stopped != "cut":
            return reply
        again = self._ask(system, prompt, schema, _OLLAMA_SECOND_TRY)
        # Both tries were work the machine did.
        return Reply(
            again.data,
            again.stopped,
            again.model,
            reply.input_tokens + again.input_tokens,
            reply.output_tokens + again.output_tokens,
        )

    def _ask(
        self, system: str, prompt: str, schema: Mapping[str, Any], sampling: Mapping[str, Any]
    ) -> Reply:
        body = {
            "model": self.name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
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
        try:
            reply = self._post(self._url, body)
        except urllib.error.HTTPError as error:
            said = _server_message(error)
            if "repeat limit" in said:
                # The server's own stop for a model that writes one token for
                # ever: the same failure as running into the length limit.
                return Reply(None, "cut", self.name, 0, 0)
            raise ModelError(self._explain(error, said)) from error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise ModelError(
                f"could not reach Ollama at {self._url.removesuffix('/api/chat')}; "
                "start it with `ollama serve`"
            ) from error
        if reply.get("error"):
            raise ModelError(f"Ollama could not answer: {str(reply['error'])[:200]}")
        usage = (int(reply.get("prompt_eval_count", 0)), int(reply.get("eval_count", 0)))
        model = str(reply.get("model") or self.name)
        content = str(reply.get("message", {}).get("content", ""))
        if not content and not usage[1]:
            # What Ollama sends when the process running the model died, which
            # on a small machine means it ran out of memory. Not an answer cut short.
            raise ModelError(
                f"Ollama returned nothing for {self.name}: the model probably ran out of "
                "memory. Use a smaller one, or free some memory; Ollama's log says more"
            )
        if reply.get("done_reason") == "length":
            return Reply(None, "cut", model, *usage)
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            return Reply(None, "cut", model, *usage)
        if not isinstance(data, dict):
            return Reply(None, "done", model, *usage)
        return Reply(tidied(data), "done", model, *usage)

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
    return ClaudeModel(client, settings.answer_model)
