"""Answers written by an LLM from retrieved sources, with citations that are checked."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

import anthropic

from codesearch.search import Hit

# Thinking is on by default for this model; a short answer still needs room for it.
_MAX_TOKENS = 16000
# A citation marker is `[3]` in prose. The same characters also occur in code
# the answer quotes (`parts[0]`), which must not be read as a citation: code
# spans are removed first, and a marker glued to a name or a call is ignored.
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
_MARKER = re.compile(r"(?<![\w)])\[(\d+)\]")

# Dollars per million tokens for the default answer model. Change both if the model changes.
INPUT_PRICE = 4.0
OUTPUT_PRICE = 20.0
# What one answer cost on average over the 109 benchmark questions ($2.42 in all).
TYPICAL_COST = 0.022


def cost(input_tokens: int, output_tokens: int) -> float:
    """What a call cost, in dollars."""
    return (input_tokens * INPUT_PRICE + output_tokens * OUTPUT_PRICE) / 1_000_000


def explain_failure(error: anthropic.AnthropicError) -> str:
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


SYSTEM_PROMPT = """\
You answer questions about a code repository for a developer who is reading its code.

You are given numbered sources: chunks of the repository's code and documentation, each \
with its file path and line range. They were retrieved by a search engine, so some of them \
may be irrelevant to the question.

Base the answer only on these sources. The developer will open the lines you cite to check \
what you say, so a claim the sources do not support is worse than no answer: it sends them \
to the wrong place. If the sources do not contain the answer, set "answered" to false and \
say in one or two sentences what is missing; do not fill the gap from general knowledge of \
the library or of Python.

After each claim, put the number of the source that supports it in square brackets, like \
[2]. List in "citations" every source number you used. Cite only sources that actually \
support what you wrote.

Write for someone who knows Python but not this code base: name the function or class, say \
what it does and how, and quote identifiers exactly as they appear in the sources. Keep it \
as short as the question allows.
"""

# Structured output: the response is guaranteed to be JSON of this shape.
_SCHEMA = {
    "type": "object",
    "properties": {
        "answered": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answered", "answer", "citations"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class Source:
    """One retrieved chunk as shown to the model."""

    number: int
    hit: Hit
    text: str


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    answered: bool
    """False when the model said the sources were not enough, refused, or cited nothing valid."""
    citations: tuple[Source, ...]
    """The sources the answer cites, after validation."""
    rejected: tuple[int, ...]
    """Cited numbers that match no source. They are dropped, and reported here."""
    model: str
    input_tokens: int
    output_tokens: int


def number_sources(hits: Sequence[Hit], texts: Sequence[str]) -> list[Source]:
    return [
        Source(number, hit, text)
        for number, (hit, text) in enumerate(zip(hits, texts, strict=True), start=1)
    ]


def build_prompt(question: str, sources: Sequence[Source], chain: int = 0) -> str:
    """The sources and the question, as the model reads them.

    ``chain`` says how many of the first sources are consecutive steps of a
    chain of calls. The model is told, because their order is then a fact
    about the code and not a ranking.
    """
    parts = []
    if chain > 1:
        parts.append(
            f"Sources 1 to {chain} are consecutive steps of a chain of calls found in the "
            "repository's call graph, in order: each calls the next. The other sources are "
            "search results.\n"
        )
    for source in sources:
        location = f"{source.hit.path}, lines {source.hit.start_line}-{source.hit.end_line}"
        label = f" ({source.hit.symbol})" if source.hit.symbol else ""
        parts.append(f'<source number="{source.number}" location="{location}{label}">')
        parts.append(source.text.rstrip("\n"))
        parts.append("</source>")
    return "\n".join(parts) + f"\n\nQuestion: {question}"


def check_citations(
    text: str, listed: Sequence[int], sources: Sequence[Source]
) -> tuple[tuple[Source, ...], tuple[int, ...]]:
    """Keep the citations that point at a real source; return the others separately.

    A citation is a number in the "citations" list or a ``[n]`` marker in the
    text. The model can only cite what it was shown, so a number outside the
    sources is an invention and must not reach the reader as a link.
    """
    by_number = {source.number: source for source in sources}
    prose = _CODE.sub(" ", text)
    cited = dict.fromkeys([*listed, *(int(number) for number in _MARKER.findall(prose))])
    valid = tuple(by_number[number] for number in cited if number in by_number)
    rejected = tuple(number for number in cited if number not in by_number)
    return valid, rejected


def answer_question(
    question: str,
    sources: Sequence[Source],
    *,
    client: anthropic.Anthropic,
    model: str,
    chain: int = 0,
) -> Answer:
    """Ask the model to answer ``question`` from ``sources`` and validate what it cites."""
    response = client.beta.messages.create(
        model=model,
        max_tokens=_MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(question, sources, chain)}],
        output_config={"format": {"type": "json_schema", "schema": _SCHEMA}},
        # If the model's safety classifiers decline a request, retry it once on
        # the fallback model inside the same call instead of failing the question.
        betas=["server-side-fallback-2026-06-01"],
        fallbacks=[{"model": "claude-opus-4-8"}],
    )
    usage = (response.usage.input_tokens, response.usage.output_tokens)
    if response.stop_reason == "refusal":
        return Answer(
            "The model declined to answer this question.", False, (), (), response.model, *usage
        )
    if response.stop_reason == "max_tokens":
        return Answer(
            "The answer was cut off before it was complete.", False, (), (), response.model, *usage
        )

    raw = next(block.text for block in response.content if block.type == "text")
    data = json.loads(raw)
    text = str(data["answer"])
    valid, rejected = check_citations(text, data["citations"], sources)
    # An answer that cites nothing checkable is not an answer the reader can verify.
    answered = bool(data["answered"]) and bool(valid)
    return Answer(text, answered, valid, rejected, response.model, *usage)
