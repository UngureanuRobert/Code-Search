"""Answers written by an LLM from retrieved sources, with citations that are checked."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from codesearch.llm import ChatModel
from codesearch.search import Followed, Hit

# A citation marker is `[3]` in prose. The same characters also occur in code
# the answer quotes (`parts[0]`), which must not be read as a citation: code
# spans are removed first, and a marker glued to a name or a call is ignored.
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
_MARKER = re.compile(r"(?<![\w)])\[(\d+)\]")
_NOTHING_FOLLOWED = Followed()
# A sentence and the punctuation that ends it.
_ENDING = re.compile(r"(.*?)([.!?:;]*)$", re.DOTALL)


SYSTEM_PROMPT = """\
You answer questions about a code repository for a developer who is reading its code.

You are given numbered sources: chunks of the repository's code and documentation, each \
with its file path and line range. They were retrieved by a search engine, so some of them \
may be irrelevant to the question.

Base the answer only on these sources. The developer will open the source you give for \
each claim to check it, so a claim the sources do not support is worse than no answer: it \
sends them to the wrong place. Do not fill a gap from general knowledge of the library or \
of Python.

Write the answer as a list of claims, in the order a reader should read them. A claim is \
one or two sentences, and its "source" is the number of the one source that shows it is \
true. To use two sources, write two claims. Write nothing that no source shows. If the \
sources do not contain the answer, write one claim that says what is missing, with \
"source" set to null.

Write for someone who knows Python but not this code base: name the function or class, say \
what it does and how, and quote identifiers exactly as they appear in the sources. Keep it \
as short as the question allows.

Set "answered" last, once the claims are written: true if they answer the question from \
the sources, false if they say what is missing.
"""

# Structured output: the reply is guaranteed to be JSON of this shape, written in this
# order. A claim cannot be written without saying which source shows it, so the reader can
# check each one: left to mark sources in free text, a small model marked none and listed
# all eight. "answered" comes last: asked for first, a small model decided it had no answer
# before it had looked at the sources, and then often wrote the right one all the same.
_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "source": {"type": ["integer", "null"]},
                },
                "required": ["text", "source"],
                "additionalProperties": False,
            },
        },
        "answered": {"type": "boolean"},
    },
    "required": ["claims", "answered"],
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
    cost: float = 0.0
    """Dollars this answer cost; nothing for a model that runs on hardware of ours."""


def number_sources(hits: Sequence[Hit], texts: Sequence[str]) -> list[Source]:
    return [
        Source(number, hit, text)
        for number, (hit, text) in enumerate(zip(hits, texts, strict=True), start=1)
    ]


def build_prompt(
    question: str, sources: Sequence[Source], followed: Followed = _NOTHING_FOLLOWED
) -> str:
    """The sources and the question, as the model reads them.

    ``followed`` says how many of the first sources came from the call graph
    and how they are laid out. The model is told, because their order is then
    a fact about the code and not a ranking.
    """
    parts = []
    if followed.count > 1 and followed.layout == "chain":
        parts.append(
            f"{_chains(followed.calls)}Sources 1 to {followed.count} are consecutive steps of a "
            "chain of calls found in the repository's call graph, in order: each calls the "
            "next. The other sources are search results.\n"
        )
    elif followed.count > 1 and followed.layout == "calls":
        parts.append(
            f"{_called(followed.calls)}Source 1 is the function the question names. Sources 2 "
            f"to {followed.count} are functions it calls, in the order of the calls, found in "
            "the repository's call graph. The other sources are search results.\n"
        )
    for source in sources:
        location = f"{source.hit.path}, lines {source.hit.start_line}-{source.hit.end_line}"
        label = f" ({source.hit.symbol})" if source.hit.symbol else ""
        parts.append(f'<source number="{source.number}" location="{location}{label}">')
        parts.append(source.text.rstrip("\n"))
        parts.append("</source>")
    return "\n".join(parts) + f"\n\nQuestion: {question}"


def _chains(calls: Sequence[Sequence[str]]) -> str:
    """The chains the graph found, by name: a small model does not work them out from the code."""
    ways = [
        f"`{chain[0]}` calls " + ", which calls ".join(f"`{name}`" for name in chain[1:])
        for chain in calls
        if len(chain) > 1
    ]
    if not ways:
        return ""
    return f"According to the repository's call graph, {'; and '.join(ways)}. "


def _called(calls: Sequence[Sequence[str]]) -> str:
    """Everything the function calls, by name: more than there may be room to show."""
    if not calls or len(calls[0]) < 2:
        return ""
    function, *called = calls[0]
    listed = ", ".join(f"`{name}`" for name in called)
    return (
        f"According to the repository's call graph, `{function}` calls, in this order: "
        f"{listed}. Not all of them need be among the sources. "
    )


def written(claims: object) -> tuple[str, list[int]]:
    """The answer as the reader sees it, each claim followed by its source as ``[n]``.

    Also the sources the claims give, in order. A claim said twice, as a
    model that repeats itself does, is shown once.
    """
    parts: list[str] = []
    cited: list[int] = []
    seen: set[str] = set()
    for claim in claims if isinstance(claims, list) else ():
        said = str(claim.get("text", "")).strip() if isinstance(claim, dict) else ""
        if not said or said in seen:
            continue
        seen.add(said)
        source = claim.get("source")
        if isinstance(source, int) and not isinstance(source, bool):
            cited.append(source)
            if f"[{source}]" not in said:
                # Before the full stop, as a citation is written by hand.
                body, mark = _ENDING.match(said).groups()  # type: ignore[union-attr]
                said = f"{body} [{source}]{mark}"
        parts.append(said)
    return " ".join(parts), cited


def check_citations(
    text: str, listed: Sequence[int], sources: Sequence[Source]
) -> tuple[tuple[Source, ...], tuple[int, ...]]:
    """Keep the citations that point at a real source; return the others separately.

    A citation is the source a claim gives or a ``[n]`` marker in the text.
    The model can only cite what it was shown, so a number outside the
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
    model: ChatModel,
    followed: Followed = _NOTHING_FOLLOWED,
) -> Answer:
    """Ask the model to answer ``question`` from ``sources`` and validate what it cites."""
    reply = model.ask(SYSTEM_PROMPT, build_prompt(question, sources, followed), _SCHEMA)
    usage = (reply.input_tokens, reply.output_tokens)
    spent = model.cost(*usage)
    if reply.stopped == "refused":
        text = "The model declined to answer this question."
        return Answer(text, False, (), (), reply.model, *usage, spent)
    if reply.data is None:
        text = "The answer was cut off before it was complete."
        return Answer(text, False, (), (), reply.model, *usage, spent)

    text, listed = written(reply.data.get("claims", ()))
    valid, rejected = check_citations(text, listed, sources)
    # An answer that cites nothing checkable is not an answer the reader can verify.
    answered = bool(reply.data.get("answered")) and bool(valid)
    return Answer(text, answered, valid, rejected, reply.model, *usage, spent)
