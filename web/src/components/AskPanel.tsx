import { useState } from "react";

import { api, type AskResponse, type Claim, type Info, type Source, type StageTime } from "../api";
import { addStage, formatCost, splitAnswer } from "../format";
import { useRequest } from "../useRequest";
import { CodeCard } from "./CodeBlock";
import { QueryForm } from "./QueryForm";
import { Status } from "./Status";
import { Timings } from "./Timings";

const EXAMPLES = [
  "How does the client decide which transport handles a request?",
  "What happens when a response has an error status?",
];

/** What has been told of an answer that is still coming together. */
interface Progress {
  stages: StageTime[];
  sources: Source[];
  claims: Claim[];
}

const NOTHING_YET: Progress = { stages: [], sources: [], claims: [] };

function sourceLabel(source: Source): string {
  const number = `[${source.number}]`;
  const notes = [source.cited && "cited", source.followed && "on the call path"].filter(Boolean);
  return notes.length > 0 ? `${number} ${notes.join(", ")}` : number;
}

/** An answer's text, with each citation drawn as a link to its source below. */
function AnswerText({ text, sources }: { text: string; sources: readonly number[] }) {
  return (
    <p className="answer">
      {splitAnswer(text, sources).map((part, index) => {
        if (part.kind === "citation") {
          return (
            <a key={index} className="citation" href={`#source-${part.number}`}>
              [{part.number}]
            </a>
          );
        }
        if (part.kind === "code") return <code key={index}>{part.text}</code>;
        if (part.kind === "strong") return <strong key={index}>{part.text}</strong>;
        return <span key={index}>{part.text}</span>;
      })}
    </p>
  );
}

function SourceList({ sources }: { sources: Source[] }) {
  return (
    <>
      <h2>Sources the model was given</h2>
      {sources.some((source) => source.followed) && (
        <p className="hint">
          The sources marked &ldquo;on the call path&rdquo; come from the call graph: the calls
          the question asks about, in order. The rest come from the search.
        </p>
      )}
      {sources.map((source) => (
        <CodeCard
          key={source.number}
          id={`source-${source.number}`}
          hit={source}
          label={sourceLabel(source)}
          highlighted={source.cited}
        />
      ))}
    </>
  );
}

/** The answer as far as it has come: the stages so far, the claims written, the sources. */
function Coming({ progress }: { progress: Progress }) {
  const total = progress.stages.reduce((sum, stage) => sum + stage.ms, 0);
  const numbers = progress.sources.map((source) => source.number);
  return (
    <>
      <Timings timings={progress.stages} totalMs={total} />
      {progress.claims.length > 0 && (
        <section className="card answer-card writing" aria-label="The answer so far" aria-live="polite">
          <AnswerText text={progress.claims.map((claim) => claim.text).join(" ")} sources={numbers} />
          <footer className="muted">Still being written. Its citations are checked once it is complete.</footer>
        </section>
      )}
      {progress.sources.length > 0 && <SourceList sources={progress.sources} />}
    </>
  );
}

function Answer({ data }: { data: AskResponse }) {
  return (
    <>
      <Timings timings={data.timings} totalMs={data.total_ms} />
      <section className="card answer-card">
        <AnswerText text={data.answer} sources={data.sources.map((source) => source.number)} />
        {!data.answered && (
          <p className="notice">
            The sources did not support a full answer, so this is not presented as one.
          </p>
        )}
        {data.rejected.length > 0 && (
          <p className="notice">
            The model cited {data.rejected.map((number) => `[${number}]`).join(", ")}, which
            matches no source. Those citations were dropped.
          </p>
        )}
        <footer className="muted">
          {data.model} · {data.input_tokens.toLocaleString()} tokens in,{" "}
          {data.output_tokens.toLocaleString()} out ·{" "}
          {data.cost_usd > 0 ? `this answer cost ${formatCost(data.cost_usd)}` : "this answer was free"}
        </footer>
      </section>
      <SourceList sources={data.sources} />
    </>
  );
}

/** Ask a question; a language model answers from the search results and cites them. */
export function AskPanel({ repo, info }: { repo: string; info: Info }) {
  const [question, setQuestion] = useState("");
  const [state, run] = useRequest<AskResponse>();
  const [progress, setProgress] = useState<Progress>(NOTHING_YET);
  const price = formatCost(info.typical_answer_cost_usd);

  const ask = () =>
    run((signal) => {
      setProgress(NOTHING_YET);
      // What a question that was replaced by a newer one still reports is not shown.
      const update = (change: (current: Progress) => Progress) => {
        if (!signal.aborted) setProgress(change);
      };
      return api.askStream(
        { repo, question },
        {
          onStage: (stage) => update((current) => ({ ...current, stages: addStage(current.stages, stage) })),
          onSources: (sources) => update((current) => ({ ...current, sources })),
          onClaim: (claim) => update((current) => ({ ...current, claims: [...current.claims, claim] })),
          onRestart: () => update((current) => ({ ...current, claims: [] })),
        },
        signal,
      );
    });

  return (
    <>
      {!info.can_answer ? (
        <p className="notice">
          Asking is switched off: the server is set to use the paid API and has no{" "}
          <code>ANTHROPIC_API_KEY</code>. Without that setting a free local model answers.
          Search, impact and history work either way.
        </p>
      ) : info.answer_local ? (
        <p className="notice">
          Answers are written by <code>{info.answer_model}</code>, running on the server itself:
          free, and nothing leaves the machine. Without a GPU an answer takes a few minutes.
        </p>
      ) : (
        <p className="notice cost">
          Each question calls <code>{info.answer_model}</code> through the paid Anthropic API:
          about {price} per question, billed to the key in the server's <code>.env</code>. The
          key never reaches this page.
        </p>
      )}
      <QueryForm
        label="A question about the code"
        placeholder="How does the client decide which transport handles a request?"
        value={question}
        onChange={setQuestion}
        submitText={info.answer_local ? "Ask (free)" : `Ask (about ${price})`}
        busy={state.status === "loading"}
        disabled={!info.can_answer}
        examples={EXAMPLES}
        onSubmit={ask}
      />
      <Status
        state={state}
        waiting={
          info.answer_local
            ? "Searching, then asking the local model… Without a GPU this takes a few minutes."
            : "Searching, then asking the model… This takes a little while."
        }
      >
        {(data) => <Answer data={data} />}
      </Status>
      {state.status === "loading" && <Coming progress={progress} />}
    </>
  );
}
