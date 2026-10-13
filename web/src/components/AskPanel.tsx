import { useState } from "react";

import { api, type AskResponse, type Info, type Source } from "../api";
import { formatCost, splitAnswer } from "../format";
import { useRequest } from "../useRequest";
import { CodeCard } from "./CodeBlock";
import { QueryForm } from "./QueryForm";
import { Status } from "./Status";
import { Timings } from "./Timings";

const EXAMPLES = [
  "How does the client decide which transport handles a request?",
  "What happens when a response has an error status?",
];

function sourceLabel(source: Source): string {
  const number = `[${source.number}]`;
  const notes = [source.cited && "cited", source.followed && "on the call path"].filter(Boolean);
  return notes.length > 0 ? `${number} ${notes.join(", ")}` : number;
}

/** The answer text, with each citation drawn as a link to its source below. */
function AnswerText({ data }: { data: AskResponse }) {
  const parts = splitAnswer(
    data.answer,
    data.sources.map((source) => source.number),
  );
  return (
    <p className="answer">
      {parts.map((part, index) => {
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

function Answer({ data }: { data: AskResponse }) {
  return (
    <>
      <Timings timings={data.timings} totalMs={data.total_ms} />
      <section className="card answer-card">
        <AnswerText data={data} />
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
      <h2>Sources the model was given</h2>
      {data.sources.some((source) => source.followed) && (
        <p className="hint">
          The sources marked &ldquo;on the call path&rdquo; come from the call graph: the calls
          the question asks about, in order. The rest come from the search.
        </p>
      )}
      {data.sources.map((source) => (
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

/** Ask a question; a language model answers from the search results and cites them. */
export function AskPanel({ repo, info }: { repo: string; info: Info }) {
  const [question, setQuestion] = useState("");
  const [state, run] = useRequest<AskResponse>();
  const price = formatCost(info.typical_answer_cost_usd);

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
        onSubmit={() => run((signal) => api.ask({ repo, question }, signal))}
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
    </>
  );
}
