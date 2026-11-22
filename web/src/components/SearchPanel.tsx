import { useState } from "react";

import { api, type Mode, type SearchResponse } from "../api";
import { looksLikeASentence, waitingText } from "../format";
import { useRequest } from "../useRequest";
import { CodeCard } from "./CodeBlock";
import { QueryForm } from "./QueryForm";
import { Status } from "./Status";
import { Timings } from "./Timings";

/** Find code: by name, by keywords, by meaning, or all three combined. */
export function SearchPanel({ repo, examples }: { repo: string; examples: string[] }) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<Mode>("rerank");
  const [asked, setAsked] = useState<{ query: string; mode: Mode } | null>(null);
  const [state, run] = useRequest<SearchResponse>();

  const search = (text: string, how: Mode) => {
    setAsked({ query: text, mode: how });
    run((signal) => api.search({ repo, query: text, mode: how, limit: 10 }, signal));
  };
  const sentenceByName = asked?.mode === "symbol" && looksLikeASentence(asked.query);

  return (
    <>
      <QueryForm
        label="A name, or a question in plain words"
        placeholder="A function, a class, or: how are errors handled?"
        value={query}
        onChange={setQuery}
        mode={mode}
        onModeChange={setMode}
        submitText="Search"
        busy={state.status === "loading"}
        examples={examples}
        onSubmit={() => search(query, mode)}
      />
      <Status state={state} waiting={waitingText(mode)}>
        {(data) => (
          <>
            <Timings timings={data.timings} totalMs={data.total_ms} />
            {data.results.length === 0 &&
              (sentenceByName ? (
                <p className="notice">
                  “By exact name” only finds a function or a class called exactly that.{" "}
                  <button
                    type="button"
                    className="link"
                    onClick={() => {
                      setMode("rerank");
                      search(asked.query, "rerank");
                    }}
                  >
                    Search it with Smart
                  </button>
                </p>
              ) : (
                <p className="notice">Nothing was found.</p>
              ))}
            {data.tests_left_out && (
              <p className="hint">
                Test files were left out. Mention tests in the question to search them too.
              </p>
            )}
            {data.results.map((hit) => (
              <CodeCard key={`${hit.path}:${hit.start_line}`} hit={hit} />
            ))}
          </>
        )}
      </Status>
    </>
  );
}
