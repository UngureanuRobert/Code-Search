import { useState } from "react";

import { api, type Mode, type SearchResponse } from "../api";
import { waitingText } from "../format";
import { useRequest } from "../useRequest";
import { CodeCard } from "./CodeBlock";
import { QueryForm } from "./QueryForm";
import { Status } from "./Status";
import { Timings } from "./Timings";

const EXAMPLES = ["AsyncClient", "how are redirects followed", "where is the proxy chosen from the environment"];

/** Find code: by name, by keywords, by meaning, or all three combined. */
export function SearchPanel({ repo }: { repo: string }) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<Mode>("rerank");
  const [state, run] = useRequest<SearchResponse>();

  return (
    <>
      <QueryForm
        label="A name, or a question in plain words"
        placeholder="AsyncClient, or: how are redirects followed"
        value={query}
        onChange={setQuery}
        mode={mode}
        onModeChange={setMode}
        submitText="Search"
        busy={state.status === "loading"}
        examples={EXAMPLES}
        onSubmit={() => run((signal) => api.search({ repo, query, mode, limit: 10 }, signal))}
      />
      <Status state={state} waiting={waitingText(mode)}>
        {(data) => (
          <>
            <Timings timings={data.timings} totalMs={data.total_ms} />
            {data.results.length === 0 && <p className="notice">Nothing was found.</p>}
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
