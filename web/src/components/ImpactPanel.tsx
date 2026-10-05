import { useState } from "react";

import { api, type ImpactResponse } from "../api";
import { groupBy } from "../format";
import { useRequest } from "../useRequest";
import { QueryForm } from "./QueryForm";
import { Status } from "./Status";
import { Timings } from "./Timings";

const EXAMPLES = ["Client.send", "BaseTransport", "get_environment_proxies"];

// How the target of a reference was worked out, from surest to a guess.
const CONFIDENCE: Record<string, string> = {
  local: "defined in the same file",
  import: "reached through an import",
  self: "a method of the same class",
  inherited: "found on a base class",
  typed: "a method of the class the variable holds",
  name: "a guess: the only definition with that name",
};

function depthTitle(depth: number): string {
  if (depth === 1) return "Uses it directly";
  if (depth === 2) return "Uses something that uses it";
  return `${depth} steps away`;
}

function Impact({ data }: { data: ImpactResponse }) {
  const files = new Set(data.definitions.map((definition) => definition.path));
  return (
    <>
      <Timings timings={data.timings} totalMs={data.total_ms} />
      <p className="notice">
        {data.definitions.length === 1 ? "One definition" : `${data.definitions.length} definitions`}{" "}
        in {files.size === 1 ? [...files][0] : `${files.size} files`};{" "}
        {data.dependents.length === 0
          ? "nothing in the repository was found to use it."
          : `${data.dependents.length} places depend on it.`}
        {data.guesses > 0 &&
          ` ${data.guesses} of them rest on a name match alone and may be wrong.`}
      </p>
      {groupBy(data.dependents, (item) => item.depth).map(([depth, items]) => (
        <section key={depth} className="card">
          <h2>
            {depthTitle(depth)} <span className="muted">({items.length})</span>
          </h2>
          <ul className="dependents">
            {items.map((item) => (
              <li key={`${item.path}::${item.qualname}`}>
                <code className="location">
                  {item.path}:{item.line}
                </code>
                <span className="symbol">{item.qualname}</span>
                <span
                  className={item.confidence === "name" ? "badge warn" : "badge"}
                  title={CONFIDENCE[item.confidence] ?? item.confidence}
                >
                  {item.confidence}
                </span>
                {depth > 1 && <span className="muted">via {item.via}</span>}
              </li>
            ))}
          </ul>
        </section>
      ))}
    </>
  );
}

/** What would be affected by changing a function or a class. */
export function ImpactPanel({ repo }: { repo: string }) {
  const [symbol, setSymbol] = useState("");
  const [depth, setDepth] = useState(3);
  const [state, run] = useRequest<ImpactResponse>();

  return (
    <>
      <QueryForm
        label="A function, a method or a class"
        placeholder="Client.send"
        value={symbol}
        onChange={setSymbol}
        submitText="Show what depends on it"
        busy={state.status === "loading"}
        examples={EXAMPLES}
        onSubmit={() => run((signal) => api.impact({ repo, symbol, depth }, signal))}
      >
        <label className="inline">
          <span>Follow callers for</span>
          <select value={depth} onChange={(event) => setDepth(Number(event.target.value))}>
            {[1, 2, 3, 4, 5].map((steps) => (
              <option key={steps} value={steps}>
                {steps === 1 ? "1 step" : `${steps} steps`}
              </option>
            ))}
          </select>
        </label>
      </QueryForm>
      <Status state={state} waiting="Following references…">
        {(data) => <Impact data={data} />}
      </Status>
    </>
  );
}
