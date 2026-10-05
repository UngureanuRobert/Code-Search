import { useState } from "react";

import { api, type ChangesResponse, type Commit, type Mode } from "../api";
import { formatDate, shortSha, waitingText } from "../format";
import { useRequest } from "../useRequest";
import { QueryForm } from "./QueryForm";
import { Status } from "./Status";
import { Timings } from "./Timings";

const EXAMPLES = ["Client.send", "When was the proxies argument deprecated?", "httpx/_urlparse.py"];
const SHOWN_FILES = 6;
const SHOWN_NAMES = 6;

function CommitCard({ commit }: { commit: Commit }) {
  const hidden = commit.files.length - SHOWN_FILES;
  return (
    <article className="card">
      <header>
        <code className="location">{shortSha(commit.sha)}</code>
        <span className="muted">{formatDate(commit.authored_at)}</span>
        <span className="muted">{commit.author}</span>
        {commit.pr_url && (
          <a href={commit.pr_url} target="_blank" rel="noreferrer">
            pull request #{commit.pr_number}
          </a>
        )}
        <span className="muted score">{commit.score.toFixed(3)}</span>
      </header>
      <p className="subject">{commit.subject}</p>
      <ul className="files">
        {commit.files.slice(0, SHOWN_FILES).map((file) => (
          <li key={file.path}>
            <code className="location">{file.path}</code>
            {file.definitions.slice(0, SHOWN_NAMES).map((name) => (
              <span className="symbol" key={name}>
                {name}
              </span>
            ))}
            {file.definitions.length > SHOWN_NAMES && (
              <span className="muted">+{file.definitions.length - SHOWN_NAMES} more</span>
            )}
          </li>
        ))}
        {hidden > 0 && <li className="muted">and {hidden} more files</li>}
      </ul>
    </article>
  );
}

/** Which commit or pull request made a change; or the history of one definition. */
export function HistoryPanel({ repo, commits }: { repo: string; commits: number }) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<Mode>("rerank");
  const [state, run] = useRequest<ChangesResponse>();

  if (commits === 0) {
    return (
      <p className="notice">
        No history is stored for this repository. Read it with{" "}
        <code>codesearch history &lt;path&gt; --repo {repo}</code>.
      </p>
    );
  }
  return (
    <>
      <QueryForm
        label="A question about a change, or the name of a definition or a file"
        placeholder="When was the proxies argument deprecated?"
        value={query}
        onChange={setQuery}
        mode={mode}
        onModeChange={setMode}
        submitText="Find the change"
        busy={state.status === "loading"}
        examples={EXAMPLES}
        onSubmit={() => run((signal) => api.changes({ repo, query, mode, limit: 10 }, signal))}
      />
      <p className="muted hint">
        A bare name such as <code>Client.send</code> lists the commits that changed that
        definition, newest first. Anything else is searched for among {commits.toLocaleString()}{" "}
        commits.
      </p>
      <Status state={state} waiting={waitingText(mode)}>
        {(data) => (
          <>
            <Timings timings={data.timings} totalMs={data.total_ms} />
            {data.commits.length === 0 && <p className="notice">No commit was found.</p>}
            {data.commits.map((commit) => (
              <CommitCard key={commit.sha} commit={commit} />
            ))}
          </>
        )}
      </Status>
    </>
  );
}
