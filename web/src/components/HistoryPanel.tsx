import { useEffect, useRef, useState } from "react";

import { api, type ChangesResponse, type Commit, type Issue, type Job, type Mode } from "../api";
import { formatDate, isActive, looksLikeASentence, shortSha, waitingText } from "../format";
import { useRequest } from "../useRequest";
import { QueryForm } from "./QueryForm";
import { Status } from "./Status";
import { Timings } from "./Timings";

const SHOWN_FILES = 6;
const SHOWN_NAMES = 6;
// A name lists every commit that changed it, as far as the server gives them. A
// question is ranked, and past the first few the commits have little to do with it.
const LIMIT_FOR_A_NAME = 50;
const LIMIT_FOR_A_QUESTION = 10;

/** GitHub calls a merged pull request "closed" too, so that word says nothing about it. */
function issueLabel(issue: Issue): string {
  if (!issue.is_pull_request) return `issue · ${issue.state}`;
  return issue.state === "closed" ? "pull request" : `pull request · ${issue.state}`;
}

function IssueLine({ issue }: { issue: Issue }) {
  return (
    <li>
      <span className={issue.state === "open" ? "badge open" : "badge"}>{issueLabel(issue)}</span>{" "}
      <a href={issue.url} target="_blank" rel="noreferrer">
        #{issue.number}
      </a>{" "}
      {issue.title}
    </li>
  );
}

function CommitCard({ commit }: { commit: Commit }) {
  const hidden = commit.files.length - SHOWN_FILES;
  const issues = commit.issues ?? [];
  return (
    <article className="card">
      <header>
        {commit.url ? (
          <a className="location" href={commit.url} target="_blank" rel="noreferrer">
            <code className="location">{shortSha(commit.sha)}</code>
          </a>
        ) : (
          <code className="location">{shortSha(commit.sha)}</code>
        )}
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
      {commit.pr_title && <p className="pr-title muted">Pull request: {commit.pr_title}</p>}
      {issues.length > 0 && (
        <ul className="issues" aria-label="Issues and pull requests it refers to">
          {issues.map((issue) => (
            <IssueLine key={issue.number} issue={issue} />
          ))}
        </ul>
      )}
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

/** Every pull request and issue behind the commits found, each once. */
function linkedIssues(commits: Commit[]): Issue[] {
  const found = new Map<number, Issue>();
  for (const commit of commits) {
    if (commit.pr_number !== null && commit.pr_url && !found.has(commit.pr_number)) {
      found.set(commit.pr_number, {
        number: commit.pr_number,
        title: commit.pr_title ?? commit.subject,
        url: commit.pr_url,
        state: "merged",
        is_pull_request: true,
      });
    }
    for (const issue of commit.issues ?? []) {
      if (!found.has(issue.number)) found.set(issue.number, issue);
    }
  }
  return [...found.values()];
}

function Changes({ data }: { data: ChangesResponse }) {
  const linked = linkedIssues(data.commits);
  return (
    <>
      <Timings timings={data.timings} totalMs={data.total_ms} />
      {data.commits.length === 0 && <p className="notice">No commit was found.</p>}
      {linked.length > 0 && (
        <section className="card">
          <h2>
            Pull requests and issues <span className="muted">({linked.length})</span>
          </h2>
          <ul className="issues">
            {linked.map((issue) => (
              <IssueLine key={issue.number} issue={issue} />
            ))}
          </ul>
        </section>
      )}
      {data.commits.length > 0 && (
        <h2>
          Commits <span className="muted">({data.commits.length})</span>
        </h2>
      )}
      {data.commits.map((commit) => (
        <CommitCard key={commit.sha} commit={commit} />
      ))}
    </>
  );
}

interface Props {
  repo: string;
  commits: number;
  /** Whether this tab is the one on screen: the history is read once someone comes here. */
  visible: boolean;
  /** The latest job that reads this repository's history, if any. */
  job: Job | undefined;
  onRead: () => Promise<Job>;
  examples: string[];
}

/**
 * Which commits, pull requests and issues are behind a change.
 *
 * A repository whose history was never read has it read on the first visit,
 * with nothing to do by hand. A search made meanwhile runs once it is there.
 */
export function HistoryPanel({ repo, commits, visible, job, onRead, examples }: Props) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<Mode>("rerank");
  const [state, run] = useRequest<ChangesResponse>();
  const [waiting, setWaiting] = useState<{ query: string; mode: Mode } | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const started = useRef(false);
  const handled = useRef<{ query: string; mode: Mode } | null>(null);
  const missing = commits === 0;
  const reading = job !== undefined && isActive(job);

  useEffect(() => {
    if (!visible || !missing || reading || started.current) return;
    started.current = true;
    onRead().catch((error: unknown) => {
      setProblem(error instanceof Error ? error.message : "Something went wrong.");
    });
  }, [visible, missing, reading, onRead]);

  const search = (text: string, how: Mode) => {
    const limit = looksLikeASentence(text) ? LIMIT_FOR_A_QUESTION : LIMIT_FOR_A_NAME;
    run((signal) => api.changes({ repo, query: text, mode: how, limit }, signal));
  };

  // The search that was waiting for the history, now that it is there.
  useEffect(() => {
    if (missing || waiting === null || handled.current === waiting) return;
    handled.current = waiting;
    const limit = looksLikeASentence(waiting.query) ? LIMIT_FOR_A_QUESTION : LIMIT_FOR_A_NAME;
    run((signal) => api.changes({ repo, query: waiting.query, mode: waiting.mode, limit }, signal));
  }, [missing, waiting, repo, run]);

  const again = () => {
    setProblem(null);
    onRead().catch((error: unknown) => {
      setProblem(error instanceof Error ? error.message : "Something went wrong.");
    });
  };

  return (
    <>
      <QueryForm
        label="What changed? Ask in words, or give the name of a function or a file"
        placeholder="Which change fixed the timeout when a request is retried?"
        value={query}
        onChange={setQuery}
        mode={mode}
        onModeChange={setMode}
        submitText="Find the change"
        busy={state.status === "loading"}
        examples={examples}
        large
        onSubmit={() => {
          if (missing) setWaiting({ query, mode });
          else search(query, mode);
        }}
      />
      {missing && !reading && (job?.state === "failed" || problem) && (
        <p className="notice error" role="alert">
          {problem ?? job?.message ?? "The history could not be read."}{" "}
          <button type="button" className="link" onClick={again}>
            Try again
          </button>
        </p>
      )}
      {missing && reading && (
        <p className="notice" role="status">
          {waiting
            ? `Your search for “${waiting.query}” runs as soon as the history is read.`
            : "Reading the history of this repository. You can type your search now: it runs as soon as this is done."}
        </p>
      )}
      {!missing && (
        <p className="muted hint">
          A bare name such as <code>{examples[0] ?? "Client.send"}</code> lists every commit that
          changed it, newest first. Anything else is searched for among{" "}
          {commits.toLocaleString("en-US")} commits, their pull requests and their issues.
        </p>
      )}
      <Status state={state} waiting={waitingText(mode)}>
        {(data) => <Changes data={data} />}
      </Status>
    </>
  );
}
