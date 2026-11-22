import { useCallback, useEffect, useState } from "react";

import { api, isAbort, type Examples, type Info, type Job } from "./api";
import { AskPanel } from "./components/AskPanel";
import { HistoryPanel } from "./components/HistoryPanel";
import { ImpactPanel } from "./components/ImpactPanel";
import { RepositoryBar } from "./components/Repositories";
import { SearchPanel } from "./components/SearchPanel";
import { useJobs, type Jobs } from "./useJobs";
import type { RequestState } from "./useRequest";

type Tab = "search" | "ask" | "impact" | "history";

const TABS: Array<{ id: Tab; label: string; hint: string }> = [
  { id: "search", label: "Search", hint: "Find code by name or by meaning" },
  { id: "ask", label: "Ask", hint: "An answer that cites file and lines" },
  { id: "impact", label: "Impact", hint: "What depends on a definition" },
  { id: "history", label: "History", hint: "Which commits and pull requests did this" },
];

const NO_EXAMPLES: Examples = { search: [], ask: [], impact: [], history: [] };

/** What the server has indexed. A reload that fails keeps what is on the page. */
function useInfo(): [RequestState<Info>, () => void] {
  const [state, setState] = useState<RequestState<Info>>({ status: "loading" });
  const [asked, setAsked] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    api.info(controller.signal).then(
      (data) => setState({ status: "done", data }),
      (error: unknown) => {
        if (isAbort(error)) return;
        const message = error instanceof Error ? error.message : "Something went wrong.";
        setState((current) => (current.status === "done" ? current : { status: "failed", message }));
      },
    );
    return () => controller.abort();
  }, [asked]);
  const reload = useCallback(() => setAsked((count) => count + 1), []);
  return [state, reload];
}

/** Things to try on a repository; asked again once its code or its history has changed. */
function useExamples(repo: string, version: string): Examples {
  const key = `${repo}@${version}`;
  const [found, setFound] = useState<{ key: string; examples: Examples } | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    api.examples(repo, controller.signal).then(
      (examples) => setFound({ key, examples }),
      () => undefined, // examples are a convenience: without them the page works all the same
    );
    return () => controller.abort();
  }, [repo, key]);
  return found?.key === key ? found.examples : NO_EXAMPLES;
}

interface PanelsProps {
  info: Info;
  repo: Info["repositories"][number];
  jobs: Jobs;
}

function Panels({ info, repo, jobs }: PanelsProps) {
  const [tab, setTab] = useState<Tab>("search");
  const examples = useExamples(repo.name, `${repo.commit}:${repo.commits}`);
  const { start } = jobs;
  const name = repo.name;
  const readHistory = useCallback(() => start(() => api.readHistory(name)), [start, name]);
  const historyJob = jobs.jobs.find((job) => job.repo === name && job.kind !== "remove");

  return (
    <>
      <nav className="tabs" role="tablist" aria-label="What to do">
        {TABS.map((entry) => (
          <button
            key={entry.id}
            type="button"
            role="tab"
            id={`tab-${entry.id}`}
            aria-selected={tab === entry.id}
            aria-controls={`panel-${entry.id}`}
            title={entry.hint}
            onClick={() => setTab(entry.id)}
          >
            {entry.label}
          </button>
        ))}
      </nav>
      {/* Every panel stays mounted, hidden when it is not the current one, so a
          result is still there after a look at another tab. The key makes a
          panel start over when the repository changes. */}
      {TABS.map((entry) => (
        <div
          key={`${repo.name}:${entry.id}`}
          role="tabpanel"
          id={`panel-${entry.id}`}
          aria-labelledby={`tab-${entry.id}`}
          hidden={tab !== entry.id}
        >
          {entry.id === "search" && <SearchPanel repo={repo.name} examples={examples.search} />}
          {entry.id === "ask" && <AskPanel repo={repo.name} info={info} examples={examples.ask} />}
          {entry.id === "impact" && <ImpactPanel repo={repo.name} examples={examples.impact} />}
          {entry.id === "history" && (
            <HistoryPanel
              repo={repo.name}
              commits={repo.commits}
              visible={tab === "history"}
              job={historyJob}
              onRead={readHistory}
              examples={examples.history}
            />
          )}
        </div>
      ))}
    </>
  );
}

export function App() {
  const [info, reload] = useInfo();
  const [chosen, setChosen] = useState<string | null>(null);

  // What a job changed is read again; a repository just added becomes the current one.
  const onJobOver = useCallback(
    (job: Job) => {
      reload();
      if (job.kind === "add" && job.state === "done") setChosen(job.repo);
    },
    [reload],
  );
  const jobs = useJobs(onJobOver);
  const repositories = info.status === "done" ? info.data.repositories : [];
  const repo = repositories.find((candidate) => candidate.name === chosen) ?? repositories[0];

  return (
    <main>
      <header className="masthead">
        <h1>Code Search</h1>
        <p className="muted">
          Search over a git repository that treats code as code: functions and classes, exact
          names and meaning, with <code>file:line</code> for everything it says.
        </p>
      </header>
      {info.status === "loading" && <p className="notice">Loading…</p>}
      {info.status === "failed" && (
        <p className="notice error" role="alert">
          {info.message}
        </p>
      )}
      {info.status === "done" && (
        <RepositoryBar info={info.data} repo={repo} onChoose={setChosen} jobs={jobs} />
      )}
      {info.status === "done" && repo && <Panels info={info.data} repo={repo} jobs={jobs} />}
      {info.status === "done" && <footer className="muted">Code Search {info.data.version}</footer>}
    </main>
  );
}
