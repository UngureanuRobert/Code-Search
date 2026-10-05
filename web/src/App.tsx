import { useEffect, useState } from "react";

import { api, isAbort, type Info, type Repository } from "./api";
import { AskPanel } from "./components/AskPanel";
import { HistoryPanel } from "./components/HistoryPanel";
import { ImpactPanel } from "./components/ImpactPanel";
import { SearchPanel } from "./components/SearchPanel";
import type { RequestState } from "./useRequest";

type Tab = "search" | "ask" | "impact" | "history";

const TABS: Array<{ id: Tab; label: string; hint: string }> = [
  { id: "search", label: "Search", hint: "Find code by name or by meaning" },
  { id: "ask", label: "Ask", hint: "An answer that cites file and lines" },
  { id: "impact", label: "Impact", hint: "What depends on a definition" },
  { id: "history", label: "History", hint: "Which change did this" },
];

/** What the server has indexed. Asked once, when the page opens. */
function useInfo(): RequestState<Info> {
  const [state, setState] = useState<RequestState<Info>>({ status: "loading" });
  useEffect(() => {
    const controller = new AbortController();
    api.info(controller.signal).then(
      (data) => setState({ status: "done", data }),
      (error: unknown) => {
        if (isAbort(error)) return;
        const message = error instanceof Error ? error.message : "Something went wrong.";
        setState({ status: "failed", message });
      },
    );
    return () => controller.abort();
  }, []);
  return state;
}

function RepositoryLine({ repo }: { repo: Repository }) {
  return (
    <span className="muted">
      at <code>{repo.commit.slice(0, 12)}</code> · {repo.files.toLocaleString()} files ·{" "}
      {repo.chunks.toLocaleString()} chunks ·{" "}
      {repo.commits > 0 ? `${repo.commits.toLocaleString()} commits` : "no history stored"}
    </span>
  );
}

function Workspace({ info }: { info: Info }) {
  const [chosen, setChosen] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("search");
  const repo = info.repositories.find((candidate) => candidate.name === chosen) ?? info.repositories[0];

  if (!repo) {
    return (
      <p className="notice">
        Nothing is indexed yet. Index a repository with{" "}
        <code>codesearch index &lt;path&gt; --repo NAME</code>, then reload this page.
      </p>
    );
  }
  return (
    <>
      <div className="repository">
        <label className="inline">
          <span>Repository</span>
          <select value={repo.name} onChange={(event) => setChosen(event.target.value)}>
            {info.repositories.map((candidate) => (
              <option key={candidate.name} value={candidate.name}>
                {candidate.name}
              </option>
            ))}
          </select>
        </label>
        <RepositoryLine repo={repo} />
      </div>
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
          {entry.id === "search" && <SearchPanel repo={repo.name} />}
          {entry.id === "ask" && <AskPanel repo={repo.name} info={info} />}
          {entry.id === "impact" && <ImpactPanel repo={repo.name} />}
          {entry.id === "history" && <HistoryPanel repo={repo.name} commits={repo.commits} />}
        </div>
      ))}
    </>
  );
}

export function App() {
  const info = useInfo();
  return (
    <main>
      <header className="masthead">
        <h1>codesearch</h1>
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
      {info.status === "done" && <Workspace info={info.data} />}
      {info.status === "done" && <footer className="muted">codesearch {info.data.version}</footer>}
    </main>
  );
}
