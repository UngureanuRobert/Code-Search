import { useState, type FormEvent } from "react";

import { api, type Info, type Job, type Repository } from "../api";
import { isActive, jobPercent, jobStage, jobTitle } from "../format";
import type { Jobs } from "../useJobs";

/** A job and how far along it is: a bar while it runs, what it did once it is over. */
export function JobCard({ job, onDismiss }: { job: Job; onDismiss?: () => void }) {
  const running = isActive(job);
  const percent = jobPercent(job);
  return (
    <section className={`job ${job.state}`} aria-label={jobTitle(job)}>
      <header>
        <strong>{jobTitle(job)}</strong>
        <span className="muted">
          {job.state === "queued" && "waiting"}
          {job.state === "running" && (percent === null ? "working…" : `${percent}%`)}
          {job.state === "done" && "done"}
          {job.state === "failed" && "failed"}
        </span>
        {!running && onDismiss && (
          <button type="button" className="link dismiss" onClick={onDismiss}>
            Dismiss
          </button>
        )}
      </header>
      {running && (
        <progress
          max={100}
          value={percent ?? undefined}
          aria-label={`${jobTitle(job)}: ${jobStage(job)}`}
        />
      )}
      <p className={job.state === "failed" ? "job-text error" : "job-text muted"}>
        {running ? jobStage(job) : job.message}
      </p>
    </section>
  );
}

/** Add a repository by its address: it is cloned, indexed and its history read. */
function AddForm({ jobs, onCancel }: { jobs: Jobs; onCancel?: () => void }) {
  const [url, setUrl] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!url.trim() || busy) return;
    setBusy(true);
    setProblem(null);
    try {
      await jobs.start(() => api.addRepository({ url: url.trim(), name }));
      setUrl("");
      setName("");
      onCancel?.();
    } catch (error) {
      setProblem(error instanceof Error ? error.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <form className="add-repository card" onSubmit={(event) => void submit(event)} aria-label="Add a repository">
      <h2>Add a repository</h2>
      <div className="add-fields">
        <label className="grow">
          <span>Its address</span>
          <input
            type="text"
            inputMode="url"
            value={url}
            placeholder="https://github.com/pallets/flask"
            maxLength={500}
            onChange={(event) => setUrl(event.target.value)}
          />
        </label>
        <label>
          <span>Name (optional)</span>
          <input
            type="text"
            value={name}
            placeholder="flask"
            maxLength={100}
            onChange={(event) => setName(event.target.value)}
          />
        </label>
      </div>
      <p className="muted hint">
        It is cloned on the server, its code indexed and its history read: commits, and the issues
        and pull requests on GitHub. A large repository takes a while; the others can be searched
        meanwhile.
      </p>
      {problem && (
        <p className="notice error" role="alert">
          {problem}
        </p>
      )}
      <div className="query-row">
        {onCancel && (
          <button type="button" className="link" onClick={onCancel}>
            Cancel
          </button>
        )}
        <button type="submit" disabled={busy || !url.trim()}>
          {busy ? "Starting…" : "Add"}
        </button>
      </div>
    </form>
  );
}

function RepositoryLine({ repo }: { repo: Repository }) {
  return (
    <span className="muted">
      at <code>{repo.commit.slice(0, 12)}</code> · {repo.files.toLocaleString("en-US")} files ·{" "}
      {repo.chunks.toLocaleString("en-US")} chunks ·{" "}
      {repo.commits > 0 ? `${repo.commits.toLocaleString("en-US")} commits` : "no history read yet"}
      {repo.interrupted && " · an update stopped half way: Update finishes it"}
    </span>
  );
}

interface BarProps {
  info: Info;
  repo: Repository | undefined;
  onChoose: (name: string) => void;
  jobs: Jobs;
}

/** Which repository is searched, what can be done to it, and the jobs at work. */
export function RepositoryBar({ info, repo, onChoose, jobs }: BarProps) {
  const [adding, setAdding] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const busy = repo !== undefined && jobs.jobs.some((job) => job.repo === repo.name && isActive(job));

  const act = async (call: () => Promise<Job>) => {
    setProblem(null);
    setRemoving(false);
    try {
      await jobs.start(call);
    } catch (error) {
      setProblem(error instanceof Error ? error.message : "Something went wrong.");
    }
  };

  return (
    <>
      {repo ? (
        <div className="repository">
          <label className="inline">
            <span>Repository</span>
            <select
              value={repo.name}
              onChange={(event) => {
                setRemoving(false);
                onChoose(event.target.value);
              }}
            >
              {info.repositories.map((candidate) => (
                <option key={candidate.name} value={candidate.name}>
                  {candidate.name}
                </option>
              ))}
            </select>
          </label>
          <RepositoryLine repo={repo} />
          <span className="actions">
            <button
              type="button"
              disabled={busy}
              title="Fetch what is new, then index the code and read the history again"
              onClick={() => void act(() => api.updateRepository(repo.name))}
            >
              Update
            </button>
            {removing ? (
              <span className="confirm" role="group" aria-label="Confirm the removal">
                <span>Remove {repo.name}, its index and its history?</span>
                <button type="button" className="danger" onClick={() => void act(() => api.removeRepository(repo.name))}>
                  Yes, remove it
                </button>
                <button type="button" className="link" onClick={() => setRemoving(false)}>
                  Keep it
                </button>
              </span>
            ) : (
              <button type="button" disabled={busy} onClick={() => setRemoving(true)}>
                Remove
              </button>
            )}
            {!adding && (
              <button type="button" className="primary" onClick={() => setAdding(true)}>
                Add a repository
              </button>
            )}
          </span>
        </div>
      ) : (
        <p className="notice">
          Nothing is indexed yet. Add a repository by its address and it will be ready to search
          here once it is indexed.
        </p>
      )}
      {problem && (
        <p className="notice error" role="alert">
          {problem}
        </p>
      )}
      {(adding || !repo) && <AddForm jobs={jobs} onCancel={repo ? () => setAdding(false) : undefined} />}
      {jobs.jobs.length > 0 && (
        <div className="jobs" aria-live="polite">
          {jobs.jobs.map((job) => (
            <JobCard key={job.id} job={job} onDismiss={() => jobs.dismiss(job.id)} />
          ))}
        </div>
      )}
    </>
  );
}
