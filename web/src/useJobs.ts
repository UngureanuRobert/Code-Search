import { useCallback, useEffect, useRef, useState } from "react";

import { api, isAbort, type Job, type JobState } from "./api";
import { isActive } from "./format";

/** How often the jobs are asked about: often while one runs, rarely otherwise. */
export const POLL_BUSY_MS = 1000;
const POLL_IDLE_MS = 15000;
const POLL_RETRY_MS = 5000;

export interface Jobs {
  /**
   * The jobs at work, and those this page saw at work that are over since, the
   * newest first; without the ones put away. Jobs that were over before the
   * page opened are not listed.
   */
  jobs: Job[];
  /** Start a job; rejects with the server's reason if it cannot start. */
  start: (call: () => Promise<Job>) => Promise<Job>;
  /** Put away a job that is over. */
  dismiss: (id: string) => void;
}

/**
 * The jobs on the server, kept up to date.
 *
 * `onOver` is told of every job seen running that has since finished or
 * failed, so that the page can reload what the job changed. Jobs that were
 * already over when the page opened are not told.
 */
export function useJobs(onOver: (job: Job) => void): Jobs {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [dismissed, setDismissed] = useState<ReadonlySet<string>>(new Set());
  const [wake, setWake] = useState(0);
  const seen = useRef(new Map<string, JobState>());
  const told = useRef(onOver);

  useEffect(() => {
    told.current = onOver;
  }, [onOver]);

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = async () => {
      let next = POLL_IDLE_MS;
      try {
        const current = await api.jobs(controller.signal);
        for (const job of current) {
          const before = seen.current.get(job.id);
          if (isActive(job) || before !== undefined) seen.current.set(job.id, job.state);
          if ((before === "queued" || before === "running") && !isActive(job)) told.current(job);
        }
        setJobs(current.filter((job) => seen.current.has(job.id)));
        if (current.some(isActive)) next = POLL_BUSY_MS;
      } catch (error) {
        if (isAbort(error) || controller.signal.aborted) return;
        next = POLL_RETRY_MS;
      }
      if (!controller.signal.aborted) timer = setTimeout(() => void poll(), next);
    };
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [wake]);

  const start = useCallback(async (call: () => Promise<Job>) => {
    const job = await call();
    seen.current.set(job.id, job.state);
    setJobs((current) => [job, ...current.filter((other) => other.id !== job.id)]);
    setWake((count) => count + 1); // ask at once, and often while it runs
    return job;
  }, []);

  const dismiss = useCallback((id: string) => {
    setDismissed((current) => new Set([...current, id]));
  }, []);

  return { jobs: jobs.filter((job) => !dismissed.has(job.id)), start, dismiss };
}
