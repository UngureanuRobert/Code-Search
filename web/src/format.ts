// Small pure functions the components share. They hold no state and touch no
// DOM, which is what makes them easy to test.

import type { Job, Mode, StageTime } from "./api";

/**
 * What to say while a search runs. Searching by name or by keywords uses no
 * model; the other modes do, and the first of them after a start has to load it.
 */
export function waitingText(mode: Mode): string {
  if (mode === "symbol" || mode === "keyword") return "Searching…";
  return "Searching… The first search of this kind after the server starts loads the models, which takes about a minute.";
}

export function formatMs(ms: number): string {
  if (ms < 1) return "<1 ms";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

export function shortSha(sha: string): string {
  return sha.slice(0, 10);
}

/** The calendar date of an ISO timestamp, as written (no time zone arithmetic). */
export function formatDate(iso: string): string {
  return iso.slice(0, 10);
}

export function formatCost(dollars: number): string {
  return dollars < 0.01 ? "under $0.01" : `$${dollars.toFixed(2)}`;
}

/** The stages with one more that finished: a stage that ran again adds to its time. */
export function addStage(stages: readonly StageTime[], finished: StageTime): StageTime[] {
  if (!stages.some((entry) => entry.stage === finished.stage)) return [...stages, finished];
  return stages.map((entry) =>
    entry.stage === finished.stage ? { stage: entry.stage, ms: entry.ms + finished.ms } : entry,
  );
}

export interface StageShare extends StageTime {
  /** Share of the total time, between 0 and 100. */
  percent: number;
}

/** Each stage with its share of the total, for drawing the bar. */
export function stageShares(timings: StageTime[]): StageShare[] {
  const total = timings.reduce((sum, entry) => sum + entry.ms, 0);
  return timings.map((entry) => ({
    ...entry,
    percent: total > 0 ? (100 * entry.ms) / total : 0,
  }));
}

export type AnswerPart =
  | { kind: "text"; text: string }
  | { kind: "code"; text: string }
  | { kind: "strong"; text: string }
  | { kind: "citation"; number: number };

// Fenced code, inline code, **bold**, or a citation marker such as [3]. A
// marker glued to a name or a call, as in `parts[0]`, is an index and not a
// citation; the server applies the same rule when it checks what an answer
// cites. Bold is the one piece of Markdown the model uses besides code: seen
// in a real answer, where the asterisks were shown as they came.
const ANSWER_TOKEN = /```[\s\S]*?```|`[^`\n]*`|\*\*(?<strong>[^*\n]+)\*\*|(?<![\w)])\[(?<cited>\d+)\]/g;

/**
 * Cut an answer into text, code, bold text and citations, so that each
 * citation can be drawn as a link to its source. A number that matches no
 * source stays text.
 */
export function splitAnswer(answer: string, sources: readonly number[]): AnswerPart[] {
  const parts: AnswerPart[] = [];
  const known = new Set(sources);
  let position = 0;
  const text = (upTo: number) => {
    if (upTo > position) parts.push({ kind: "text", text: answer.slice(position, upTo) });
  };
  for (const match of answer.matchAll(ANSWER_TOKEN)) {
    const token = match[0];
    const { strong, cited } = match.groups ?? {};
    if (cited !== undefined && !known.has(Number(cited))) continue;
    text(match.index);
    if (cited !== undefined) {
      parts.push({ kind: "citation", number: Number(cited) });
    } else if (strong !== undefined) {
      parts.push({ kind: "strong", text: strong });
    } else {
      parts.push({ kind: "code", text: token.replace(/^```\w*\n?|```$|^`|`$/g, "") });
    }
    position = match.index + token.length;
  }
  text(answer.length);
  return parts;
}

/** The lines of a chunk paired with their line numbers in the file. */
export function numberedLines(text: string, firstLine: number): Array<[number, string]> {
  const lines = text.replace(/\n$/, "").split("\n");
  return lines.map((line, index) => [firstLine + index, line]);
}

/** Group items by a key, keeping the order in which keys first appear. */
export function groupBy<T, K>(items: readonly T[], key: (item: T) => K): Array<[K, T[]]> {
  const groups = new Map<K, T[]>();
  for (const item of items) {
    const group = groups.get(key(item));
    if (group) group.push(item);
    else groups.set(key(item), [item]);
  }
  return [...groups.entries()];
}

/**
 * A model's name as people write it: `qwen2.5-coder:3b` is Qwen2.5-Coder 3B,
 * `claude-opus-5-5` is Claude Opus 5.5. A name in no known form stays as it is.
 */
export function modelLabel(name: string): string {
  const claude = /^claude-([a-z]+)-(\d+)(?:-(\d+))?(?:-\d{8})?$/i.exec(name);
  if (claude) {
    const [, family = "", major = "", minor] = claude;
    const version = minor === undefined ? major : `${major}.${minor}`;
    return `Claude ${family.charAt(0).toUpperCase()}${family.slice(1)} ${version}`;
  }
  const local = /^([a-z][\w.]*(?:-[\w.]+)*)(?::(\d+(?:\.\d+)?)b)?$/i.exec(name);
  if (local) {
    const [, base = "", size] = local;
    const words = base.split("-").map((word) => word.charAt(0).toUpperCase() + word.slice(1));
    return size === undefined ? words.join("-") : `${words.join("-")} ${size}B`;
  }
  return name;
}

export function isActive(job: Job): boolean {
  return job.state === "queued" || job.state === "running";
}

const JOB_TITLES: Record<Job["kind"], string> = {
  add: "Adding",
  update: "Updating",
  history: "Reading the history of",
  remove: "Removing",
};

/** What a job does, in a few words: "Adding flask". */
export function jobTitle(job: Job): string {
  return `${JOB_TITLES[job.kind]} ${job.repo}`;
}

/** How far along the current stage is, between 0 and 100; null when its size is not known. */
export function jobPercent(job: Job): number | null {
  if (job.total === null || job.total <= 0) return null;
  return Math.min(100, Math.round((100 * job.done) / job.total));
}

/** The stage and how far along it is: "embedding code · 1,200 of 5,000". */
export function jobStage(job: Job): string {
  if (job.state === "queued") return "waiting for the job before it to finish";
  if (!job.stage) return "starting";
  if (job.total !== null && job.total > 0) {
    return `${job.stage} · ${job.done.toLocaleString("en-US")} of ${job.total.toLocaleString("en-US")}`;
  }
  return job.done > 0 ? `${job.stage} · ${job.done.toLocaleString("en-US")}` : job.stage;
}

/** Whether a query reads as a sentence rather than as a name: it has a space in it. */
export function looksLikeASentence(query: string): boolean {
  return /\s/.test(query.trim());
}
