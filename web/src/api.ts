// The calls the page makes to the server, and the shape of what comes back.
// The types mirror the response models in src/codesearch/api.py.

export type Mode = "symbol" | "keyword" | "semantic" | "hybrid" | "rerank";

export interface StageTime {
  stage: string;
  ms: number;
}

/** Every reply says how long each stage took, in the order the stages ran. */
export interface Timed {
  timings: StageTime[];
  total_ms: number;
}

export interface Repository {
  name: string;
  commit: string;
  files: number;
  chunks: number;
  /** Commits in the stored history; 0 if none was read. */
  commits: number;
  /** An update stopped half way: what is searched is the commit before it. */
  interrupted?: boolean;
}

export interface Info {
  version: string;
  repositories: Repository[];
  /** False when the server has no API key: asking is then switched off. */
  can_answer: boolean;
  answer_model: string;
  /** The model runs on the server's own hardware: free, and slow without a GPU. */
  answer_local: boolean;
  typical_answer_cost_usd: number;
}

export interface CodeHit {
  path: string;
  start_line: number;
  end_line: number;
  kind: string;
  symbol: string | null;
  score: number;
  text: string;
}

export interface SearchResponse extends Timed {
  results: CodeHit[];
  /** Test files were kept out of the candidates for this question. */
  tests_left_out: boolean;
}

export interface Source extends CodeHit {
  number: number;
  cited: boolean;
  /** A step of the chain of calls the question asks about, not a search result. */
  followed: boolean;
}

export interface AskResponse extends Timed {
  answer: string;
  answered: boolean;
  sources: Source[];
  /** Citation numbers the model wrote that match no source. */
  rejected: number[];
  model: string;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
}

export interface Definition {
  path: string;
  qualname: string;
}

export interface Dependent extends Definition {
  depth: number;
  confidence: string;
  via: string;
  line: number;
}

export interface ImpactResponse extends Timed {
  definitions: Definition[];
  dependents: Dependent[];
  guesses: number;
}

export interface ChangedFile {
  path: string;
  definitions: string[];
}

/** An issue or a pull request a commit refers to. */
export interface Issue {
  number: number;
  title: string;
  url: string;
  state: string;
  is_pull_request: boolean;
}

export interface Commit {
  sha: string;
  authored_at: string;
  author: string;
  subject: string;
  pr_number: number | null;
  pr_url: string | null;
  /** The title of its pull request, once the pull requests were downloaded. */
  pr_title?: string | null;
  /** Issues and pull requests it refers to, besides its own pull request. */
  issues?: Issue[];
  /** The commit on GitHub. */
  url?: string | null;
  files: ChangedFile[];
  score: number;
}

export interface ChangesResponse extends Timed {
  commits: Commit[];
}

export type JobKind = "add" | "update" | "history" | "remove";
export type JobState = "queued" | "running" | "done" | "failed";

/** Adding, updating, reading the history of or removing a repository, on the server. */
export interface Job {
  id: string;
  kind: JobKind;
  repo: string;
  state: JobState;
  /** What it is doing now, in a few words: "embedding code". */
  stage: string | null;
  done: number;
  /** How much the stage has to do, when that is known. */
  total: number | null;
  /** Once it is over: what it did, or why it failed. */
  message: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

/** Things to try on one repository, made from its own names and history. */
export interface Examples {
  search: string[];
  ask: string[];
  impact: string[];
  history: string[];
}

/** A failed call, with a message that can be shown as it is. */
export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

async function describe(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (typeof body === "object" && body !== null && "detail" in body) {
      // The server's own errors carry a sentence; validation errors carry a list.
      if (typeof body.detail === "string") return body.detail;
    }
  } catch {
    // Not JSON: fall through to the generic message.
  }
  if (response.status === 422) return "The request was not valid.";
  return `The server answered with an error (HTTP ${response.status}).`;
}

async function request<T>(path: string, init: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    if (isAbort(error)) throw error;
    throw new ApiError("The server cannot be reached. Is `codesearch serve` running?", 0);
  }
  if (!response.ok) throw new ApiError(await describe(response), response.status);
  return (await response.json()) as T;
}

function post<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

interface Query {
  repo: string;
  query: string;
  mode: Mode;
  limit?: number;
}

/** One claim of an answer that is still being written: not checked yet. */
export interface Claim {
  text: string;
  source: number | null;
}

/** What is told while an answer comes together, before the answer itself. */
export interface AskProgress {
  /** A stage finished; a stage that runs again is told again. */
  onStage: (stage: StageTime) => void;
  /** What the model will be given; none of it is marked as cited yet. */
  onSources: (sources: Source[]) => void;
  /** A claim, as soon as the model has written it. */
  onClaim: (claim: Claim) => void;
  /** The claims told so far do not count: the model writes the answer again. */
  onRestart: () => void;
}

interface Question {
  repo: string;
  question: string;
}

/** One server-sent event: `event: <name>` and `data: <json>`. */
function readEvent(block: string): { name: string; data: unknown } | null {
  let name = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) name = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
  }
  // A block of comments only, which the server sends to keep the connection open.
  if (data.length === 0) return null;
  return { name, data: JSON.parse(data.join("\n")) as unknown };
}

/**
 * Ask, and be told how the answer comes along: the stages as they end, the
 * sources, and each claim as the model writes it. Resolves with the finished,
 * checked answer: the same one `/api/ask` gives.
 */
async function askStream(body: Question, progress: AskProgress, signal?: AbortSignal): Promise<AskResponse> {
  let response: Response;
  try {
    response = await fetch("/api/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (isAbort(error)) throw error;
    throw new ApiError("The server cannot be reached. Is `codesearch serve` running?", 0);
  }
  if (!response.ok) throw new ApiError(await describe(response), response.status);
  if (!response.body) throw new ApiError("The server sent no answer.", response.status);

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  for (;;) {
    let chunk: ReadableStreamReadResult<Uint8Array>;
    try {
      chunk = await reader.read();
    } catch (error) {
      if (isAbort(error) || signal?.aborted) throw error;
      throw new ApiError("The connection to the server was lost before the answer was complete.", 0);
    }
    if (chunk.done) break;
    pending += decoder.decode(chunk.value, { stream: true }).replace(/\r\n/g, "\n");
    let end: number;
    while ((end = pending.indexOf("\n\n")) >= 0) {
      const event = readEvent(pending.slice(0, end));
      pending = pending.slice(end + 2);
      if (event === null || signal?.aborted) continue;
      const data = event.data as Record<string, unknown>;
      switch (event.name) {
        case "stage":
          progress.onStage(data as unknown as StageTime);
          break;
        case "sources":
          progress.onSources(data.sources as Source[]);
          break;
        case "claim":
          progress.onClaim(data as unknown as Claim);
          break;
        case "restart":
          progress.onRestart();
          break;
        case "done":
          await reader.cancel();
          return data as unknown as AskResponse;
        case "error": {
          const detail = typeof data.detail === "string" ? data.detail : "Something went wrong.";
          throw new ApiError(detail, typeof data.status === "number" ? data.status : 500);
        }
      }
    }
  }
  throw new ApiError("The connection to the server was lost before the answer was complete.", 0);
}

function repository(name: string, action = ""): string {
  return `/api/repositories/${encodeURIComponent(name)}${action}`;
}

export const api = {
  info: (signal?: AbortSignal) => request<Info>("/api/info", { signal }),
  jobs: (signal?: AbortSignal) => request<{ jobs: Job[] }>("/api/jobs", { signal }).then((body) => body.jobs),
  addRepository: (body: { url: string; name?: string }) =>
    post<Job>("/api/repositories", { url: body.url, name: body.name?.trim() || null }),
  updateRepository: (name: string) => post<Job>(repository(name, "/update"), {}),
  readHistory: (name: string) => post<Job>(repository(name, "/history"), {}),
  removeRepository: (name: string) => request<Job>(repository(name), { method: "DELETE" }),
  examples: (name: string, signal?: AbortSignal) =>
    request<Examples>(repository(name, "/examples"), { signal }),
  search: (body: Query, signal?: AbortSignal) => post<SearchResponse>("/api/search", body, signal),
  ask: (body: Question, signal?: AbortSignal) => post<AskResponse>("/api/ask", body, signal),
  askStream,
  impact: (body: { repo: string; symbol: string; depth: number }, signal?: AbortSignal) =>
    post<ImpactResponse>("/api/impact", body, signal),
  changes: (body: Query, signal?: AbortSignal) =>
    post<ChangesResponse>("/api/changes", body, signal),
};
