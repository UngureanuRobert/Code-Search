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

export interface Commit {
  sha: string;
  authored_at: string;
  author: string;
  subject: string;
  pr_number: number | null;
  pr_url: string | null;
  files: ChangedFile[];
  score: number;
}

export interface ChangesResponse extends Timed {
  commits: Commit[];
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

export const api = {
  info: (signal?: AbortSignal) => request<Info>("/api/info", { signal }),
  search: (body: Query, signal?: AbortSignal) => post<SearchResponse>("/api/search", body, signal),
  ask: (body: { repo: string; question: string }, signal?: AbortSignal) =>
    post<AskResponse>("/api/ask", body, signal),
  impact: (body: { repo: string; symbol: string; depth: number }, signal?: AbortSignal) =>
    post<ImpactResponse>("/api/impact", body, signal),
  changes: (body: Query, signal?: AbortSignal) =>
    post<ChangesResponse>("/api/changes", body, signal),
};
