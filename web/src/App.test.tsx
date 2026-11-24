import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { AskResponse, ChangesResponse, Examples, ImpactResponse, Info, Job, SearchResponse } from "./api";
import { App } from "./App";

const INFO: Info = {
  version: "0.1.0",
  repositories: [
    { name: "httpx", commit: "26d48e0634e6ee9cdc0533996db289ce4b430177", files: 89, chunks: 1512, commits: 1499 },
    { name: "tiny", commit: "a".repeat(40), files: 2, chunks: 3, commits: 0 },
  ],
  can_answer: true,
  answer_model: "claude-test",
  answer_local: false,
  typical_answer_cost_usd: 0.022,
};

const HIT = {
  path: "httpx/_client.py",
  start_line: 900,
  end_line: 902,
  kind: "definition",
  symbol: "Client.send",
  score: 0.912,
  text: "def send(self, request):\n    return self._send(request)\n",
};

const SEARCH: SearchResponse = {
  results: [HIT],
  tests_left_out: false,
  timings: [
    { stage: "keyword search", ms: 10 },
    { stage: "rerank", ms: 7000 },
  ],
  total_ms: 7010,
};

const ANSWER: AskResponse = {
  answer: "**In short:** it hands the request to `_send` [1].",
  answered: true,
  sources: [
    { ...HIT, number: 1, cited: true, followed: false },
    { ...HIT, path: "httpx/_api.py", number: 2, cited: false, followed: false },
  ],
  rejected: [],
  model: "claude-test",
  input_tokens: 5200,
  output_tokens: 240,
  cost_usd: 0.0256,
  timings: [{ stage: "answer", ms: 4000 }],
  total_ms: 4000,
};

const IMPACT: ImpactResponse = {
  definitions: [{ path: "httpx/_client.py", qualname: "Client.send" }],
  dependents: [
    { path: "httpx/_client.py", qualname: "Client.request", depth: 1, confidence: "self", via: "Client.send", line: 825 },
    { path: "httpx/_api.py", qualname: "request", depth: 2, confidence: "name", via: "Client.request", line: 109 },
  ],
  guesses: 1,
  timings: [{ stage: "load graph", ms: 20 }],
  total_ms: 20,
};

const CHANGES: ChangesResponse = {
  commits: [
    {
      sha: "f8981f3d12" + "0".repeat(30),
      authored_at: "2023-12-11T09:00:00Z",
      author: "Tom Christie",
      subject: "Add the 'proxy' parameter and deprecate 'proxies'. (#2879)",
      pr_number: 2879,
      pr_url: "https://github.com/encode/httpx/pull/2879",
      files: [{ path: "httpx/_client.py", definitions: ["Client.__init__"] }],
      score: 0.8,
    },
  ],
  timings: [{ stage: "symbol search", ms: 4 }],
  total_ms: 4,
};

const EXAMPLES: Examples = {
  search: ["AsyncClient", "get environment proxies"],
  ask: ["How does Client.get end up calling HTTPTransport.handle_request?"],
  impact: ["Client.send"],
  history: ["Client.send", "httpx/_client.py"],
};

function job(fields: Partial<Job> & Pick<Job, "kind" | "repo">): Job {
  return {
    id: `${fields.kind}-${fields.repo}`,
    state: "queued",
    stage: null,
    done: 0,
    total: null,
    message: null,
    created_at: "2026-11-18T10:00:00Z",
    started_at: null,
    finished_at: null,
    ...fields,
  };
}

/** What every page asks for by itself, whatever a test is about. */
function background(path: string, jobs: Job[] = []): Response | null {
  if (path === "/api/jobs") return new Response(JSON.stringify({ jobs }));
  if (path.endsWith("/examples")) return new Response(JSON.stringify(EXAMPLES));
  return null;
}

/** Server-sent events, as the server writes them. */
function sse(...events: Array<[string, unknown]>): string {
  return events.map(([name, data]) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`).join("");
}

/**
 * A server made of canned replies; remembers what it was sent. A streamed
 * answer is given as its last event, unless the reply is the events themselves.
 */
function serve(
  replies: Record<string, unknown>,
  info: Info | number = INFO,
  live: { jobs: Job[]; info?: Info } = { jobs: [] },
) {
  const sent: Array<{ path: string; body: unknown }> = [];
  vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
    if (path === "/api/info") {
      if (typeof info === "number") return new Response("{}", { status: info });
      return new Response(JSON.stringify(live.info ?? info));
    }
    const asked = background(path, live.jobs);
    if (asked) return asked;
    sent.push({ path, body: init?.body ? JSON.parse(String(init.body)) : undefined });
    const reply = replies[path];
    if (reply === undefined) return new Response(JSON.stringify({ detail: "no such thing" }), { status: 404 });
    if (typeof reply === "object" && reply !== null && "refused" in reply) {
      return new Response(JSON.stringify({ detail: reply.refused }), { status: 400 });
    }
    if (path === "/api/ask/stream") {
      const events = typeof reply === "string" ? reply : sse(["done", reply]);
      return new Response(events, { headers: { "Content-Type": "text/event-stream" } });
    }
    return new Response(JSON.stringify(reply));
  });
  return sent;
}

async function open(tab: string) {
  const user = userEvent.setup();
  await user.click(await screen.findByRole("tab", { name: tab }));
  return { user, panel: screen.getByRole("tabpanel", { name: tab }) };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("the page", () => {
  it("shows what is indexed", async () => {
    serve({});
    render(<App />);

    expect(await screen.findByRole("combobox", { name: "Repository" })).toHaveProperty("value", "httpx");
    expect(screen.getByText(/89 files · 1,512 chunks · 1,499 commits/)).toBeTruthy();
  });

  it("searches and shows each result with its location, its code and the time per stage", async () => {
    const sent = serve({ "/api/search": SEARCH });
    render(<App />);
    const { user, panel } = await open("Search");

    await user.type(within(panel).getByRole("textbox"), "how is a request sent");
    await user.click(within(panel).getByRole("button", { name: "Search" }));

    expect(await within(panel).findByText("httpx/_client.py:900-902")).toBeTruthy();
    expect(sent).toEqual([
      { path: "/api/search", body: { repo: "httpx", query: "how is a request sent", mode: "rerank", limit: 10 } },
    ]);
    expect(within(panel).getByText("Client.send")).toBeTruthy();
    expect(within(panel).getByText("def send(self, request):")).toBeTruthy();
    expect(within(panel).getByText("900")).toBeTruthy(); // the line number in the file
    const timings = within(panel).getByRole("region", { name: "Time per stage" });
    expect(within(timings).getAllByText("7.0 s")).toHaveLength(2); // the total, and the reranker
    expect(within(timings).getByText("10 ms")).toBeTruthy();
  });

  it("says so when test files were left out of a search", async () => {
    serve({ "/api/search": { ...SEARCH, tests_left_out: true } });
    render(<App />);
    const { user, panel } = await open("Search");

    await user.type(within(panel).getByRole("textbox"), "how is a request sent");
    await user.click(within(panel).getByRole("button", { name: "Search" }));

    expect(await within(panel).findByText(/Test files were left out/)).toBeTruthy();
  });

  it("fills the field from an example and can search by name", async () => {
    const sent = serve({ "/api/search": SEARCH });
    render(<App />);
    const { user, panel } = await open("Search");

    await user.click(await within(panel).findByRole("button", { name: "AsyncClient" }));
    await user.selectOptions(within(panel).getByRole("combobox", { name: "Mode" }), "symbol");
    await user.click(within(panel).getByRole("button", { name: "Search" }));

    await within(panel).findByText("httpx/_client.py:900-902");
    expect(sent[0]?.body).toEqual({ repo: "httpx", query: "AsyncClient", mode: "symbol", limit: 10 });
    expect(within(panel).queryByText(/Test files were left out/)).toBeNull();
  });

  it("shows the server's message when a search fails", async () => {
    serve({});
    render(<App />);
    const { user, panel } = await open("Search");

    await user.type(within(panel).getByRole("textbox"), "anything");
    await user.click(within(panel).getByRole("button", { name: "Search" }));

    expect((await within(panel).findByRole("alert")).textContent).toBe("no such thing");
  });

  it("states the cost before asking and links each citation to its source", async () => {
    const sent = serve({ "/api/ask/stream": ANSWER });
    render(<App />);
    const { user, panel } = await open("Ask");

    expect(within(panel).getByText(/about \$0\.02 per question/)).toBeTruthy();
    await user.type(within(panel).getByRole("textbox"), "How is a request sent?");
    await user.click(within(panel).getByRole("button", { name: "Ask (about $0.02)" }));

    const citation = await within(panel).findByRole("link", { name: "[1]" });
    expect(citation.getAttribute("href")).toBe("#source-1");
    expect(sent).toEqual([{ path: "/api/ask/stream", body: { repo: "httpx", question: "How is a request sent?" } }]);
    expect(within(panel).getByText("In short:").tagName).toBe("STRONG"); // not shown as **In short:**
    expect(within(panel).getByText("_send").tagName).toBe("CODE");
    expect(within(panel).getByText("[1] cited")).toBeTruthy();
    expect(within(panel).getByText("[2]")).toBeTruthy();
    expect(within(panel).queryByText(/calls lead between/)).toBeNull();
    expect(within(panel).getByText(/this answer cost \$0\.03/)).toBeTruthy();
    expect(panel.querySelector("#source-1")).not.toBeNull();
  });

  it("marks the sources that are the chain of calls a question asks about", async () => {
    const chain = [
      { ...HIT, number: 1, cited: true, followed: true },
      { ...HIT, path: "httpx/_api.py", number: 2, cited: false, followed: true },
      { ...HIT, path: "httpx/_models.py", number: 3, cited: false, followed: false },
    ];
    serve({ "/api/ask/stream": { ...ANSWER, sources: chain } });
    render(<App />);
    const { user, panel } = await open("Ask");

    await user.type(within(panel).getByRole("textbox"), "How does `get` end up calling `send`?");
    await user.click(within(panel).getByRole("button", { name: "Ask (about $0.02)" }));

    expect(await within(panel).findByText("[1] cited, on the call path")).toBeTruthy();
    expect(within(panel).getByText("[2] on the call path")).toBeTruthy();
    expect(within(panel).getByText("[3]")).toBeTruthy();
    expect(within(panel).getByText(/come from the call graph/)).toBeTruthy();
  });

  it("says that a local model is free and slow, and asks without quoting a price", async () => {
    const local = { ...INFO, answer_model: "qwen2.5-coder:3b", answer_local: true, typical_answer_cost_usd: 0 };
    serve({ "/api/ask/stream": { ...ANSWER, model: "qwen2.5-coder:3b", cost_usd: 0 } }, local);
    render(<App />);
    const { user, panel } = await open("Ask");

    expect(within(panel).getByText("Qwen2.5-Coder 3B")).toBeTruthy();
    expect(within(panel).getByText(/running locally: free and\s+private/)).toBeTruthy();
    expect(within(panel).queryByText(/paid Anthropic API/)).toBeNull();
    await user.type(within(panel).getByRole("textbox"), "How is a request sent?");
    await user.click(within(panel).getByRole("button", { name: "Ask (free)" }));

    expect(await within(panel).findByText("[1] cited")).toBeTruthy();
    expect(within(panel).getByText(/this answer was free/)).toBeTruthy();
    expect(within(panel).queryByText(/this answer cost/)).toBeNull();
  });

  it("shows the answer as it is written, then the checked answer", async () => {
    const encoder = new TextEncoder();
    let finish = () => {};
    vi.stubGlobal("fetch", async (path: string) => {
      if (path === "/api/info") return new Response(JSON.stringify(INFO));
      const asked = background(path);
      if (asked) return asked;
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          const unchecked = ANSWER.sources.map((source) => ({ ...source, cited: false }));
          controller.enqueue(
            encoder.encode(
              sse(
                ["stage", { stage: "rerank", ms: 7000 }],
                ["sources", { sources: unchecked }],
                ["claim", { text: "A first try [1].", source: 1 }],
                ["restart", {}],
                ["claim", { text: "It hands the request to `_send` [1].", source: 1 }],
              ),
            ),
          );
          finish = () => {
            controller.enqueue(encoder.encode(sse(["done", ANSWER])));
            controller.close();
          };
        },
      });
      return new Response(body, { headers: { "Content-Type": "text/event-stream" } });
    });
    render(<App />);
    const { user, panel } = await open("Ask");

    await user.type(within(panel).getByRole("textbox"), "How is a request sent?");
    await user.click(within(panel).getByRole("button", { name: "Ask (about $0.02)" }));

    const soFar = await within(panel).findByRole("region", { name: "The answer so far" });
    expect(soFar.textContent).toContain("It hands the request to _send");
    expect(soFar.textContent).not.toContain("A first try"); // the model started over
    expect(within(soFar).getByRole("link", { name: "[1]" }).getAttribute("href")).toBe("#source-1");
    expect(within(panel).getByRole("button", { name: "Working…" })).toBeTruthy();
    const timings = within(panel).getByRole("region", { name: "Time per stage" });
    expect(within(timings).getByText(/rerank/)).toBeTruthy();
    expect(within(panel).getByText("[2]")).toBeTruthy(); // the sources, before the answer is done

    finish();

    expect(await within(panel).findByText("[1] cited")).toBeTruthy();
    expect(within(panel).queryByRole("region", { name: "The answer so far" })).toBeNull();
    expect(within(panel).getByText(/this answer cost \$0\.03/)).toBeTruthy();
  });

  it("shows why an answer stopped half way", async () => {
    serve({
      "/api/ask/stream": sse(
        ["stage", { stage: "rerank", ms: 10 }],
        ["error", { detail: "the Anthropic API returned an error (HTTP 529)", status: 502 }],
      ),
    });
    render(<App />);
    const { user, panel } = await open("Ask");

    await user.type(within(panel).getByRole("textbox"), "How is a request sent?");
    await user.click(within(panel).getByRole("button", { name: "Ask (about $0.02)" }));

    expect((await within(panel).findByRole("alert")).textContent).toBe(
      "the Anthropic API returned an error (HTTP 529)",
    );
  });

  it("switches asking off when the server has no API key", async () => {
    serve({}, { ...INFO, can_answer: false });
    render(<App />);
    const { panel } = await open("Ask");

    expect(within(panel).getByText(/Asking is switched off/)).toBeTruthy();
    expect(within(panel).getByRole("textbox")).toHaveProperty("disabled", true);
    expect(within(panel).getByRole("button", { name: /^Ask/ })).toHaveProperty("disabled", true);
  });

  it("groups dependents by distance and flags the guesses", async () => {
    const sent = serve({ "/api/impact": IMPACT });
    render(<App />);
    const { user, panel } = await open("Impact");

    await user.type(within(panel).getByRole("textbox"), "Client.send");
    await user.click(within(panel).getByRole("button", { name: "Show what depends on it" }));

    expect(await within(panel).findByText("Uses it directly")).toBeTruthy();
    expect(sent[0]?.body).toEqual({ repo: "httpx", symbol: "Client.send", depth: 3 });
    expect(within(panel).getByText("Uses something that uses it")).toBeTruthy();
    expect(within(panel).getByText("via Client.request")).toBeTruthy();
    expect(within(panel).getByText(/1 of them rest on a name match alone/)).toBeTruthy();
  });

  it("lists commits with their pull request and what they changed", async () => {
    const sent = serve({ "/api/changes": CHANGES });
    render(<App />);
    const { user, panel } = await open("History");

    await user.type(within(panel).getByRole("textbox"), "When was proxies deprecated?");
    await user.click(within(panel).getByRole("button", { name: "Find the change" }));

    const link = await within(panel).findByRole("link", { name: "pull request #2879" });
    expect(link.getAttribute("href")).toBe("https://github.com/encode/httpx/pull/2879");
    expect(sent[0]?.path).toBe("/api/changes");
    expect(within(panel).getByText("f8981f3d12")).toBeTruthy();
    expect(within(panel).getByText("2023-12-11")).toBeTruthy();
    expect(within(panel).getByText("Client.__init__")).toBeTruthy();
  });

  it("keeps a result when another tab is looked at, and starts over for another repository", async () => {
    serve({ "/api/search": SEARCH });
    render(<App />);
    const { user, panel } = await open("Search");
    await user.type(within(panel).getByRole("textbox"), "send");
    await user.click(within(panel).getByRole("button", { name: "Search" }));
    await within(panel).findByText("httpx/_client.py:900-902");

    await user.click(screen.getByRole("tab", { name: "Impact" }));
    await user.click(screen.getByRole("tab", { name: "Search" }));
    expect(within(screen.getByRole("tabpanel", { name: "Search" })).getByText("httpx/_client.py:900-902")).toBeTruthy();

    await user.selectOptions(screen.getByRole("combobox", { name: "Repository" }), "tiny");
    const fresh = screen.getByRole("tabpanel", { name: "Search" });
    expect(within(fresh).queryByText("httpx/_client.py:900-902")).toBeNull();
    expect(within(fresh).getByRole("textbox")).toHaveProperty("value", "");
  });

  it("reads the history by itself the first time, and runs the search made meanwhile", async () => {
    const reading = job({ kind: "history", repo: "tiny", state: "running", stage: "reading commits", done: 2, total: 8 });
    const live: { jobs: Job[]; info?: Info } = { jobs: [] };
    const sent = serve({ "/api/repositories/tiny/history": reading, "/api/changes": CHANGES }, INFO, live);
    render(<App />);
    const user = userEvent.setup();
    await user.selectOptions(await screen.findByRole("combobox", { name: "Repository" }), "tiny");
    expect(sent).toEqual([]); // nothing is read until someone opens the tab
    live.jobs = [reading];

    await user.click(screen.getByRole("tab", { name: "History" }));
    const panel = screen.getByRole("tabpanel", { name: "History" });
    expect((await screen.findByRole("region", { name: "Reading the history of tiny" })).textContent).toContain(
      "reading commits · 2 of 8",
    );
    expect(sent).toEqual([{ path: "/api/repositories/tiny/history", body: {} }]);

    await user.type(within(panel).getByRole("textbox"), "which change fixed it");
    await user.click(within(panel).getByRole("button", { name: "Find the change" }));
    expect(await within(panel).findByText(/runs as soon as the history is read/)).toBeTruthy();
    expect(sent.some((call) => call.path === "/api/changes")).toBe(false);

    live.jobs = [{ ...reading, state: "done", message: "History: 8 commits." }];
    live.info = {
      ...INFO,
      repositories: INFO.repositories.map((repo) => (repo.name === "tiny" ? { ...repo, commits: 8 } : repo)),
    };

    await within(panel).findByRole("link", { name: "pull request #2879" }, { timeout: 4000 });
    expect(sent.find((call) => call.path === "/api/changes")?.body).toEqual({
      repo: "tiny",
      query: "which change fixed it",
      mode: "rerank",
      limit: 10,
    });
  });

  it("says why the history could not be read, and can try again", async () => {
    const sent = serve({ "/api/repositories/tiny/history": { refused: "The clone of tiny is gone." } });
    render(<App />);
    const user = userEvent.setup();
    await user.selectOptions(await screen.findByRole("combobox", { name: "Repository" }), "tiny");
    await user.click(screen.getByRole("tab", { name: "History" }));
    const panel = screen.getByRole("tabpanel", { name: "History" });

    expect((await within(panel).findByRole("alert")).textContent).toContain("The clone of tiny is gone.");
    await user.click(within(panel).getByRole("button", { name: "Try again" }));

    await vi.waitFor(() => expect(sent).toHaveLength(2));
  });

  it("shows a commit with its pull request, the issues it names and a link to it", async () => {
    const [commit] = CHANGES.commits;
    const rich = {
      ...commit!,
      pr_title: "Add the proxy parameter",
      url: "https://github.com/encode/httpx/commit/f8981f3d12",
      issues: [
        { number: 2800, title: "proxies is confusing", url: "https://github.com/encode/httpx/issues/2800", state: "closed", is_pull_request: false },
      ],
    };
    const sent = serve({ "/api/changes": { ...CHANGES, commits: [rich] } });
    render(<App />);
    const { user, panel } = await open("History");

    await user.type(within(panel).getByRole("textbox"), "Client.send");
    await user.click(within(panel).getByRole("button", { name: "Find the change" }));

    expect(await within(panel).findByText("Pull request: Add the proxy parameter")).toBeTruthy();
    expect(within(panel).getByRole("heading", { name: /Pull requests and issues/ }).textContent).toContain("(2)");
    expect(within(panel).getAllByRole("link", { name: "#2800" })[0]?.getAttribute("href")).toBe(
      "https://github.com/encode/httpx/issues/2800",
    );
    expect(within(panel).getByRole("link", { name: "f8981f3d12" }).getAttribute("href")).toBe(rich.url);
    expect((sent[0]?.body as { limit: number }).limit).toBe(50); // a name lists all it can
  });

  it("names the search modes in plain words and says what each one does", async () => {
    serve({});
    render(<App />);
    const { user, panel } = await open("Search");
    const mode = within(panel).getByRole("combobox", { name: "Mode" });

    expect(within(mode).getAllByRole("option").map((option) => option.textContent)).toEqual([
      "Smart (recommended)",
      "Fast",
      "By meaning",
      "By keywords",
      "By exact name",
    ]);
    expect(within(panel).getByText(/then rereads the best results/)).toBeTruthy();
    await user.selectOptions(mode, "symbol");
    expect(within(panel).getByText(/by its name, such as Client\.send/)).toBeTruthy();
  });

  it("offers Smart when a sentence was searched for as an exact name", async () => {
    const sent = serve({ "/api/search": { ...SEARCH, results: [] } });
    render(<App />);
    const { user, panel } = await open("Search");

    await user.selectOptions(within(panel).getByRole("combobox", { name: "Mode" }), "symbol");
    await user.type(within(panel).getByRole("textbox"), "how are redirects followed");
    await user.click(within(panel).getByRole("button", { name: "Search" }));
    await user.click(await within(panel).findByRole("button", { name: "Search it with Smart" }));

    await vi.waitFor(() => expect(sent).toHaveLength(2));
    expect(sent[1]?.body).toEqual({ repo: "httpx", query: "how are redirects followed", mode: "rerank", limit: 10 });
    expect(within(panel).getByRole("combobox", { name: "Mode" })).toHaveProperty("value", "rerank");
  });

  it("adds a repository from the page, shows how it goes and opens it when ready", async () => {
    const adding = job({ kind: "add", repo: "flask", state: "running", stage: "embedding code", done: 64, total: 128 });
    const live: { jobs: Job[]; info?: Info } = { jobs: [] };
    const sent = serve({ "/api/repositories": adding }, INFO, live);
    render(<App />);
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Add a repository" }));
    const form = screen.getByRole("form", { name: "Add a repository" });
    live.jobs = [adding];

    await user.type(within(form).getByRole("textbox", { name: "Its address" }), "https://github.com/pallets/flask");
    await user.click(within(form).getByRole("button", { name: "Add" }));

    const card = await screen.findByRole("region", { name: "Adding flask" });
    expect(card.textContent).toContain("embedding code · 64 of 128");
    expect(within(card).getByRole("progressbar")).toBeTruthy();
    expect(sent).toEqual([
      { path: "/api/repositories", body: { url: "https://github.com/pallets/flask", name: null } },
    ]);

    live.jobs = [{ ...adding, state: "done", message: "Indexed 83 files." }];
    live.info = {
      ...INFO,
      repositories: [...INFO.repositories, { name: "flask", commit: "c".repeat(40), files: 83, chunks: 900, commits: 5000 }],
    };

    await vi.waitFor(
      () => expect(screen.getByRole("combobox", { name: "Repository" })).toHaveProperty("value", "flask"),
      { timeout: 4000 },
    );
    expect(screen.getByRole("region", { name: "Adding flask" }).textContent).toContain("Indexed 83 files.");
    await user.click(screen.getByRole("button", { name: "Dismiss" }));
    expect(screen.queryByRole("region", { name: "Adding flask" })).toBeNull();
  });

  it("says why a repository cannot be added and keeps what was typed", async () => {
    serve({ "/api/repositories": { refused: "Only https addresses can be added." } });
    render(<App />);
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Add a repository" }));
    const form = screen.getByRole("form", { name: "Add a repository" });

    await user.type(within(form).getByRole("textbox", { name: "Its address" }), "git@github.com:a/b.git");
    await user.click(within(form).getByRole("button", { name: "Add" }));

    expect((await within(form).findByRole("alert")).textContent).toBe("Only https addresses can be added.");
    expect(within(form).getByRole("textbox", { name: "Its address" })).toHaveProperty("value", "git@github.com:a/b.git");
  });

  it("asks before removing a repository", async () => {
    const removing = job({ kind: "remove", repo: "httpx", state: "running" });
    const live: { jobs: Job[] } = { jobs: [] };
    const sent = serve({ "/api/repositories/httpx": removing }, INFO, live);
    render(<App />);
    const user = userEvent.setup();

    await user.click(await screen.findByRole("button", { name: "Remove" }));
    expect(sent).toEqual([]);
    await user.click(screen.getByRole("button", { name: "Keep it" }));
    expect(sent).toEqual([]);

    await user.click(screen.getByRole("button", { name: "Remove" }));
    live.jobs = [removing];
    await user.click(screen.getByRole("button", { name: "Yes, remove it" }));

    expect(await screen.findByRole("region", { name: "Removing httpx" })).toBeTruthy();
    expect(sent).toEqual([{ path: "/api/repositories/httpx", body: undefined }]);
  });

  it("updates a repository, and allows nothing else on it while that runs", async () => {
    const updating = job({ kind: "update", repo: "httpx", state: "running", stage: "downloading new commits" });
    const live: { jobs: Job[] } = { jobs: [] };
    const sent = serve({ "/api/repositories/httpx/update": updating }, INFO, live);
    render(<App />);
    const user = userEvent.setup();
    live.jobs = [updating];

    await user.click(await screen.findByRole("button", { name: "Update" }));

    expect(await screen.findByRole("region", { name: "Updating httpx" })).toBeTruthy();
    expect(sent).toEqual([{ path: "/api/repositories/httpx/update", body: {} }]);
    expect(screen.getByRole("button", { name: "Update" })).toHaveProperty("disabled", true);
    expect(screen.getByRole("button", { name: "Remove" })).toHaveProperty("disabled", true);
  });

  it("says so when the server restarts in the middle of a job", async () => {
    const updating = job({ kind: "update", repo: "httpx", state: "running", stage: "embedding code", done: 1, total: 9 });
    const live: { jobs: Job[] } = { jobs: [] };
    serve({ "/api/repositories/httpx/update": updating }, INFO, live);
    render(<App />);
    const user = userEvent.setup();
    live.jobs = [updating];
    await user.click(await screen.findByRole("button", { name: "Update" }));
    await screen.findByRole("region", { name: "Updating httpx" });

    live.jobs = []; // a server that started again remembers no job

    await vi.waitFor(
      () =>
        expect(screen.getByRole("region", { name: "Updating httpx" }).textContent).toContain(
          "The server was restarted",
        ),
      { timeout: 4000 },
    );
    expect(screen.getByRole("button", { name: "Update" })).toHaveProperty("disabled", false);
  });

  it("offers to add a repository when nothing is indexed", async () => {
    serve({}, { ...INFO, repositories: [] });
    render(<App />);

    expect(await screen.findByText(/Nothing is indexed yet/)).toBeTruthy();
    expect(screen.getByRole("form", { name: "Add a repository" })).toBeTruthy();
    expect(screen.queryByRole("tab", { name: "Search" })).toBeNull();
  });

  it("shows an error when the server cannot say what is indexed", async () => {
    serve({}, 500);
    render(<App />);

    expect((await screen.findByRole("alert")).textContent).toBe(
      "The server answered with an error (HTTP 500).",
    );
  });
});
