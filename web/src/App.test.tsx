import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { AskResponse, ChangesResponse, ImpactResponse, Info, SearchResponse } from "./api";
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

/** Server-sent events, as the server writes them. */
function sse(...events: Array<[string, unknown]>): string {
  return events.map(([name, data]) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`).join("");
}

/**
 * A server made of canned replies; remembers what it was sent. A streamed
 * answer is given as its last event, unless the reply is the events themselves.
 */
function serve(replies: Record<string, unknown>, info: Info | number = INFO) {
  const sent: Array<{ path: string; body: unknown }> = [];
  vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
    if (path === "/api/info") {
      if (typeof info === "number") return new Response("{}", { status: info });
      return new Response(JSON.stringify(info));
    }
    sent.push({ path, body: JSON.parse(String(init?.body)) });
    const reply = replies[path];
    if (reply === undefined) return new Response(JSON.stringify({ detail: "no such thing" }), { status: 404 });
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

    await user.click(within(panel).getByRole("button", { name: "AsyncClient" }));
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
    const local = { ...INFO, answer_model: "qwen3.5:4b", answer_local: true, typical_answer_cost_usd: 0 };
    serve({ "/api/ask/stream": { ...ANSWER, model: "qwen3.5:4b", cost_usd: 0 } }, local);
    render(<App />);
    const { user, panel } = await open("Ask");

    expect(within(panel).getByText(/running on the server itself/)).toBeTruthy();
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

  it("says how to read the history of a repository that has none", async () => {
    serve({});
    render(<App />);
    const user = userEvent.setup();
    await user.selectOptions(await screen.findByRole("combobox", { name: "Repository" }), "tiny");
    await user.click(screen.getByRole("tab", { name: "History" }));

    expect(screen.getByText(/No history is stored for this repository/)).toBeTruthy();
  });

  it("explains what to do when nothing is indexed", async () => {
    serve({}, { ...INFO, repositories: [] });
    render(<App />);

    expect(await screen.findByText(/Nothing is indexed yet/)).toBeTruthy();
  });

  it("shows an error when the server cannot say what is indexed", async () => {
    serve({}, 500);
    render(<App />);

    expect((await screen.findByRole("alert")).textContent).toBe(
      "The server answered with an error (HTTP 500).",
    );
  });
});
