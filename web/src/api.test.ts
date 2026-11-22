import { afterEach, describe, expect, it, vi } from "vitest";

import { api, ApiError, isAbort } from "./api";

function reply(status: number, body: unknown): Response {
  return new Response(typeof body === "string" ? body : JSON.stringify(body), { status });
}

function failure(call: Promise<unknown>): Promise<ApiError> {
  return call.then(
    () => {
      throw new Error("the call was expected to fail");
    },
    (error: unknown) => error as ApiError,
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("the API client", () => {
  it("posts JSON and returns the parsed reply", async () => {
    const fetchMock = vi.fn(async () => reply(200, { results: [], timings: [], total_ms: 0 }));
    vi.stubGlobal("fetch", fetchMock);

    const result = await api.search({ repo: "httpx", query: "send", mode: "symbol", limit: 5 });

    expect(result.results).toEqual([]);
    const [path, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(path).toBe("/api/search");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body as string)).toEqual({
      repo: "httpx",
      query: "send",
      mode: "symbol",
      limit: 5,
    });
  });

  it("passes on the sentence the server gives for its own errors", async () => {
    vi.stubGlobal("fetch", async () => reply(404, { detail: "'nope' is not indexed" }));

    const error = await failure(api.impact({ repo: "nope", symbol: "f", depth: 3 }));

    expect(error).toBeInstanceOf(ApiError);
    expect(error.message).toBe("'nope' is not indexed");
    expect(error.status).toBe(404);
  });

  it("adds, updates, reads and removes a repository at the right addresses", async () => {
    const fetchMock = vi.fn<(path: string, init?: RequestInit) => Promise<Response>>(async () =>
      reply(202, { id: "1" }),
    );
    vi.stubGlobal("fetch", fetchMock);

    await api.addRepository({ url: "https://github.com/pallets/flask", name: "  " });
    await api.updateRepository("flask");
    await api.readHistory("flask");
    await api.removeRepository("flask");

    expect(fetchMock.mock.calls.map(([path, init]) => [init?.method, path])).toEqual([
      ["POST", "/api/repositories"],
      ["POST", "/api/repositories/flask/update"],
      ["POST", "/api/repositories/flask/history"],
      ["DELETE", "/api/repositories/flask"],
    ]);
    expect(JSON.parse(fetchMock.mock.calls[0]?.[1]?.body as string)).toEqual({
      url: "https://github.com/pallets/flask",
      name: null,
    });
  });

  it("does not show a validation error's internals", async () => {
    const detail = [{ loc: ["body", "query"], msg: "String should have at least 1 character" }];
    vi.stubGlobal("fetch", async () => reply(422, { detail }));

    const error = await failure(api.changes({ repo: "httpx", query: " ", mode: "rerank" }));

    expect(error.message).toBe("The request was not valid.");
  });

  it("copes with an error page that is not JSON", async () => {
    vi.stubGlobal("fetch", async () => reply(502, "<html>Bad Gateway</html>"));

    const error = await failure(api.ask({ repo: "httpx", question: "why" }));

    expect(error.message).toBe("The server answered with an error (HTTP 502).");
  });

  it("says so when the server cannot be reached at all", async () => {
    vi.stubGlobal("fetch", async () => {
      throw new TypeError("Failed to fetch");
    });

    const error = await failure(api.info());

    expect(error.message).toContain("cannot be reached");
    expect(error.status).toBe(0);
  });

  it("reads a streamed answer however the events are cut into pieces", async () => {
    const events =
      'event: stage\ndata: {"stage": "rerank", "ms": 12.5}\n\n' +
      ": still working\n\n" +
      'event: sources\ndata: {"sources": [{"number": 1}]}\n\n' +
      'event: claim\ndata: {"text": "It sends it [1].", "source": 1}\n\n' +
      "event: restart\ndata: {}\n\n" +
      'event: done\ndata: {"answer": "It sends it [1].", "timings": [], "total_ms": 12.5}\r\n\r\n';
    const encoder = new TextEncoder();
    vi.stubGlobal(
      "fetch",
      async () =>
        new Response(
          new ReadableStream<Uint8Array>({
            start(controller) {
              for (let start = 0; start < events.length; start += 7) {
                controller.enqueue(encoder.encode(events.slice(start, start + 7)));
              }
              controller.close();
            },
          }),
        ),
    );
    const told: unknown[] = [];

    const answer = await api.askStream(
      { repo: "httpx", question: "why" },
      {
        onStage: (stage) => told.push(stage),
        onSources: (sources) => told.push(sources),
        onClaim: (claim) => told.push(claim),
        onRestart: () => told.push("restart"),
      },
    );

    expect(answer.answer).toBe("It sends it [1].");
    expect(told).toEqual([
      { stage: "rerank", ms: 12.5 },
      [{ number: 1 }],
      { text: "It sends it [1].", source: 1 },
      "restart",
    ]);
  });

  it("turns a streamed failure into an error with the server's sentence", async () => {
    const quiet = { onStage: () => {}, onSources: () => {}, onClaim: () => {}, onRestart: () => {} };
    vi.stubGlobal("fetch", async () => reply(200, 'event: error\ndata: {"detail": "busy", "status": 502}\n\n'));
    const failed = await failure(api.askStream({ repo: "httpx", question: "why" }, quiet));
    expect([failed.message, failed.status]).toEqual(["busy", 502]);

    vi.stubGlobal("fetch", async () => reply(404, { detail: "'nope' is not indexed" }));
    const refused = await failure(api.askStream({ repo: "nope", question: "why" }, quiet));
    expect([refused.message, refused.status]).toEqual(["'nope' is not indexed", 404]);

    vi.stubGlobal("fetch", async () => reply(200, 'event: stage\ndata: {"stage": "rerank", "ms": 1}\n\n'));
    const cut = await failure(api.askStream({ repo: "httpx", question: "why" }, quiet));
    expect(cut.message).toContain("lost before the answer was complete");
  });

  it("lets a cancelled request through as a cancellation, not as an error to show", async () => {
    vi.stubGlobal("fetch", async () => {
      throw new DOMException("The operation was aborted.", "AbortError");
    });

    const error: unknown = await failure(api.info());

    expect(isAbort(error)).toBe(true);
    expect(error).not.toBeInstanceOf(ApiError);
  });
});
