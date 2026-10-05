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

  it("lets a cancelled request through as a cancellation, not as an error to show", async () => {
    vi.stubGlobal("fetch", async () => {
      throw new DOMException("The operation was aborted.", "AbortError");
    });

    const error: unknown = await failure(api.info());

    expect(isAbort(error)).toBe(true);
    expect(error).not.toBeInstanceOf(ApiError);
  });
});
