import { describe, expect, it } from "vitest";

import {
  formatCost,
  formatDate,
  formatMs,
  groupBy,
  numberedLines,
  shortSha,
  splitAnswer,
  stageShares,
  waitingText,
} from "./format";

describe("formatMs", () => {
  it("uses the unit a person would read", () => {
    expect(formatMs(0.2)).toBe("<1 ms");
    expect(formatMs(12.4)).toBe("12 ms");
    expect(formatMs(999)).toBe("999 ms");
    expect(formatMs(7351)).toBe("7.4 s");
  });
});

describe("waitingText", () => {
  it("only warns about loading models for the modes that use them", () => {
    expect(waitingText("symbol")).toBe("Searching…");
    expect(waitingText("keyword")).toBe("Searching…");
    expect(waitingText("rerank")).toContain("loads the models");
    expect(waitingText("semantic")).toContain("loads the models");
  });
});

describe("small formatters", () => {
  it("shorten a hash, a date and a cost", () => {
    expect(shortSha("26d48e0634e6ee9cdc0533996db289ce4b430177")).toBe("26d48e0634");
    expect(formatDate("2024-11-28T10:30:00Z")).toBe("2024-11-28");
    expect(formatCost(0.022)).toBe("$0.02");
    expect(formatCost(0.004)).toBe("under $0.01");
  });
});

describe("stageShares", () => {
  it("gives each stage its share of the total", () => {
    const shares = stageShares([
      { stage: "keyword search", ms: 10 },
      { stage: "rerank", ms: 30 },
    ]);
    expect(shares.map((entry) => entry.percent)).toEqual([25, 75]);
  });

  it("does not divide by zero when nothing took any time", () => {
    expect(stageShares([{ stage: "classify", ms: 0 }])[0]?.percent).toBe(0);
    expect(stageShares([])).toEqual([]);
  });
});

describe("splitAnswer", () => {
  it("turns citation markers into parts of their own", () => {
    expect(splitAnswer("It calls send [1], then closes [2].", [1, 2])).toEqual([
      { kind: "text", text: "It calls send " },
      { kind: "citation", number: 1 },
      { kind: "text", text: ", then closes " },
      { kind: "citation", number: 2 },
      { kind: "text", text: "." },
    ]);
  });

  it("leaves a number that matches no source as plain text", () => {
    expect(splitAnswer("See [9] and [1].", [1])).toEqual([
      { kind: "text", text: "See [9] and " },
      { kind: "citation", number: 1 },
      { kind: "text", text: "." },
    ]);
  });

  it("does not read an index in quoted code as a citation", () => {
    const parts = splitAnswer("It takes `guess_type(name)[0]` and parts[1] [2].", [0, 1, 2]);
    expect(parts).toEqual([
      { kind: "text", text: "It takes " },
      { kind: "code", text: "guess_type(name)[0]" },
      { kind: "text", text: " and parts[1] " },
      { kind: "citation", number: 2 },
      { kind: "text", text: "." },
    ]);
  });

  it("keeps a fenced block together, without its fence", () => {
    const parts = splitAnswer("Like this:\n```python\nx = a[0]\n```\ndone [1]", [0, 1]);
    expect(parts[1]).toEqual({ kind: "code", text: "x = a[0]\n" });
    expect(parts.at(-1)).toEqual({ kind: "citation", number: 1 });
  });

  it("draws **bold** as bold, as the model writes it in lists", () => {
    const answer = "Two parts:\n- **Low-level hook:** the `network_stream` extension [7].\n- 2 ** 3 is not bold";
    expect(splitAnswer(answer, [7])).toEqual([
      { kind: "text", text: "Two parts:\n- " },
      { kind: "strong", text: "Low-level hook:" },
      { kind: "text", text: " the " },
      { kind: "code", text: "network_stream" },
      { kind: "text", text: " extension " },
      { kind: "citation", number: 7 },
      { kind: "text", text: ".\n- 2 ** 3 is not bold" },
    ]);
  });

  it("leaves asterisks inside code alone", () => {
    expect(splitAnswer("Use `**kwargs` here.", [])).toEqual([
      { kind: "text", text: "Use " },
      { kind: "code", text: "**kwargs" },
      { kind: "text", text: " here." },
    ]);
  });

  it("returns the whole answer when there is nothing to split", () => {
    expect(splitAnswer("No citations here.", [1])).toEqual([
      { kind: "text", text: "No citations here." },
    ]);
    expect(splitAnswer("", [1])).toEqual([]);
  });
});

describe("numberedLines", () => {
  it("numbers lines from where the chunk starts in the file", () => {
    expect(numberedLines("def f():\n    return 1\n", 41)).toEqual([
      [41, "def f():"],
      [42, "    return 1"],
    ]);
  });

  it("keeps blank lines inside the chunk", () => {
    expect(numberedLines("a\n\nb", 1)).toEqual([
      [1, "a"],
      [2, ""],
      [3, "b"],
    ]);
  });
});

describe("groupBy", () => {
  it("groups in the order keys first appear", () => {
    const groups = groupBy(
      [
        { name: "a", depth: 1 },
        { name: "b", depth: 2 },
        { name: "c", depth: 1 },
      ],
      (item) => item.depth,
    );
    expect(groups.map(([depth, items]) => [depth, items.map((item) => item.name)])).toEqual([
      [1, ["a", "c"]],
      [2, ["b"]],
    ]);
  });
});
