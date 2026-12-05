import { describe, expect, it } from "vitest";

import { ApiError } from "../api/client";
import { json, mockFetch, sse } from "../test/fetch";
import { SSEParser, streamAgentChat, type AgentEvent } from "./sse";

describe("SSEParser", () => {
  it("handles frames split across chunks, CRLF line endings and comments", () => {
    const parser = new SSEParser();
    expect(parser.feed("event: tok")).toEqual([]);
    expect(parser.feed('en\r\ndata: {"text":"Hi"}\r\n\r\n: keep-alive\n\nevent: final\ndata: {}')).toEqual([
      { event: "token", data: '{"text":"Hi"}' },
    ]);
    expect(parser.feed("\n\n")).toEqual([{ event: "final", data: "{}" }]);
  });

  it("joins multi-line data", () => {
    expect(new SSEParser().feed("data: a\ndata: b\n\n")).toEqual([{ event: "message", data: "a\nb" }]);
  });
});

describe("streamAgentChat", () => {
  it("parses typed events in order", async () => {
    mockFetch({
      "POST /agent/chat/stream": () =>
        sse([
          ["tool_start", { type: "tool_start", tool: "search_catalog", label: "Searching catalog…", args: {} }],
          ["token", { text: "Hello" }],
          ["mystery", { ignored: true }],
        ]),
    });
    const events: AgentEvent[] = [];
    await streamAgentChat({ thread_id: "t", message: "hi" }, (e) => events.push(e));
    expect(events.map((e) => e.event)).toEqual(["tool_start", "token"]);
  });

  it("raises an ApiError with the detail when the request fails before streaming", async () => {
    mockFetch({
      "POST /agent/chat/stream": () => json({ detail: "No Gemini credentials" }, 503),
    });
    const error = await streamAgentChat({ thread_id: "t", message: "hi" }, () => {}).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).status).toBe(503);
    expect((error as ApiError).detail).toBe("No Gemini credentials");
  });
});
