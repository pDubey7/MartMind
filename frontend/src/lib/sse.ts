/**
 * Client for `POST /agent/chat/stream`. EventSource only supports GET, so the
 * stream is read with fetch and parsed here. Event payload types come from the
 * OpenAPI schema (`AgentStreamEvents`).
 */
import { API_URL, ApiError, detailText, retryAfterOf, type Schemas } from "../api/client";

type Events = Schemas["AgentStreamEvents"];

export type AgentEvent = {
  [Name in keyof Events]: { event: Name; data: Events[Name] };
}[keyof Events];

export type RawEvent = { event: string; data: string };

/** Incremental SSE parser: feed it text chunks as they arrive. */
export class SSEParser {
  private buffer = "";

  feed(chunk: string): RawEvent[] {
    this.buffer += chunk.replace(/\r\n?/g, "\n");
    const events: RawEvent[] = [];
    let boundary = this.buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const frame = this.buffer.slice(0, boundary);
      this.buffer = this.buffer.slice(boundary + 2);
      const parsed = parseFrame(frame);
      if (parsed) events.push(parsed);
      boundary = this.buffer.indexOf("\n\n");
    }
    return events;
  }
}

function parseFrame(frame: string): RawEvent | null {
  let event = "message";
  const data: string[] = [];
  for (const line of frame.split("\n")) {
    if (!line || line.startsWith(":")) continue;
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    const value = colon === -1 ? "" : line.slice(colon + 1).replace(/^ /, "");
    if (field === "event") event = value;
    else if (field === "data") data.push(value);
  }
  return data.length ? { event, data: data.join("\n") } : null;
}

const KNOWN = new Set(["tool_start", "tool_end", "validation", "retry", "token", "final", "error"]);

export type ChatRequest = { thread_id: string; message: string };

/**
 * Stream one agent turn, calling `onEvent` for each event. Rejects with an
 * {@link ApiError} if the request itself fails (e.g. 503 before streaming).
 */
export async function streamAgentChat(
  body: ChatRequest,
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  let response: Response;
  try {
    response = await globalThis.fetch(`${API_URL}/agent/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === "AbortError") throw cause;
    throw new ApiError(0, `Can't reach the API at ${API_URL}. Is the backend running?`);
  }
  if (!response.ok || !response.body) {
    const payload: unknown = await response.json().catch(() => null);
    throw new ApiError(response.status, detailText(payload), retryAfterOf(response));
  }

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  const parser = new SSEParser();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    for (const raw of parser.feed(value)) {
      if (!KNOWN.has(raw.event)) continue;
      onEvent({ event: raw.event, data: JSON.parse(raw.data) } as AgentEvent);
    }
  }
}
