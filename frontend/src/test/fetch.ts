import { vi } from "vitest";

type Handler = (request: Request) => Response | Promise<Response>;

/** Stub `fetch` with handlers keyed by "METHOD /path" (query string ignored). */
export function mockFetch(routes: Record<string, Handler>) {
  const calls: Request[] = [];
  const fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const request = input instanceof Request ? input : new Request(String(input), init);
    calls.push(request.clone());
    const route = `${request.method} ${new URL(request.url).pathname}`;
    const handler = routes[route];
    if (!handler) throw new Error(`Unexpected request: ${route}`);
    return handler(request);
  });
  vi.stubGlobal("fetch", fetch);
  return { fetch, calls };
}

export function json(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

/** A text/event-stream response delivering `frames` in deliberately awkward chunks. */
export function sse(events: [string, unknown][]): Response {
  const text = events.map(([event, data]) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`).join("");
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (let i = 0; i < text.length; i += 7) controller.enqueue(encoder.encode(text.slice(i, i + 7)));
      controller.close();
    },
  });
  return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
}

export const CITATION = {
  product_id: 3,
  product_title: "Chemical Process Pump PP Lined 7.5 HP",
  category: "Industrial Pumps",
  supplier_id: 1,
  supplier_name: "Shakti Flow Systems Pvt Ltd",
  supplier_city: "Pithampur",
  supplier_verified: true,
  supplier_rating: 4.5,
  price: "68000.00",
  moq: 1,
  source_url: null,
  image_url: null,
};
