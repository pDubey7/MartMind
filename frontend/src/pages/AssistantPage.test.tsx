import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";

import { CITATION, json, mockFetch, sse } from "../test/fetch";
import { AssistantPage } from "./AssistantPage";

const FINAL = {
  thread_id: "x",
  answer: "The **PP lined pump** costs INR 68,000.00 per unit [3].",
  grounded: true,
  citations: [CITATION],
  retrieved: [CITATION],
  steps: [],
  attempts: 1,
  llm_calls: 3,
  dropped_claims: [],
  model: "gemini:gemini-3.5-flash-lite",
  elapsed_ms: 4200,
};

function renderPage() {
  return render(
    <MemoryRouter>
      <AssistantPage />
    </MemoryRouter>,
  );
}

describe("AssistantPage", () => {
  it("streams tool steps, a validation retry and the final answer with citation cards", async () => {
    const { calls } = mockFetch({
      "GET /agent/threads/t-1": () => json({ detail: "not found" }, 404),
      "POST /agent/chat/stream": () =>
        sse([
          ["tool_start", { type: "tool_start", tool: "search_catalog", label: "Searching catalog…", args: { query: "acid pump" } }],
          ["tool_end", { type: "tool_end", tool: "search_catalog", label: "Searching catalog…", args: { query: "acid pump" }, summary: "5 products", product_ids: [3] }],
          ["token", { text: "It costs INR 59,000 [3]." }],
          ["validation", { type: "validation", ok: false, verdict: "retry", attempt: 0, failures: [{ claim: "It costs INR 59,000 [3].", cited: [3], reason: "59000 not stated in source(s) 3" }] }],
          ["retry", { type: "retry", attempt: 1, strategy: "correct_answer", reason: "1 unsupported claim(s)", product_ids: [] }],
          ["validation", { type: "validation", ok: true, verdict: "ok", attempt: 1, failures: [] }],
          ["final", FINAL],
        ]),
    });
    localStorage.setItem("martmind.threads", JSON.stringify([{ id: "t-1", title: "Old", updatedAt: 1 }]));
    renderPage();

    await userEvent.type(screen.getByLabelText("Message"), "price of the acid pump?{Enter}");

    const steps = await screen.findByRole("list", { name: "Agent steps" });
    expect(within(steps).getByText("Searching catalog…")).toBeInTheDocument();
    expect(within(steps).getByText("“acid pump”")).toBeInTheDocument();
    expect(within(steps).getByText(/59000 not stated in source/)).toBeInTheDocument();
    expect(within(steps).getByText(/Rewriting the answer/)).toBeInTheDocument();
    expect(await screen.findByText("Grounded")).toBeInTheDocument();
    expect(screen.getByText(/3 LLM calls · 1 retry/)).toBeInTheDocument();
    // The rejected draft is replaced by the validated answer (59,000 stays only in the failure list).
    expect(screen.queryByText("Drafting — not yet verified")).toBeNull();
    expect(screen.getAllByText(/59,000/)).toHaveLength(1);
    expect(screen.getByText(/costs INR 68,000\.00 per unit/)).toBeInTheDocument();

    const card = screen.getByTestId("product-card-3");
    expect(within(card).getByText("✓ Verified")).toBeInTheDocument();
    expect(within(card).getByText("MOQ 1")).toBeInTheDocument();
    expect(within(card).getByText(/68,000\.00 \/ unit/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Show source product 3" }));
    expect(card.className).toContain("ring-2");

    const sent = calls.find((r) => r.method === "POST");
    expect(await sent?.json()).toEqual({ thread_id: "t-1", message: "price of the acid pump?" });
  });

  it("shows a friendly quota message when the model is rate limited", async () => {
    mockFetch({
      "GET /agent/threads/t-1": () => json({ detail: "not found" }, 404),
      "POST /agent/chat/stream": () =>
        json({ detail: "The language model is rate limited; please retry shortly." }, 429, { "Retry-After": "30" }),
    });
    localStorage.setItem("martmind.threads", JSON.stringify([{ id: "t-1", title: "Old", updatedAt: 1 }]));
    renderPage();
    await userEvent.type(screen.getByLabelText("Message"), "hello{Enter}");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Free-tier quota reached");
    expect(alert).toHaveTextContent("about 30 s");
  });

  it("loads a thread's history and looks up the products it cited", async () => {
    mockFetch({
      "GET /agent/threads/t-1": () =>
        json({
          thread_id: "t-1",
          messages: [
            { role: "user", content: "acid pump?" },
            { role: "assistant", content: "The PP lined pump [3]." },
          ],
        }),
      "GET /products/3": () =>
        json({
          id: 3, title: CITATION.product_title, category: "Industrial Pumps", price: "68000.00", moq: 1,
          specs: {}, supplier_id: 1, status: "published", review_reasons: [], created_at: "2026-12-01T00:00:00Z",
          supplier: { id: 1, name: CITATION.supplier_name, city: "Pithampur", verified: true, rating: 4.5, created_at: "2026-12-01T00:00:00Z" },
        }),
    });
    localStorage.setItem("martmind.threads", JSON.stringify([{ id: "t-1", title: "acid pump?", updatedAt: 1 }]));
    renderPage();
    expect(await screen.findByText("acid pump?", { selector: "p" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByTestId("product-card-3")).toBeInTheDocument());
  });
});
