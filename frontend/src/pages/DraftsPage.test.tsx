import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";

import { json, mockFetch } from "../test/fetch";
import { DraftsPage } from "./DraftsPage";

const DRAFT = {
  id: 46, title: "Rotavator Blade L-Type", category: "Uncategorized", description: "Boron steel blade.",
  price: null, moq: 500, specs: { material: "Boron steel" }, supplier_id: 1, status: "draft",
  review_reasons: ["category 'Agriculture' is not in the catalog taxonomy"], extraction_confidence: 0.7,
  created_at: "2026-12-05T00:00:00Z",
  supplier: { id: 1, name: "Shakti Flow Systems Pvt Ltd", city: "Pithampur", verified: true, created_at: "2026-12-01T00:00:00Z" },
};

function renderPage() {
  render(
    <MemoryRouter initialEntries={["/drafts?focus=46"]}>
      <DraftsPage />
    </MemoryRouter>,
  );
}

describe("DraftsPage", () => {
  it("requires a taxonomy category, then approves with the reviewer's edits", async () => {
    const { calls } = mockFetch({
      "GET /ingest/categories": () => json(["Industrial Pumps", "Machine Parts"]),
      "GET /ingest/drafts": () => json({ items: [DRAFT], total: 1, limit: 50, offset: 0 }),
      "POST /ingest/drafts/46/approve": () =>
        json({ product: { ...DRAFT, category: "Machine Parts", status: "published", review_reasons: [] }, chunks_indexed: 3 }),
    });
    renderPage();

    const form = await screen.findByRole("form", { name: "Draft 46" });
    expect(within(form).getByText(/'Agriculture' is not in the catalog taxonomy/)).toBeInTheDocument();
    const approve = within(form).getByRole("button", { name: /Approve & publish/ });
    expect(approve).toBeDisabled(); // "Uncategorized" isn't a choice

    await userEvent.selectOptions(await within(form).findByLabelText("Category"), "Machine Parts");
    await userEvent.type(within(form).getByLabelText("Price (INR)"), "85.5");
    await userEvent.click(approve);

    expect(await screen.findByRole("status")).toHaveTextContent("Published “Rotavator Blade L-Type” (3 chunks indexed");
    expect(screen.queryByRole("form", { name: "Draft 46" })).toBeNull();
    const body = await calls.find((r) => r.method === "POST")!.json();
    expect(body).toMatchObject({ category: "Machine Parts", price: "85.5", moq: 500, specs: { material: "Boron steel" } });
  });

  it("asks for a second click before rejecting", async () => {
    mockFetch({
      "GET /ingest/categories": () => json([]),
      "GET /ingest/drafts": () => json({ items: [DRAFT], total: 1, limit: 50, offset: 0 }),
      "DELETE /ingest/drafts/46": () => new Response(null, { status: 204 }),
    });
    renderPage();
    const reject = await screen.findByRole("button", { name: /Reject/ });
    await userEvent.click(reject);
    expect(reject).toHaveTextContent("Click again to delete");
    await userEvent.click(reject);
    expect(await screen.findByRole("status")).toHaveTextContent("Rejected and deleted draft #46");
  });

  it("shows an empty state", async () => {
    mockFetch({
      "GET /ingest/categories": () => json([]),
      "GET /ingest/drafts": () => json({ items: [], total: 0, limit: 50, offset: 0 }),
    });
    renderPage();
    expect(await screen.findByText("No drafts to review")).toBeInTheDocument();
  });
});
