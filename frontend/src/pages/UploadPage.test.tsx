import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { describe, expect, it, vi } from "vitest";

import { ApiError, type ImageIngestResponse } from "../api/client";
import { json, mockFetch } from "../test/fetch";
import type { Uploader } from "../lib/upload";
import { UploadPage } from "./UploadPage";

const SUPPLIERS = {
  items: [{ id: 1, name: "Shakti Flow Systems Pvt Ltd", city: "Pithampur", verified: true, created_at: "2026-12-01T00:00:00Z" }],
  total: 1, limit: 100, offset: 0,
};

async function upload(uploader: Uploader, file = new File(["png"], "pump.png", { type: "image/png" })) {
  mockFetch({ "GET /suppliers": () => json(SUPPLIERS) });
  render(
    <MemoryRouter>
      <UploadPage uploader={uploader} />
    </MemoryRouter>,
  );
  await userEvent.selectOptions(await screen.findByLabelText("Supplier"), "1");
  await userEvent.upload(screen.getByLabelText("Listing image"), file);
}

describe("UploadPage", () => {
  it("shows the extraction and links a draft to the review queue", async () => {
    const result = {
      status: "draft",
      review_reasons: ["model confidence 0.60 is below 0.80"],
      category_mapping: { raw: "PPE", category: "Safety Gear", match: "synonym" },
      moq_source: "image",
      chunks_indexed: 0,
      model: "gemini-3.5-flash",
      extraction: { is_product_listing: true, title: "Kevlar Gloves", category: "PPE", confidence: 0.6 },
      product: {
        id: 7, title: "Kevlar Gloves", category: "Safety Gear", price: "195.00", moq: 200, specs: { cut_level: "5" },
        description: null, supplier_id: 1, status: "draft", review_reasons: [], created_at: "2026-12-05T00:00:00Z",
        supplier: SUPPLIERS.items[0],
      },
    } as unknown as ImageIngestResponse;
    const uploader = vi.fn<Uploader>(async (_fields, onProgress) => {
      onProgress(0.5);
      onProgress(1);
      return result;
    });
    await upload(uploader);
    await userEvent.click(screen.getByRole("button", { name: /Extract & save/ }));

    expect(await screen.findByText("Draft — needs review")).toBeInTheDocument();
    expect(screen.getByText("model confidence 0.60 is below 0.80")).toBeInTheDocument();
    expect(screen.getByText(/Safety Gear \(model said “PPE”, synonym match\)/)).toBeInTheDocument();
    expect(screen.getByText("200 (from image)")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Review draft #7" })).toHaveAttribute("href", "/drafts?focus=7");
    expect(uploader.mock.calls[0]![0]).toMatchObject({ supplierId: 1 });
  });

  it.each([
    [409, "This image was already ingested for supplier 1 as product 12 (draft).", "Already uploaded"],
    [415, "The file is not a valid image", "Not a supported image"],
    [422, "Could not read a product listing from this image: a sales chart", "a sales chart"],
    [404, "Supplier 1 does not exist.", "Supplier not found"],
  ])("explains a %i", async (status, detail, expected) => {
    await upload(async () => {
      throw new ApiError(status, detail);
    });
    await userEvent.click(screen.getByRole("button", { name: /Extract & save/ }));
    expect(await screen.findByRole("alert")).toHaveTextContent(expected);
    if (status === 409) {
      expect(screen.getByRole("link", { name: "Open draft #12" })).toHaveAttribute("href", "/drafts?focus=12");
    }
  });

  it("rejects an oversized file in the browser without uploading", async () => {
    const uploader = vi.fn<Uploader>();
    const big = new File([new Uint8Array(10 * 1024 * 1024 + 1)], "huge.jpg", { type: "image/jpeg" });
    await upload(uploader, big);
    expect(screen.getByRole("alert")).toHaveTextContent("Image too large");
    expect(screen.getByRole("button", { name: /Extract & save/ })).toBeDisabled();
    expect(uploader).not.toHaveBeenCalled();
  });
});
