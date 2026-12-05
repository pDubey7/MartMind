import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { citedIds, splitCitations } from "../lib/citations";
import { AnswerText } from "./AnswerText";

describe("citations", () => {
  it("splits text and markers like the backend's CITATION_RE", () => {
    expect(splitCitations("Pump [3] and gloves [ 8, 3 ].")).toEqual([
      { kind: "text", text: "Pump " },
      { kind: "cite", ids: [3] },
      { kind: "text", text: " and gloves " },
      { kind: "cite", ids: [8, 3] },
      { kind: "text", text: "." },
    ]);
    expect(citedIds("a [3] b [8, 3] c [5]")).toEqual([3, 8, 5]);
  });
});

describe("AnswerText", () => {
  it("links markers to cards and leaves unknown ids unlinked", async () => {
    const onCite = vi.fn();
    render(
      <AnswerText
        text={"Two options:\n* **PP lined pump** costs INR 68,000.00 [3]\n  * MOQ 1 [99]"}
        onCite={onCite}
        available={new Set([3])}
      />,
    );
    expect(screen.getByText("PP lined pump").tagName).toBe("STRONG");
    await userEvent.click(screen.getByRole("button", { name: "Show source product 3" }));
    expect(onCite).toHaveBeenCalledWith(3);
    expect(screen.queryByRole("button", { name: "Show source product 99" })).toBeNull();
    expect(screen.getByText("[99]")).toBeInTheDocument();
  });

  it("renders pipe tables", () => {
    render(<AnswerText text={"| Field | [3] |\n|---|---|\n| MOQ | 1 |"} />);
    expect(screen.getByRole("table")).toBeInTheDocument();
    expect(screen.getByRole("cell", { name: "1" })).toBeInTheDocument();
  });
});
