import { describe, expect, it } from "vitest";

import { ApiError, detailText } from "../api/client";
import { friendlyError } from "./errors";

describe("friendlyError", () => {
  it("explains a per-minute rate limit with the Retry-After wait", () => {
    const error = friendlyError(new ApiError(429, "rate limited; please retry shortly.", 20));
    expect(error.title).toBe("Free-tier quota reached");
    expect(error.message).toContain("about 20 s");
    expect(error.quota).toBe(true);
  });

  it("distinguishes the daily quota", () => {
    const error = friendlyError(new ApiError(429, "The language model's daily quota is exhausted."));
    expect(error.message).toMatch(/daily free quota/);
  });

  it("keeps the backend's reason for 503 and says what still works", () => {
    const error = friendlyError(new ApiError(503, "Set GEMINI_API_KEY."));
    expect(error.title).toBe("AI service unavailable");
    expect(error.message).toContain("GEMINI_API_KEY");
    expect(error.message).toContain("Search and the catalog still work");
  });

  it("flattens FastAPI validation errors", () => {
    expect(detailText({ detail: [{ loc: ["body", "message"], msg: "too short" }] })).toBe("message: too short");
  });
});
