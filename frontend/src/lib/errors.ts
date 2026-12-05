import { ApiError } from "../api/client";

export type FriendlyError = { title: string; message: string; quota: boolean };

/**
 * Turn any error into a message a buyer or reviewer can act on. 429 and 503
 * usually mean the free Gemini tier is exhausted or the key is missing, so they
 * get their own wording instead of the raw status.
 */
export function friendlyError(error: unknown): FriendlyError {
  if (error instanceof ApiError) {
    if (error.status === 429) {
      const daily = /daily quota/i.test(error.detail);
      const wait = error.retryAfter ? ` Try again in about ${Math.ceil(error.retryAfter)} s.` : "";
      return {
        title: "Free-tier quota reached",
        message: daily
          ? "The AI model's daily free quota is used up. It resets tomorrow, or the backend can switch to another model (GEMINI_CHAT_MODEL)."
          : `The AI model is rate limited right now.${wait || " Wait a minute and try again."}`,
        quota: true,
      };
    }
    if (error.status === 503) {
      return {
        title: "AI service unavailable",
        message: `${error.detail || "The AI provider is not configured or rejected the API key."} Search and the catalog still work.`,
        quota: true,
      };
    }
    if (error.status === 0) {
      return { title: "Backend unreachable", message: error.detail, quota: false };
    }
    if (error.status === 502) {
      return {
        title: "AI model error",
        message: error.detail || "The AI model returned an error. Please try again.",
        quota: false,
      };
    }
    return {
      title: `Request failed (${error.status})`,
      message: error.detail || "Something went wrong.",
      quota: false,
    };
  }
  return {
    title: "Something went wrong",
    message: error instanceof Error ? error.message : String(error),
    quota: false,
  };
}
