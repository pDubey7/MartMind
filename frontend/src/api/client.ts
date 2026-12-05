/**
 * Typed API client. Paths, parameters and response bodies come from
 * `schema.d.ts`, generated from the FastAPI OpenAPI schema (`npm run gen:api`).
 */
import createClient from "openapi-fetch";

import type { components, paths } from "./schema";

export type Schemas = components["schemas"];
export type Citation = Schemas["Citation"];
export type Product = Schemas["ProductWithSupplier"];
export type Supplier = Schemas["SupplierRead"];
export type SearchHit = Schemas["SearchHit"];
export type SearchMode = Schemas["SearchResponse"]["mode"];
export type AskResponse = Schemas["AskResponse"];
export type AgentChatResponse = Schemas["AgentChatResponse"];
export type ImageIngestResponse = Schemas["ImageIngestResponse"];
export type DraftApproval = Schemas["DraftApproval"];

export const API_URL: string = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(
  /\/+$/,
  "",
);

export const api = createClient<paths>({
  baseUrl: API_URL,
  // Resolve fetch per call so tests can stub globalThis.fetch.
  fetch: (request: Request) => globalThis.fetch(request),
});

/** An HTTP error from the API, with FastAPI's `detail` flattened to text. */
export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly retryAfter: number | null;

  constructor(status: number, detail: string, retryAfter: number | null = null) {
    super(detail || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.retryAfter = retryAfter;
  }
}

type ValidationItem = { loc?: (string | number)[]; msg?: string };

/** FastAPI errors are `{detail: string}` or `{detail: [{loc, msg}, ...]}` (422). */
export function detailText(body: unknown): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((item: ValidationItem) => {
          const field = (item.loc ?? []).filter((part) => part !== "body").join(".");
          return field ? `${field}: ${item.msg ?? "invalid"}` : (item.msg ?? "invalid");
        })
        .join("; ");
    }
  }
  return "";
}

export function retryAfterOf(response: Response | undefined): number | null {
  const raw = response?.headers.get("Retry-After");
  const seconds = raw ? Number(raw) : NaN;
  return Number.isFinite(seconds) ? seconds : null;
}

/** Unwrap an openapi-fetch result: the data, or a thrown {@link ApiError}. */
export async function unwrap<T>(
  call: Promise<{ data?: T; error?: unknown; response: Response }>,
): Promise<T> {
  let result: { data?: T; error?: unknown; response: Response };
  try {
    result = await call;
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === "AbortError") throw cause;
    throw new ApiError(0, `Can't reach the API at ${API_URL}. Is the backend running?`);
  }
  const { data, error, response } = result;
  if (!response.ok || error !== undefined) {
    throw new ApiError(response.status, detailText(error), retryAfterOf(response));
  }
  return data as T;
}
