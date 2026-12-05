import { API_URL, ApiError, detailText, type ImageIngestResponse } from "../api/client";

/** Mirrors the backend's MAX_IMAGE_BYTES default; the server still enforces it. */
export const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp", "image/gif"];

export type UploadFields = {
  file: File;
  supplierId: number;
  hint?: string;
  moq?: number;
};

export type Uploader = (
  fields: UploadFields,
  onProgress: (fraction: number) => void,
  signal?: AbortSignal,
) => Promise<ImageIngestResponse>;

/** POST /ingest/from-image with upload progress (fetch can't report it; XHR can). */
export const uploadListing: Uploader = (fields, onProgress, signal) =>
  new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("file", fields.file);
    form.append("supplier_id", String(fields.supplierId));
    if (fields.hint?.trim()) form.append("hint", fields.hint.trim());
    if (fields.moq) form.append("moq", String(fields.moq));

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_URL}/ingest/from-image`);
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total);
    };
    xhr.upload.onload = () => onProgress(1);
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response as ImageIngestResponse);
      else {
        const retry = Number(xhr.getResponseHeader("Retry-After"));
        reject(new ApiError(xhr.status, detailText(xhr.response), Number.isFinite(retry) && retry > 0 ? retry : null));
      }
    };
    xhr.onerror = () => reject(new ApiError(0, `Can't reach the API at ${API_URL}. Is the backend running?`));
    signal?.addEventListener("abort", () => xhr.abort());
    xhr.onabort = () => reject(new DOMException("Upload cancelled", "AbortError"));
    xhr.send(form);
  });

export type UploadProblem = {
  title: string;
  message: string;
  /** For a 409: the product the same image already created. */
  existing?: { id: number; status: "draft" | "published" };
};

/** Clear messages for the statuses the upload endpoint documents. */
export function uploadProblem(error: unknown): UploadProblem | null {
  if (!(error instanceof ApiError)) return null;
  switch (error.status) {
    case 404:
      return { title: "Supplier not found", message: "That supplier no longer exists. Pick another supplier and try again." };
    case 409: {
      const match = /product (\d+) \((draft|published)\)/.exec(error.detail);
      return {
        title: "Already uploaded",
        message: "This supplier already uploaded this exact image, so it wasn't sent to the vision model again.",
        existing: match ? { id: Number(match[1]), status: match[2] as "draft" | "published" } : undefined,
      };
    }
    case 413:
      return { title: "Image too large", message: `The limit is ${MAX_IMAGE_BYTES / 1024 / 1024} MB. Resize or compress the photo.` };
    case 415:
      return {
        title: "Not a supported image",
        message: "The file isn't a JPEG, PNG, WebP or GIF (its contents were checked, not just the name).",
      };
    case 422:
      return {
        title: "Couldn't read a product listing",
        message: error.detail || "The image doesn't show a single catalogueable product. Try a clearer photo.",
      };
    default:
      return null; // 429/503/502/network: the generic friendly error applies
  }
}

/** Checks done in the browser before uploading (the server re-checks). */
export function precheck(file: File): UploadProblem | null {
  if (file.size > MAX_IMAGE_BYTES) return uploadProblem(new ApiError(413, ""));
  if (file.type && !ACCEPTED_TYPES.includes(file.type)) return uploadProblem(new ApiError(415, ""));
  return null;
}
