/** Same pattern as the backend's `CITATION_RE`: `[3]` or `[3, 5]`. */
const CITATION = /\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]/g;

export type Segment = { kind: "text"; text: string } | { kind: "cite"; ids: number[] };

export function splitCitations(text: string): Segment[] {
  const segments: Segment[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    const start = match.index ?? 0;
    if (start > last) segments.push({ kind: "text", text: text.slice(last, start) });
    segments.push({ kind: "cite", ids: match[1]!.split(",").map((id) => Number(id.trim())) });
    last = start + match[0].length;
  }
  if (last < text.length) segments.push({ kind: "text", text: text.slice(last) });
  return segments;
}

/** Cited ids in order of first citation. */
export function citedIds(text: string): number[] {
  const ids: number[] = [];
  for (const segment of splitCitations(text)) {
    if (segment.kind === "cite") for (const id of segment.ids) if (!ids.includes(id)) ids.push(id);
  }
  return ids;
}
