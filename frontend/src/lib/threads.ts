/** The browser's list of agent threads (the server keeps the messages). */
export type ThreadMeta = { id: string; title: string; updatedAt: number };

const KEY = "martmind.threads";

export function loadThreads(): ThreadMeta[] {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(parsed) ? (parsed as ThreadMeta[]) : [];
  } catch {
    return [];
  }
}

export function saveThreads(threads: ThreadMeta[]): void {
  localStorage.setItem(KEY, JSON.stringify(threads.slice(0, 50)));
}

/** Matches the API's thread_id pattern `^[A-Za-z0-9_.:-]+$`. */
export function newThreadId(): string {
  return `t-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

export function titleFrom(message: string): string {
  const clean = message.replace(/\s+/g, " ").trim();
  return clean.length > 48 ? `${clean.slice(0, 47)}…` : clean;
}
