import { useEffect, useId, useMemo, useRef, useState, type FormEvent } from "react";

import { api, ApiError, unwrap } from "../api/client";
import { AnswerText } from "../components/AnswerText";
import { ProductCard } from "../components/ProductCard";
import { StepTimeline } from "../components/StepTimeline";
import { Badge, ErrorBanner, Loading, Spinner, buttonClass, inputClass, secondaryButtonClass } from "../components/ui";
import { fromProduct, type CardProduct } from "../lib/cards";
import { applyEvent, type AssistantMessage, type ChatMessage } from "../lib/chat";
import { citedIds } from "../lib/citations";
import { formatMs } from "../lib/format";
import { streamAgentChat } from "../lib/sse";
import { useQuery } from "../lib/useQuery";
import { loadThreads, newThreadId, saveThreads, titleFrom, type ThreadMeta } from "../lib/threads";

const EXAMPLES = [
  "Compare the PP lined chemical process pump with the rotary gear pump: supplier, price, MOQ and is the supplier verified?",
  "Which cut-resistant gloves do you have, and what is their MOQ?",
  "Do you have 550W solar panels with a 25 year warranty?",
];

function toMessages(history: { messages: { role: string; content: string }[] }): ChatMessage[] {
  return history.messages.map((m) =>
    m.role === "user"
      ? { role: "user", text: m.content }
      : { role: "assistant", text: m.content, cards: null, steps: [], pending: false, draft: "" },
  );
}

/** Server-side history of a thread; a thread the server has never seen is empty. */
function loadHistory(threadId: string): Promise<ChatMessage[]> {
  return unwrap(api.GET("/agent/threads/{thread_id}", { params: { path: { thread_id: threadId } } })).then(
    toMessages,
    (cause: unknown) => {
      if (cause instanceof ApiError && cause.status === 404) return [];
      throw cause;
    },
  );
}

export function AssistantPage() {
  const [threads, setThreads] = useState<ThreadMeta[]>(() => loadThreads());
  const [activeId, setActiveId] = useState<string>(() => loadThreads()[0]?.id ?? newThreadId());
  const history = useQuery(activeId, () => loadHistory(activeId));
  /** Turns sent in this session, per thread, shown after the loaded history. */
  const [live, setLive] = useState<Record<string, ChatMessage[]>>({});
  const messages = useMemo(
    () => [...(history.data ?? []), ...(live[activeId] ?? [])],
    [history.data, live, activeId],
  );
  const setMessages = (fn: (current: ChatMessage[]) => ChatMessage[]) =>
    setLive((all) => ({ ...all, [activeId]: fn(all[activeId] ?? []) }));
  const { loading, error, reload } = history;
  const [input, setInput] = useState("");
  const abort = useRef<AbortController | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const busy = messages.some((m) => m.role === "assistant" && m.pending);

  useEffect(() => {
    bottom.current?.scrollIntoView?.({ behavior: "smooth", block: "end" });
  }, [messages]);

  useEffect(() => () => abort.current?.abort(), []);

  const remember = (id: string, firstMessage: string) => {
    setThreads((current) => {
      const existing = current.find((t) => t.id === id);
      const updated: ThreadMeta = { id, title: existing?.title ?? titleFrom(firstMessage), updatedAt: Date.now() };
      const next = [updated, ...current.filter((t) => t.id !== id)];
      saveThreads(next);
      return next;
    });
  };

  const send = async (text: string) => {
    const message = text.trim();
    if (!message || busy) return;
    setInput("");
    remember(activeId, message);
    const pending: AssistantMessage = { role: "assistant", text: "", cards: [], steps: [], pending: true, draft: "" };
    setMessages((current) => [...current, { role: "user", text: message }, pending]);
    const updateLast = (fn: (m: AssistantMessage) => AssistantMessage) =>
      setMessages((current) => {
        const last = current[current.length - 1];
        if (!last || last.role !== "assistant") return current;
        return [...current.slice(0, -1), fn(last)];
      });

    const controller = new AbortController();
    abort.current = controller;
    try {
      await streamAgentChat(
        { thread_id: activeId, message },
        (event) => updateLast((m) => applyEvent(m, event)),
        controller.signal,
      );
      updateLast((m) => (m.pending ? { ...m, pending: false, error: m.error ?? new Error("The stream ended early.") } : m));
    } catch (cause) {
      const stopped = cause instanceof DOMException && cause.name === "AbortError";
      updateLast((m) => ({ ...m, pending: false, error: stopped ? new Error("Stopped.") : cause }));
    }
  };

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    void send(input);
  };

  const openThread = (id: string) => {
    abort.current?.abort();
    // History is refetched on open, and already includes this session's turns.
    setLive((all) => ({ ...all, [id]: [] }));
    setActiveId(id);
    if (id === activeId) reload();
  };

  return (
    <div className="flex flex-col gap-4 md:flex-row">
      <aside className="md:w-60 md:shrink-0">
        <button type="button" onClick={() => openThread(newThreadId())} className={`${buttonClass} w-full`}>
          + New thread
        </button>
        <nav aria-label="Threads" className="mt-3 flex gap-2 overflow-x-auto md:flex-col md:overflow-visible">
          {threads.length === 0 && <p className="text-xs text-slate-500">Your conversations appear here.</p>}
          {threads.map((thread) => (
            <button
              key={thread.id}
              type="button"
              onClick={() => openThread(thread.id)}
              aria-current={thread.id === activeId ? "true" : undefined}
              className={`shrink-0 truncate rounded-md px-3 py-2 text-left text-sm md:w-full ${
                thread.id === activeId ? "bg-teal-50 font-medium text-teal-900" : "text-slate-600 hover:bg-slate-100"
              }`}
              title={thread.title}
            >
              {thread.title}
            </button>
          ))}
        </nav>
      </aside>

      <section className="flex min-h-[70vh] min-w-0 flex-1 flex-col rounded-xl border border-slate-200 bg-white">
        <div className="flex-1 space-y-5 overflow-y-auto p-4">
          {loading && <Loading label="Loading conversation…" />}
          {!!error && <ErrorBanner error={error} onRetry={reload} />}
          {!loading && !error && messages.length === 0 && (
            <div className="py-6">
              <h1 className="text-lg font-semibold">Ask the catalog assistant</h1>
              <p className="mt-1 text-sm text-slate-600">
                It searches the catalog with tools, cites products by id, and checks every sentence against the
                products it cites before answering.
              </p>
              <div className="mt-4 grid gap-2">
                {EXAMPLES.map((example) => (
                  <button
                    key={example}
                    type="button"
                    onClick={() => void send(example)}
                    className="rounded-lg border border-slate-200 p-3 text-left text-sm text-slate-700 hover:border-teal-400 hover:bg-teal-50"
                  >
                    {example}
                  </button>
                ))}
              </div>
            </div>
          )}
          {messages.map((message, index) =>
            message.role === "user" ? (
              <div key={index} className="flex justify-end">
                <p className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-sm bg-teal-700 px-4 py-2 text-sm text-white">
                  {message.text}
                </p>
              </div>
            ) : (
              <AssistantBubble key={index} message={message} />
            ),
          )}
          <div ref={bottom} />
        </div>
        <form onSubmit={onSubmit} className="flex gap-2 border-t border-slate-200 p-3">
          <label htmlFor="chat-input" className="sr-only">
            Message
          </label>
          <textarea
            id="chat-input"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void send(input);
              }
            }}
            rows={1}
            maxLength={2000}
            placeholder="Ask about products, suppliers, prices or MOQs…"
            className={`${inputClass} resize-none`}
          />
          {busy ? (
            <button type="button" onClick={() => abort.current?.abort()} className={secondaryButtonClass}>
              Stop
            </button>
          ) : (
            <button type="submit" disabled={!input.trim()} className={buttonClass}>
              Send
            </button>
          )}
        </form>
      </section>
    </div>
  );
}

function AssistantBubble({ message }: { message: AssistantMessage }) {
  const [highlight, setHighlight] = useState<number | null>(null);
  const cards = useCards(message);
  const available = useMemo(() => new Set(cards?.map((c) => c.id) ?? []), [cards]);
  const uid = useId();
  const domId = (id: number) => `${uid}-cite-${id}`;

  const onCite = (id: number) => {
    setHighlight(id);
    document.getElementById(domId(id))?.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
  };

  return (
    <div className="max-w-full space-y-3">
      <StepTimeline steps={message.steps} />
      {message.pending && (
        <div className="text-sm text-slate-500">
          {message.draft ? (
            <div className="opacity-60">
              <p className="mb-1 text-xs font-medium uppercase tracking-wide">Drafting — not yet verified</p>
              <AnswerText text={message.draft} />
            </div>
          ) : (
            <span className="inline-flex items-center gap-2">
              <Spinner /> Thinking…
            </span>
          )}
        </div>
      )}
      {!!message.error && <ErrorBanner error={message.error} />}
      {!message.pending && message.text && (
        <div className="rounded-2xl rounded-bl-sm bg-slate-100 px-4 py-3 text-sm text-slate-800">
          <AnswerText text={message.text} onCite={onCite} available={available} />
          {message.meta && (
            <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-slate-500">
              {message.meta.grounded ? <Badge tone="green">Grounded</Badge> : <Badge>Not found</Badge>}
              <span>
                {message.meta.llm_calls} LLM call{message.meta.llm_calls === 1 ? "" : "s"}
                {message.meta.attempts > 0 && ` · ${message.meta.attempts} retr${message.meta.attempts === 1 ? "y" : "ies"}`} ·{" "}
                {formatMs(message.meta.elapsed_ms)}
              </span>
              {message.meta.dropped_claims.length > 0 && (
                <Badge tone="amber">{message.meta.dropped_claims.length} unsupported sentence(s) removed</Badge>
              )}
            </div>
          )}
        </div>
      )}
      {cards && cards.length > 0 && (
        <div className="grid gap-2 sm:grid-cols-2">
          {cards.map((card) => (
            <ProductCard key={card.id} product={card} marker domId={domId(card.id)} highlighted={highlight === card.id} />
          ))}
        </div>
      )}
    </div>
  );
}

/** Cards for a message: from the final event, or looked up for history messages. */
function useCards(message: AssistantMessage): CardProduct[] | null {
  const ids = message.cards === null && !message.pending ? citedIds(message.text) : [];
  const lookup = useQuery(ids.length ? ids.join(",") : null, () =>
    Promise.all(
      ids.map((id) =>
        unwrap(api.GET("/products/{product_id}", { params: { path: { product_id: id } } })).then(
          fromProduct,
          () => null,
        ),
      ),
    ).then((found) => found.filter((card): card is CardProduct => card !== null)),
  );
  return message.cards ?? lookup.data ?? null;
}
