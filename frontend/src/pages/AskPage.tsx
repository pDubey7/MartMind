import { useId, useState, type FormEvent } from "react";

import { api, unwrap, type AskResponse } from "../api/client";
import { AnswerText } from "../components/AnswerText";
import { ProductCard } from "../components/ProductCard";
import { Badge, ErrorBanner, PageHeader, Spinner, buttonClass, inputClass } from "../components/ui";
import { fromCitation } from "../lib/cards";
import { formatMs } from "../lib/format";
import { useCategories } from "../lib/useCategories";

export function AskPage() {
  const [question, setQuestion] = useState("");
  const [category, setCategory] = useState("");
  const [verifiedOnly, setVerifiedOnly] = useState(false);
  const [result, setResult] = useState<AskResponse | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [highlight, setHighlight] = useState<number | null>(null);
  const categories = useCategories();
  const uid = useId();

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!question.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const filters = category || verifiedOnly ? { category: category || null, verified_only: verifiedOnly } : null;
      setResult(await unwrap(api.POST("/ask", { body: { question: question.trim(), filters, top_k: 5 } })));
    } catch (cause) {
      setError(cause);
    } finally {
      setLoading(false);
    }
  };

  const cards = result?.citations.map(fromCitation) ?? [];
  const domId = (id: number) => `${uid}-ask-${id}`;

  return (
    <div className="mx-auto max-w-3xl">
      <PageHeader title="Ask (single-shot RAG)">
        One retrieval and at most one model call. Citations are checked against the retrieved products; any id the
        model invents is removed and listed below.
      </PageHeader>
      <form onSubmit={submit} className="space-y-3 rounded-xl border border-slate-200 bg-white p-4">
        <label htmlFor="ask-question" className="text-sm font-medium">
          Question
        </label>
        <textarea
          id="ask-question"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          rows={3}
          maxLength={1000}
          placeholder="e.g. Which gloves protect hands from sharp edges, and what is the MOQ?"
          className={inputClass}
        />
        <div className="flex flex-wrap items-end gap-3">
          <div>
            <label htmlFor="ask-category" className="block text-xs font-medium text-slate-600">
              Category
            </label>
            <select id="ask-category" value={category} onChange={(e) => setCategory(e.target.value)} className={inputClass}>
              <option value="">Any</option>
              {categories.map((c) => (
                <option key={c}>{c}</option>
              ))}
            </select>
          </div>
          <label className="flex items-center gap-2 pb-2 text-sm">
            <input type="checkbox" checked={verifiedOnly} onChange={(e) => setVerifiedOnly(e.target.checked)} />
            Verified suppliers only
          </label>
          <button type="submit" disabled={loading || !question.trim()} className={`${buttonClass} ml-auto`}>
            {loading && <Spinner />} Ask
          </button>
        </div>
      </form>

      <div className="mt-5 space-y-4">
        {!!error && <ErrorBanner error={error} />}
        {result && (
          <>
            <div className="rounded-xl border border-slate-200 bg-white p-4 text-sm">
              <div className="mb-2 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                {result.grounded ? <Badge tone="green">Grounded</Badge> : <Badge>Not found in catalog</Badge>}
                <span>
                  retrieval {formatMs(result.timings.retrieval_ms)} · generation{" "}
                  {result.timings.generation_ms === null ? "skipped (nothing relevant)" : formatMs(result.timings.generation_ms)}
                </span>
                {result.model && <span>· {result.model}</span>}
              </div>
              <AnswerText
                text={result.answer}
                available={new Set(cards.map((c) => c.id))}
                onCite={(id) => {
                  setHighlight(id);
                  document.getElementById(domId(id))?.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
                }}
              />
            </div>
            {result.rejected_citations.length > 0 && (
              <div role="note" className="rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900">
                <p className="font-semibold">Rejected citations</p>
                <p>
                  The model cited {result.rejected_citations.map((id) => `[${id}]`).join(", ")}, which{" "}
                  {result.rejected_citations.length === 1 ? "was" : "were"} not among the retrieved products. They were
                  removed from the answer.
                </p>
              </div>
            )}
            {cards.length > 0 && (
              <section>
                <h2 className="mb-2 text-sm font-semibold text-slate-700">Citations</h2>
                <div className="grid gap-2 sm:grid-cols-2">
                  {cards.map((card) => (
                    <ProductCard key={card.id} product={card} marker domId={domId(card.id)} highlighted={highlight === card.id} />
                  ))}
                </div>
              </section>
            )}
            <details className="text-sm text-slate-600">
              <summary className="cursor-pointer">
                Retrieved {result.retrieved.length} product(s) (relevance threshold {result.relevance_threshold})
              </summary>
              <ul className="mt-2 space-y-1">
                {result.retrieved.map((hit) => (
                  <li key={hit.chunk_id}>
                    [{hit.citation.product_id}] {hit.citation.product_title}{" "}
                    <span className="text-slate-400">
                      similarity {hit.similarity === null ? "–" : hit.similarity.toFixed(3)}
                    </span>
                  </li>
                ))}
              </ul>
            </details>
          </>
        )}
      </div>
    </div>
  );
}
