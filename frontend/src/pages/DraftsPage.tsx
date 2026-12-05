import { useEffect, useState, type FormEvent } from "react";
import { Link, useSearchParams } from "react-router";

import { api, unwrap, type DraftApproval, type Product } from "../api/client";
import { Badge, EmptyState, ErrorBanner, Loading, PageHeader, Spinner, buttonClass, inputClass, secondaryButtonClass } from "../components/ui";
import { useCategories } from "../lib/useCategories";
import { useQuery } from "../lib/useQuery";

export function DraftsPage() {
  const query = useQuery("drafts", () =>
    unwrap(api.GET("/ingest/drafts", { params: { query: { limit: 50 } } })).then((page) => page.items),
  );
  /** Approved or rejected this session: hidden without refetching. */
  const [handled, setHandled] = useState<number[]>([]);
  const drafts: Product[] | null = query.data?.filter((d) => !handled.includes(d.id)) ?? null;
  const error = query.error;
  const [notice, setNotice] = useState<string | null>(null);
  const categories = useCategories();
  const [params] = useSearchParams();
  const focus = Number(params.get("focus")) || null;

  const loaded = drafts !== null;
  useEffect(() => {
    if (focus && loaded) document.getElementById(`draft-${focus}`)?.scrollIntoView?.({ behavior: "smooth" });
  }, [focus, loaded]);

  const done = (id: number, message: string) => {
    setHandled((current) => [...current, id]);
    setNotice(message);
  };

  return (
    <div className="mx-auto max-w-4xl">
      <PageHeader title="Drafts review queue">
        Image ingestions held back because the model was unsure or the category didn't fit the taxonomy. Drafts are not
        searchable until approved; approving embeds them.
      </PageHeader>
      {notice && (
        <div role="status" className="mb-4 rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-900">
          {notice}
        </div>
      )}
      {!!error && <ErrorBanner error={error} onRetry={query.reload} />}
      {!error && drafts === null && <Loading label="Loading drafts…" />}
      {drafts?.length === 0 && (
        <EmptyState title="No drafts to review">
          Uploads that need a human check will appear here. <Link to="/upload" className="text-teal-700 underline">Upload a listing</Link>
        </EmptyState>
      )}
      <div className="space-y-4">
        {drafts?.map((draft) => (
          <DraftEditor key={draft.id} draft={draft} categories={categories} focused={draft.id === focus} onDone={done} />
        ))}
      </div>
    </div>
  );
}

type SpecRow = { key: string; value: string };

export function DraftEditor({
  draft,
  categories,
  focused = false,
  onDone,
}: {
  draft: Product;
  categories: string[];
  focused?: boolean;
  onDone: (id: number, message: string) => void;
}) {
  const [title, setTitle] = useState(draft.title);
  /** The reviewer's choice; until then the extracted category if it is in the taxonomy. */
  const [chosenCategory, setCategory] = useState<string | null>(null);
  const category = chosenCategory ?? (categories.includes(draft.category) ? draft.category : "");
  const [description, setDescription] = useState(draft.description ?? "");
  const [price, setPrice] = useState(draft.price === null || draft.price === undefined ? "" : String(draft.price));
  const [moq, setMoq] = useState(draft.moq ? String(draft.moq) : "");
  const [specs, setSpecs] = useState<SpecRow[]>(
    Object.entries(draft.specs ?? {}).map(([key, value]) => ({ key, value: String(value) })),
  );
  const [busy, setBusy] = useState<"approve" | "reject" | null>(null);
  const [confirmReject, setConfirmReject] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const approve = async (event: FormEvent) => {
    event.preventDefault();
    setBusy("approve");
    setError(null);
    const body: DraftApproval = {
      title: title.trim(),
      category,
      description: description.trim() || null,
      price: price === "" ? null : price,
      moq: moq === "" ? null : Number(moq),
      specs: Object.fromEntries(specs.filter((row) => row.key.trim()).map((row) => [row.key.trim(), row.value.trim()])),
    };
    try {
      const approved = await unwrap(
        api.POST("/ingest/drafts/{product_id}/approve", { params: { path: { product_id: draft.id } }, body }),
      );
      onDone(draft.id, `Published “${approved.product.title}” (${approved.chunks_indexed} chunks indexed for search).`);
    } catch (cause) {
      setError(cause);
      setBusy(null);
    }
  };

  const reject = async () => {
    if (!confirmReject) return setConfirmReject(true);
    setBusy("reject");
    setError(null);
    try {
      await unwrap(api.DELETE("/ingest/drafts/{product_id}", { params: { path: { product_id: draft.id } } }));
      onDone(draft.id, `Rejected and deleted draft #${draft.id}.`);
    } catch (cause) {
      setError(cause);
      setBusy(null);
      setConfirmReject(false);
    }
  };

  const id = (field: string) => `draft-${draft.id}-${field}`;
  return (
    <form
      id={`draft-${draft.id}`}
      aria-label={`Draft ${draft.id}`}
      onSubmit={approve}
      className={`rounded-xl border bg-white p-4 ${focused ? "border-teal-500 ring-2 ring-teal-500/20" : "border-slate-200"}`}
    >
      <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
        <Badge tone="amber">Draft #{draft.id}</Badge>
        <span>{draft.supplier.name}</span>
        {draft.extraction_confidence !== null && draft.extraction_confidence !== undefined && (
          <span>· model confidence {draft.extraction_confidence.toFixed(2)}</span>
        )}
      </div>
      {(draft.review_reasons ?? []).length > 0 && (
        <ul className="mt-2 list-disc pl-5 text-sm text-amber-800">
          {draft.review_reasons?.map((reason) => <li key={reason}>{reason}</li>)}
        </ul>
      )}
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        <div className="sm:col-span-2">
          <label htmlFor={id("title")} className="block text-xs font-medium text-slate-600">Title</label>
          <input id={id("title")} value={title} onChange={(e) => setTitle(e.target.value)} required maxLength={500} className={inputClass} />
        </div>
        <div>
          <label htmlFor={id("category")} className="block text-xs font-medium text-slate-600">Category</label>
          <select id={id("category")} value={category} onChange={(e) => setCategory(e.target.value)} required className={inputClass}>
            <option value="">Choose a category…</option>
            {categories.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
          {!categories.includes(draft.category) && (
            <p className="mt-1 text-xs text-slate-500">Extracted as “{draft.category}”, which isn't in the taxonomy.</p>
          )}
        </div>
        <div className="grid grid-cols-2 gap-3">
          <div>
            <label htmlFor={id("price")} className="block text-xs font-medium text-slate-600">Price (INR)</label>
            <input id={id("price")} type="number" min={0} step="0.01" value={price} onChange={(e) => setPrice(e.target.value)} className={inputClass} />
          </div>
          <div>
            <label htmlFor={id("moq")} className="block text-xs font-medium text-slate-600">MOQ</label>
            <input id={id("moq")} type="number" min={1} step={1} value={moq} onChange={(e) => setMoq(e.target.value)} className={inputClass} />
          </div>
        </div>
        <div className="sm:col-span-2">
          <label htmlFor={id("description")} className="block text-xs font-medium text-slate-600">Description</label>
          <textarea id={id("description")} value={description} onChange={(e) => setDescription(e.target.value)} rows={2} className={inputClass} />
        </div>
        <fieldset className="sm:col-span-2">
          <legend className="text-xs font-medium text-slate-600">Specs</legend>
          <div className="mt-1 space-y-2">
            {specs.map((row, index) => (
              <div key={index} className="flex gap-2">
                <input
                  aria-label="Spec name"
                  value={row.key}
                  onChange={(e) => setSpecs(specs.map((r, i) => (i === index ? { ...r, key: e.target.value } : r)))}
                  className={`${inputClass} w-2/5`}
                />
                <input
                  aria-label="Spec value"
                  value={row.value}
                  onChange={(e) => setSpecs(specs.map((r, i) => (i === index ? { ...r, value: e.target.value } : r)))}
                  className={inputClass}
                />
                <button type="button" aria-label="Remove spec" onClick={() => setSpecs(specs.filter((_, i) => i !== index))} className={secondaryButtonClass}>
                  ×
                </button>
              </div>
            ))}
            <button type="button" onClick={() => setSpecs([...specs, { key: "", value: "" }])} className="text-sm text-teal-700 underline">
              + Add spec
            </button>
          </div>
        </fieldset>
      </div>
      {!!error && <div className="mt-3"><ErrorBanner error={error} /></div>}
      <div className="mt-4 flex flex-wrap gap-2">
        <button type="submit" disabled={busy !== null || !category || !title.trim()} className={buttonClass}>
          {busy === "approve" && <Spinner />} Approve & publish
        </button>
        <button
          type="button"
          onClick={() => void reject()}
          disabled={busy !== null}
          className={`${secondaryButtonClass} ${confirmReject ? "border-red-300 text-red-700" : ""}`}
        >
          {busy === "reject" && <Spinner />} {confirmReject ? "Click again to delete" : "Reject"}
        </button>
      </div>
    </form>
  );
}
