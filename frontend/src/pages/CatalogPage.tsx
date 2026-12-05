import type { FormEvent } from "react";
import { useSearchParams } from "react-router";

import { api, unwrap, type Product, type SearchHit, type SearchMode } from "../api/client";
import { ProductCard } from "../components/ProductCard";
import { Badge, EmptyState, ErrorBanner, Loading, PageHeader, buttonClass, inputClass, secondaryButtonClass } from "../components/ui";
import { fromCitation, fromProduct, type CardProduct } from "../lib/cards";
import { useCategories } from "../lib/useCategories";
import { useQuery } from "../lib/useQuery";

const PAGE_SIZE = 12;
const SEARCH_LIMIT = 48;
const MODES: SearchMode[] = ["hybrid", "vector", "keyword"];

type Row = { card: CardProduct; hit?: SearchHit };
type Result = { rows: Row[]; total: number; searched: boolean };

/** All state lives in the URL, so searches can be linked and survive reloads. */
export function CatalogPage() {
  const [params, setParams] = useSearchParams();
  const categories = useCategories();
  const q = params.get("q") ?? "";
  const mode = (MODES.find((m) => m === params.get("mode")) ?? "hybrid") as SearchMode;
  const page = Math.max(1, Number(params.get("page")) || 1);
  const filters = {
    category: params.get("category") ?? "",
    minPrice: params.get("min_price") ?? "",
    maxPrice: params.get("max_price") ?? "",
    city: params.get("city") ?? "",
    verified: params.get("verified") === "1",
  };
  const focusId = Number(params.get("product")) || null;

  const key = params.toString();
  const focusedQuery = useQuery(focusId ? `product-${focusId}` : null, () =>
    unwrap(api.GET("/products/{product_id}", { params: { path: { product_id: focusId ?? 0 } } })),
  );
  const focused: Product | null = focusedQuery.data ?? null;

  const common = {
    category: filters.category || undefined,
    min_price: filters.minPrice || undefined,
    max_price: filters.maxPrice || undefined,
    city: filters.city || undefined,
    verified_only: filters.verified || undefined,
  };
  // The product focus doesn't change the list, so it isn't part of the key.
  const listKey = (() => {
    const copy = new URLSearchParams(params);
    copy.delete("product");
    if (q) copy.delete("page"); // search results are paged locally
    return `catalog?${copy.toString()}`;
  })();
  const { data: result, error, loading, reload } = useQuery<Result>(listKey, () =>
    q
      ? // Search returns the top results at once (one embedding call); page through them here.
        unwrap(api.GET("/search", { params: { query: { q, mode, limit: SEARCH_LIMIT, ...common } } })).then((found) => ({
          rows: found.hits.map((hit) => ({ card: fromCitation(hit.citation), hit })),
          total: found.hits.length,
          searched: true,
        }))
      : unwrap(
          api.GET("/products", { params: { query: { ...common, limit: PAGE_SIZE, offset: (page - 1) * PAGE_SIZE } } }),
        ).then((list) => ({ rows: list.items.map((p) => ({ card: fromProduct(p) })), total: list.total, searched: false })),
  );

  const update = (changes: Record<string, string | null>) => {
    const next = new URLSearchParams(params);
    for (const [name, value] of Object.entries(changes)) {
      if (value) next.set(name, value);
      else next.delete(name);
    }
    if (!("page" in changes)) next.delete("page");
    setParams(next);
  };

  const onSearch = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    update({
      q: String(form.get("q") ?? "").trim() || null,
      category: String(form.get("category") ?? "") || null,
      min_price: String(form.get("min_price") ?? "") || null,
      max_price: String(form.get("max_price") ?? "") || null,
      city: String(form.get("city") ?? "").trim() || null,
      verified: form.get("verified") ? "1" : null,
      product: null,
    });
  };

  const pages = result ? Math.max(1, Math.ceil(result.total / PAGE_SIZE)) : 1;
  const visible = result
    ? result.searched
      ? result.rows.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE)
      : result.rows
    : [];

  return (
    <div>
      <PageHeader title="Catalog">Browse published products, or search them semantically, by keyword, or both.</PageHeader>
      <form key={key} onSubmit={onSearch} className="space-y-3 rounded-xl border border-slate-200 bg-white p-4">
        <div className="flex flex-col gap-2 sm:flex-row">
          <label htmlFor="catalog-q" className="sr-only">
            Search
          </label>
          <input
            id="catalog-q"
            name="q"
            type="search"
            defaultValue={q}
            placeholder="e.g. gloves that protect hands from sharp edges"
            className={inputClass}
          />
          <button type="submit" className={buttonClass}>
            Search
          </button>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <div role="radiogroup" aria-label="Search mode" className="inline-flex rounded-md border border-slate-300 p-0.5">
            {MODES.map((m) => (
              <button
                key={m}
                type="button"
                role="radio"
                aria-checked={mode === m}
                onClick={() => update({ mode: m === "hybrid" ? null : m })}
                className={`rounded px-3 py-1 capitalize ${mode === m ? "bg-teal-700 text-white" : "text-slate-600 hover:bg-slate-100"}`}
              >
                {m}
              </button>
            ))}
          </div>
          <select name="category" defaultValue={filters.category} aria-label="Category" className={`${inputClass} w-auto`}>
            <option value="">All categories</option>
            {categories.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
          <input name="min_price" type="number" min={0} defaultValue={filters.minPrice} placeholder="Min ₹" aria-label="Minimum price" className={`${inputClass} w-24`} />
          <input name="max_price" type="number" min={0} defaultValue={filters.maxPrice} placeholder="Max ₹" aria-label="Maximum price" className={`${inputClass} w-24`} />
          <input name="city" defaultValue={filters.city} placeholder="City" aria-label="City" className={`${inputClass} w-32`} />
          <label className="flex items-center gap-1.5">
            <input name="verified" type="checkbox" defaultChecked={filters.verified} /> Verified only
          </label>
          <button type="submit" className={secondaryButtonClass}>
            Apply filters
          </button>
          {key && (
            <button type="button" onClick={() => setParams(new URLSearchParams())} className="text-teal-700 underline">
              Clear
            </button>
          )}
        </div>
      </form>

      {focused && (
        <div className="mt-4">
          <p className="mb-1 text-xs font-medium uppercase tracking-wide text-slate-500">Selected product</p>
          <ProductCard product={fromProduct(focused)} highlighted />
        </div>
      )}

      <div className="mt-4">
        {loading && <Loading label={q ? "Searching…" : "Loading products…"} />}
        {!loading && !!error && <ErrorBanner error={error} onRetry={reload} />}
        {!loading && !error && result && (
          <>
            <p className="mb-2 text-sm text-slate-600">
              {result.searched
                ? `${result.total} result${result.total === 1 ? "" : "s"} for “${q}” (${mode})`
                : `${result.total} product${result.total === 1 ? "" : "s"}`}
            </p>
            {visible.length === 0 ? (
              <EmptyState title="No products found">Try other words, another search mode, or fewer filters.</EmptyState>
            ) : (
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {visible.map(({ card, hit }) => (
                  <ProductCard key={card.id} product={card}>
                    {hit && <HitScores hit={hit} />}
                  </ProductCard>
                ))}
              </div>
            )}
            {pages > 1 && (
              <nav aria-label="Pagination" className="mt-4 flex items-center justify-center gap-3 text-sm">
                <button type="button" disabled={page <= 1} onClick={() => update({ page: String(page - 1) })} className={secondaryButtonClass}>
                  Previous
                </button>
                <span>
                  Page {page} of {pages}
                </span>
                <button type="button" disabled={page >= pages} onClick={() => update({ page: String(page + 1) })} className={secondaryButtonClass}>
                  Next
                </button>
              </nav>
            )}
          </>
        )}
      </div>
    </div>
  );
}

function HitScores({ hit }: { hit: SearchHit }) {
  return (
    <div className="mt-2 flex flex-wrap gap-1.5">
      {hit.similarity !== null && <Badge tone="teal">similarity {hit.similarity.toFixed(2)}</Badge>}
      {hit.vector_rank !== null && <Badge>vector #{hit.vector_rank}</Badge>}
      {hit.keyword_rank !== null && <Badge>keyword #{hit.keyword_rank}</Badge>}
    </div>
  );
}
