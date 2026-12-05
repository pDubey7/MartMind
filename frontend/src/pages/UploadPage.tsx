import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router";

import { api, unwrap, type ImageIngestResponse, type Supplier } from "../api/client";
import { Badge, ErrorBanner, PageHeader, Spinner, buttonClass, inputClass, secondaryButtonClass } from "../components/ui";
import { formatPrice } from "../lib/format";
import { useQuery } from "../lib/useQuery";
import { ACCEPTED_TYPES, precheck, uploadListing, uploadProblem, type Uploader, type UploadProblem } from "../lib/upload";

type Phase = { kind: "idle" } | { kind: "uploading"; progress: number } | { kind: "extracting" };

export function UploadPage({ uploader = uploadListing }: { uploader?: Uploader }) {
  const supplierQuery = useQuery("suppliers", () =>
    unwrap(api.GET("/suppliers", { params: { query: { limit: 100 } } })).then((page) => page.items),
  );
  const suppliers: Supplier[] | null = supplierQuery.data ?? null;
  const suppliersError = supplierQuery.error;
  const [supplierId, setSupplierId] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [hint, setHint] = useState("");
  const [moq, setMoq] = useState("");
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [result, setResult] = useState<ImageIngestResponse | null>(null);
  const [problem, setProblem] = useState<UploadProblem | null>(null);
  const [error, setError] = useState<unknown>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => () => abort.current?.abort(), []);

  const preview = useMemo(() => (file && URL.createObjectURL ? URL.createObjectURL(file) : null), [file]);
  useEffect(
    () => () => {
      if (preview) URL.revokeObjectURL(preview);
    },
    [preview],
  );

  const choose = (picked: File | null) => {
    setFile(picked);
    setResult(null);
    setError(null);
    setProblem(picked ? precheck(picked) : null);
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!file || !supplierId) return;
    const early = precheck(file);
    if (early) return setProblem(early);
    setResult(null);
    setProblem(null);
    setError(null);
    setPhase({ kind: "uploading", progress: 0 });
    abort.current = new AbortController();
    try {
      const response = await uploader(
        { file, supplierId: Number(supplierId), hint, moq: moq ? Number(moq) : undefined },
        (fraction) => setPhase(fraction >= 1 ? { kind: "extracting" } : { kind: "uploading", progress: fraction }),
        abort.current.signal,
      );
      setResult(response);
    } catch (cause) {
      if (cause instanceof DOMException && cause.name === "AbortError") return;
      const known = uploadProblem(cause);
      if (known) setProblem(known);
      else setError(cause);
    } finally {
      setPhase({ kind: "idle" });
    }
  };

  const busy = phase.kind !== "idle";

  return (
    <div className="mx-auto max-w-4xl">
      <PageHeader title="Upload a listing image">
        A vision model extracts the title, category, specs, price and MOQ. Confident extractions are published; the rest
        go to the drafts queue for review.
      </PageHeader>
      <div className="grid gap-5 md:grid-cols-2">
        <form onSubmit={submit} className="space-y-4 rounded-xl border border-slate-200 bg-white p-4">
          <div>
            <label htmlFor="supplier" className="block text-sm font-medium">
              Supplier
            </label>
            {suppliersError ? (
              <ErrorBanner error={suppliersError} />
            ) : (
              <select
                id="supplier"
                value={supplierId}
                onChange={(e) => setSupplierId(e.target.value)}
                disabled={!suppliers || busy}
                className={inputClass}
              >
                <option value="">{suppliers ? "Choose a supplier…" : "Loading suppliers…"}</option>
                {suppliers?.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name}
                    {s.city ? ` (${s.city})` : ""}
                  </option>
                ))}
              </select>
            )}
          </div>
          <div>
            <label htmlFor="image" className="block text-sm font-medium">
              Listing image
            </label>
            <input
              id="image"
              type="file"
              accept={ACCEPTED_TYPES.join(",")}
              disabled={busy}
              onChange={(e) => choose(e.target.files?.[0] ?? null)}
              className="mt-1 block w-full text-sm file:mr-3 file:rounded-md file:border-0 file:bg-teal-50 file:px-3 file:py-2 file:text-teal-800"
            />
            <p className="mt-1 text-xs text-slate-500">JPEG, PNG, WebP or GIF, up to 10 MB.</p>
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="hint" className="block text-xs font-medium text-slate-600">
                Hint for the model (optional)
              </label>
              <input id="hint" value={hint} onChange={(e) => setHint(e.target.value)} className={inputClass} disabled={busy} />
            </div>
            <div>
              <label htmlFor="moq" className="block text-xs font-medium text-slate-600">
                MOQ override (optional)
              </label>
              <input
                id="moq"
                type="number"
                min={1}
                value={moq}
                onChange={(e) => setMoq(e.target.value)}
                className={inputClass}
                disabled={busy}
              />
            </div>
          </div>
          <div className="flex items-center gap-3">
            <button type="submit" disabled={!file || !supplierId || busy || !!(file && precheck(file))} className={buttonClass}>
              {busy && <Spinner />} Extract & save
            </button>
            {busy && (
              <button type="button" onClick={() => abort.current?.abort()} className={secondaryButtonClass}>
                Cancel
              </button>
            )}
          </div>
          {phase.kind === "uploading" && (
            <div aria-live="polite">
              <p className="text-xs text-slate-600">Uploading… {Math.round(phase.progress * 100)}%</p>
              <div className="mt-1 h-1.5 rounded bg-slate-200">
                <div className="h-1.5 rounded bg-teal-600" style={{ width: `${phase.progress * 100}%` }} />
              </div>
            </div>
          )}
          {phase.kind === "extracting" && (
            <p aria-live="polite" className="flex items-center gap-2 text-sm text-slate-600">
              <Spinner /> Extracting attributes with the vision model (usually 5–15 s)…
            </p>
          )}
          {problem && <ProblemBanner problem={problem} />}
          {!!error && <ErrorBanner error={error} />}
        </form>

        <div className="space-y-4">
          {preview && (
            <img src={preview} alt="Selected listing" className="max-h-72 w-full rounded-xl border border-slate-200 bg-white object-contain" />
          )}
          {result && <ExtractionResult result={result} />}
        </div>
      </div>
    </div>
  );
}

function ProblemBanner({ problem }: { problem: UploadProblem }) {
  return (
    <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800">
      <p className="font-semibold">{problem.title}</p>
      <p className="mt-0.5">{problem.message}</p>
      {problem.existing && (
        <p className="mt-1">
          {problem.existing.status === "draft" ? (
            <Link to={`/drafts?focus=${problem.existing.id}`} className="font-medium underline">
              Open draft #{problem.existing.id}
            </Link>
          ) : (
            <Link to={`/catalog?product=${problem.existing.id}`} className="font-medium underline">
              View product #{problem.existing.id} in the catalog
            </Link>
          )}
        </p>
      )}
    </div>
  );
}

function ExtractionResult({ result }: { result: ImageIngestResponse }) {
  const { product, extraction, category_mapping: mapping } = result;
  const draft = result.status === "draft";
  const rows: [string, string][] = [
    ["Title", product.title],
    [
      "Category",
      mapping.category
        ? `${mapping.category}${mapping.raw && mapping.raw !== mapping.category ? ` (model said “${mapping.raw}”, ${mapping.match} match)` : ""}`
        : `Uncategorized (model said “${mapping.raw || "nothing"}”)`,
    ],
    ["Price", formatPrice(product.price)],
    ["MOQ", product.moq ? `${product.moq}${result.moq_source ? ` (from ${result.moq_source})` : ""}` : "not listed"],
    ["Description", product.description ?? "–"],
  ];
  return (
    <section aria-label="Extraction result" className="rounded-xl border border-slate-200 bg-white p-4 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        {draft ? <Badge tone="amber">Draft — needs review</Badge> : <Badge tone="green">Published</Badge>}
        <span className="text-xs text-slate-500">
          confidence {extraction.confidence.toFixed(2)} · {result.chunks_indexed} chunks indexed · {result.model}
        </span>
      </div>
      {draft && result.review_reasons.length > 0 && (
        <ul className="mt-2 list-disc pl-5 text-amber-800">
          {result.review_reasons.map((reason) => (
            <li key={reason}>{reason}</li>
          ))}
        </ul>
      )}
      <dl className="mt-3 grid grid-cols-[7rem_1fr] gap-x-3 gap-y-1.5">
        {rows.map(([label, value]) => (
          <div key={label} className="contents">
            <dt className="text-slate-500">{label}</dt>
            <dd className="text-slate-900">{value}</dd>
          </div>
        ))}
        <dt className="text-slate-500">Specs</dt>
        <dd>
          {Object.keys(product.specs ?? {}).length === 0 ? (
            "–"
          ) : (
            <ul>
              {Object.entries(product.specs ?? {}).map(([key, value]) => (
                <li key={key}>
                  <span className="text-slate-500">{key.replace(/_/g, " ")}:</span> {String(value)}
                </li>
              ))}
            </ul>
          )}
        </dd>
      </dl>
      <p className="mt-4">
        {draft ? (
          <Link to={`/drafts?focus=${product.id}`} className={buttonClass}>
            Review draft #{product.id}
          </Link>
        ) : (
          <Link to={`/catalog?product=${product.id}`} className={secondaryButtonClass}>
            View in catalog
          </Link>
        )}
      </p>
    </section>
  );
}
