import type { ReactNode } from "react";

import type { CardProduct } from "../lib/cards";
import { formatPrice } from "../lib/format";
import { Badge } from "./ui";

type Props = {
  product: CardProduct;
  /** Shown as `[id]`, matching the markers in an answer. */
  marker?: boolean;
  highlighted?: boolean;
  domId?: string;
  children?: ReactNode;
};

export function ProductCard({ product, marker = false, highlighted = false, domId, children }: Props) {
  return (
    <article
      id={domId}
      data-testid={`product-card-${product.id}`}
      className={`rounded-lg border bg-white p-3 text-sm shadow-sm transition ${
        highlighted ? "border-teal-500 ring-2 ring-teal-500/30" : "border-slate-200"
      }`}
    >
      <div className="flex items-start justify-between gap-2">
        <h3 className="font-medium leading-snug text-slate-900">
          {marker && <span className="mr-1 font-mono text-teal-700">[{product.id}]</span>}
          {product.title}
        </h3>
        {product.verified ? <Badge tone="green">✓ Verified</Badge> : <Badge>Unverified</Badge>}
      </div>
      <p className="mt-0.5 text-xs text-slate-500">{product.category}</p>
      <p className="mt-2 text-slate-700">
        {product.supplierName}
        {product.supplierCity && <span className="text-slate-500"> · {product.supplierCity}</span>}
        {product.rating !== null && <span className="text-slate-500"> · ★ {product.rating.toFixed(1)}</span>}
      </p>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1">
        <span className="font-semibold text-slate-900">{formatPrice(product.price)}</span>
        <span className="text-slate-600">MOQ {product.moq ?? "not listed"}</span>
      </div>
      {children}
    </article>
  );
}
