import type { Citation, Product } from "../api/client";

/** What a product card shows, from either a citation or a catalog product. */
export type CardProduct = {
  id: number;
  title: string;
  category: string;
  supplierName: string;
  supplierCity: string | null;
  verified: boolean;
  rating: number | null;
  price: string | number | null;
  moq: number | null;
};

export function fromCitation(c: Citation): CardProduct {
  return {
    id: c.product_id,
    title: c.product_title,
    category: c.category,
    supplierName: c.supplier_name,
    supplierCity: c.supplier_city ?? null,
    verified: c.supplier_verified,
    rating: c.supplier_rating ?? null,
    price: c.price ?? null,
    moq: c.moq ?? null,
  };
}

export function fromProduct(p: Product): CardProduct {
  return {
    id: p.id,
    title: p.title,
    category: p.category,
    supplierName: p.supplier.name,
    supplierCity: p.supplier.city ?? null,
    verified: p.supplier.verified ?? false,
    rating: p.supplier.rating ?? null,
    price: p.price ?? null,
    moq: p.moq ?? null,
  };
}
