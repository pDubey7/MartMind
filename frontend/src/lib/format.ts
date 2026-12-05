const inr = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  minimumFractionDigits: 2,
});

/** Prices arrive as decimal strings (or numbers) from the API. */
export function formatPrice(price: string | number | null | undefined): string {
  if (price === null || price === undefined || price === "") return "Price not listed";
  const value = typeof price === "number" ? price : Number(price);
  return Number.isFinite(value) ? `${inr.format(value)} / unit` : "Price not listed";
}

export function formatMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return "–";
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}
