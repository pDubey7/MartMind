import { useEffect, useState } from "react";

import { api, unwrap } from "../api/client";

/** The fixed catalog taxonomy (GET /ingest/categories); empty until loaded. */
export function useCategories(): string[] {
  const [categories, setCategories] = useState<string[]>([]);
  useEffect(() => {
    let cancelled = false;
    unwrap(api.GET("/ingest/categories")).then(
      (list) => !cancelled && setCategories(list),
      () => undefined, // pages still work without the dropdown options
    );
    return () => {
      cancelled = true;
    };
  }, []);
  return categories;
}
