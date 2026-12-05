import { useCallback, useEffect, useState } from "react";

type State<T> = { key: string | null; data?: T; error?: unknown };

/**
 * Minimal data loader. `key` identifies the request (null = don't load); when it
 * changes the fetcher runs again and stale responses are ignored. Loading is
 * derived (the stored result belongs to another key), so no state is set
 * synchronously inside the effect.
 */
export function useQuery<T>(key: string | null, fetcher: () => Promise<T>) {
  const [nonce, setNonce] = useState(0);
  const [state, setState] = useState<State<T>>({ key: null });
  const requestKey = key === null ? null : `${key}#${nonce}`;

  useEffect(() => {
    if (requestKey === null) return;
    let cancelled = false;
    fetcher().then(
      (data) => !cancelled && setState({ key: requestKey, data }),
      (error: unknown) => !cancelled && setState({ key: requestKey, error }),
    );
    return () => {
      cancelled = true;
    };
    // `key` must capture everything the fetcher depends on.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [requestKey]);

  const current = requestKey !== null && state.key === requestKey;
  const reload = useCallback(() => setNonce((n) => n + 1), []);
  return {
    data: current ? state.data : undefined,
    error: current ? state.error : undefined,
    loading: requestKey !== null && !current,
    reload,
  };
}
