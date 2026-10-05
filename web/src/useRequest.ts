import { useCallback, useEffect, useRef, useState } from "react";

export type RequestState<T> =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "done"; data: T }
  | { status: "failed"; message: string };

/**
 * Runs one request at a time and keeps its state.
 *
 * Starting a new request cancels the one before it, so a slow answer to an
 * old question can never overwrite the answer to a newer one.
 */
export function useRequest<T>(): [RequestState<T>, (call: (signal: AbortSignal) => Promise<T>) => void] {
  const [state, setState] = useState<RequestState<T>>({ status: "idle" });
  const controller = useRef<AbortController | null>(null);

  const run = useCallback((call: (signal: AbortSignal) => Promise<T>) => {
    controller.current?.abort();
    const current = new AbortController();
    controller.current = current;
    setState({ status: "loading" });
    call(current.signal).then(
      (data) => {
        if (!current.signal.aborted) setState({ status: "done", data });
      },
      (error: unknown) => {
        if (current.signal.aborted) return;
        const message = error instanceof Error ? error.message : "Something went wrong.";
        setState({ status: "failed", message });
      },
    );
  }, []);

  // Leaving the page (or switching repository) cancels what is in flight.
  useEffect(() => () => controller.current?.abort(), []);

  return [state, run];
}
