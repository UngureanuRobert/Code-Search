import type { ReactNode } from "react";

import type { RequestState } from "../useRequest";

interface Props<T> {
  state: RequestState<T>;
  /** Said while waiting. */
  waiting: string;
  children: (data: T) => ReactNode;
}

/** Draws whichever of the four states a request is in. */
export function Status<T>({ state, waiting, children }: Props<T>) {
  switch (state.status) {
    case "idle":
      return null;
    case "loading":
      return (
        <p className="notice" role="status">
          {waiting}
        </p>
      );
    case "failed":
      return (
        <p className="notice error" role="alert">
          {state.message}
        </p>
      );
    case "done":
      return <>{children(state.data)}</>;
  }
}
