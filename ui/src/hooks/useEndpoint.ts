// File: ui/src/hooks/useEndpoint.ts
// Purpose: The one way a page loads an endpoint. It keeps the four states every screen shares (loading, empty,
// unavailable, ready), and it never keeps old numbers: both a new request and a failure drop the previous data, so
// a screen can never show a stale figure as if it were live.

import { useEffect, useReducer, useRef } from "react";

/** What a page knows while it loads one endpoint. */
export type EndpointState<T> =
  | { readonly kind: "loading" }
  | { readonly kind: "empty" }
  | { readonly kind: "unavailable" }
  | { readonly kind: "ready"; readonly data: T };

/** The three things that can happen to one request. */
export type EndpointEvent<T> =
  | { readonly type: "load" }
  | { readonly type: "success"; readonly data: T; readonly empty: boolean }
  | { readonly type: "failure" };

/**
 * Advances the endpoint state. Exported so its clearing rule is tested directly, without rendering a component.
 *
 * @param state The current state.
 * @param event The request event.
 * @returns The next state. "failure" carries no data, so old numbers cannot survive an error.
 */
export function endpointReducer<T>(state: EndpointState<T>, event: EndpointEvent<T>): EndpointState<T> {
  switch (event.type) {
    case "load":
      // Keeping the same object while a request is already loading avoids a pointless state update.
      return state.kind === "loading" ? state : { kind: "loading" };
    case "success":
      return event.empty ? { kind: "empty" } : { kind: "ready", data: event.data };
    case "failure":
      return { kind: "unavailable" };
  }
}

/** One request a page makes: what identifies it, how to load it and when its answer counts as empty. */
export interface EndpointRequest<T> {
  /** Changes whenever the request should run again (for example the bank or account id). */
  readonly key: string;
  /** Loads the endpoint; the signal aborts the request when the page unmounts or the key changes. */
  readonly load: (signal: AbortSignal) => Promise<T>;
  /** Says whether a successful answer carries nothing to show. */
  readonly isEmpty: (data: T) => boolean;
}

/**
 * Loads one endpoint and reports its state.
 *
 * @param request The key, loader and emptiness test. The loader runs when the key changes.
 * @returns The current endpoint state.
 */
export function useEndpoint<T>(request: EndpointRequest<T>): EndpointState<T> {
  const [state, dispatch] = useReducer(endpointReducer<T>, { kind: "loading" });
  const loadRef = useRef(request.load);
  const isEmptyRef = useRef(request.isEmpty);
  loadRef.current = request.load;
  isEmptyRef.current = request.isEmpty;

  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    dispatch({ type: "load" });
    loadRef
      .current(controller.signal)
      .then((data) => {
        if (!active) {
          return;
        }
        dispatch({ type: "success", data, empty: isEmptyRef.current(data) });
      })
      .catch((error: unknown) => {
        if (!active) {
          return;
        }
        if (error instanceof DOMException && error.name === "AbortError") {
          return;
        }
        dispatch({ type: "failure" });
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [request.key]);

  return state;
}
