// File: ui/src/components/states/EndpointBody.tsx
// Purpose: Draws whichever of the four shared states the endpoint hook reports, so every page handles loading,
// empty, unavailable and ready in exactly the same way.

import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { ReadyMarker } from "@/components/states/ReadyMarker";
import { Unavailable } from "@/components/states/Unavailable";
import type { EndpointState } from "@/hooks/useEndpoint";

/** Props of the endpoint body. */
interface EndpointBodyProps<T> {
  /** The state returned by useEndpoint. */
  readonly state: EndpointState<T>;
  /** What is being loaded, used in the loading sentence and the ready marker. */
  readonly label: string;
  /** Heading of the empty state. */
  readonly emptyTitle: string;
  /** Sentence of the empty state. */
  readonly emptyMessage: string;
  /** Counts the loaded items for the ready marker. */
  readonly countItems: (data: T) => number;
}

/** Draws the loading, empty, unavailable or ready state. */
export function EndpointBody<T>({
  state,
  label,
  emptyTitle,
  emptyMessage,
  countItems,
}: EndpointBodyProps<T>) {
  switch (state.kind) {
    case "loading":
      return <Loading label={label} />;
    case "empty":
      return <Empty title={emptyTitle} message={emptyMessage} />;
    case "unavailable":
      return <Unavailable />;
    case "ready":
      return <ReadyMarker label={label} count={countItems(state.data)} />;
  }
}
