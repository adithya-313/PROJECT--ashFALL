// File: ui/src/live/stream.ts
// Purpose: Stream helpers for the live screen. The merge rule lives in the shared lib, and this module exposes it
// under a name the page can import from its own folder.

import { mergeStreamedDecisions } from "@/lib/live";

/** Merges a streamed decision into a list without duplicating payment ids. */
export function mergeDecision<T extends { payment_id: string }>(existing: ReadonlyArray<T>, incoming: T): T[] {
  return mergeStreamedDecisions(existing, incoming);
}
