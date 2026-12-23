// File: ui/src/live/useLiveData.ts
// Purpose: Loads and keeps current everything the Live screen shows for one bank: decisions (/decisions), the held
// list, the readouts (/overview), the strip (/decision-counts), the thresholds (/model) and the live stream
// (/stream). If any read fails, every number is dropped, the screen says unavailable and the read is retried.

import { useEffect, useState } from "react";

import {
  fetchDecisionCounts,
  fetchDecisions,
  fetchModelPage,
  fetchOverview,
} from "@/api/engine/client";
import type { DecisionCountsResponse } from "@/api/engine/client";
import { mergeStreamedDecisions } from "@/lib/live";

import type { LiveDecision, LiveModel, LiveOverview } from "./types";

/** How often the readouts and the strip are read again while the stream is running. */
const REFRESH_MS = 5000;
/** How long to wait before trying again after a failed read. */
const RETRY_MS = 5000;
/** The most decisions the chart asks for; the API allows no more in one page. */
const CHART_LIMIT = 500;
/** Rows in the first page of the held list, and in each later one. */
export const HELD_FIRST = 8;
export const HELD_MORE = 10;
/** The strip's length and bar width. */
const STRIP_MINUTES = 30;
const STRIP_SLICE_SECONDS = 10;

/** Where the live stream stands. */
export type StreamState = "streaming" | "paused" | "unavailable";

/** The numbers that are read again on a timer. */
interface Numbers {
  readonly overview: LiveOverview;
  readonly counts: DecisionCountsResponse;
}

/** Adds older rows after the ones already there, skipping payments already listed. */
function append(existing: readonly LiveDecision[], older: readonly LiveDecision[]): LiveDecision[] {
  const known = new Set(existing.map((item) => item.payment_id));
  return [...existing, ...older.filter((item) => !known.has(item.payment_id))];
}

/**
 * Loads the Live screen's data for one bank. The caller remounts it (by key) when the bank changes.
 *
 * @param bank The bank.
 * @param windowSeconds The window the readouts cover.
 * @param paused True stops the stream and the timed reads, so the screen holds still.
 */
export function useLiveData(bank: string, windowSeconds: number, paused: boolean) {
  const [decisions, setDecisions] = useState<LiveDecision[]>([]);
  const [held, setHeld] = useState<LiveDecision[]>([]);
  const [model, setModel] = useState<LiveModel | null>(null);
  const [numbers, setNumbers] = useState<Numbers | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [connected, setConnected] = useState(true);
  const [moreError, setMoreError] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      fetchDecisions(bank, { limit: CHART_LIMIT }, controller.signal),
      fetchDecisions(bank, { decision: "hold", limit: HELD_FIRST }, controller.signal),
      fetchModelPage(controller.signal),
    ])
      .then(([all, holds, modelPage]) => {
        // The stream may have delivered newer rows already, so the page read is added after them.
        setDecisions((previous) => append(previous, (all.decisions ?? []) as LiveDecision[]));
        setHeld((previous) => append(previous, (holds.decisions ?? []) as LiveDecision[]));
        setModel(modelPage as unknown as LiveModel);
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setFailed(true);
        }
      });
    return () => controller.abort();
  }, [bank, attempt]);

  useEffect(() => {
    const controller = new AbortController();
    async function read(): Promise<void> {
      try {
        const [overview, counts] = await Promise.all([
          fetchOverview(bank, windowSeconds, controller.signal),
          fetchDecisionCounts(bank, STRIP_MINUTES, STRIP_SLICE_SECONDS, controller.signal),
        ]);
        if (!Array.isArray(counts.slices)) {
          throw new Error("The decision-counts answer carries no slices");
        }
        setNumbers({ overview: overview as LiveOverview, counts });
      } catch {
        if (!controller.signal.aborted) {
          setFailed(true);
        }
      }
    }
    void read();
    const timer = paused ? undefined : window.setInterval(() => void read(), REFRESH_MS);
    return () => {
      controller.abort();
      window.clearInterval(timer);
    };
  }, [bank, windowSeconds, paused, attempt]);

  // After a failure nothing old stays on screen; everything is read afresh a little later.
  useEffect(() => {
    if (!failed) {
      return;
    }
    setNumbers(null);
    setDecisions([]);
    setHeld([]);
    setModel(null);
    const timer = window.setTimeout(() => {
      setFailed(false);
      setAttempt((current) => current + 1);
    }, RETRY_MS);
    return () => window.clearTimeout(timer);
  }, [failed]);

  useEffect(() => {
    if (paused) {
      return;
    }
    const source = new EventSource(`/api/engine/v1/console/${encodeURIComponent(bank)}/stream`);
    source.onopen = () => setConnected(true);
    source.onerror = () => setConnected(false);
    source.addEventListener("decision", (event) => {
      let item: LiveDecision;
      try {
        item = JSON.parse((event as MessageEvent<string>).data) as LiveDecision;
      } catch (error) {
        // A broken event means the stream cannot be trusted, and the screen must say so.
        console.error("Unreadable decision event", error);
        setConnected(false);
        return;
      }
      setDecisions((previous) => mergeStreamedDecisions(previous, item));
      if (item.decision === "hold") {
        setHeld((previous) => mergeStreamedDecisions(previous, item));
      }
    });
    return () => source.close();
  }, [bank, paused]);

  /** Reads the next older page of held payments, using the last row's event time as the cursor. */
  function showMoreHeld(): void {
    const last = held[held.length - 1];
    if (last === undefined) {
      return;
    }
    setMoreError(false);
    fetchDecisions(bank, { decision: "hold", limit: HELD_MORE, before: last.event_time })
      .then((page) => setHeld((previous) => append(previous, (page.decisions ?? []) as LiveDecision[])))
      .catch(() => setMoreError(true));
  }

  let stream: StreamState = connected ? "streaming" : "unavailable";
  if (paused) {
    stream = "paused";
  }

  // Loaded means both the lists (marked by the model page) and the numbers have arrived.
  const loading = !failed && (model === null || numbers === null);
  return { decisions, held, model, numbers, failed, loading, stream, showMoreHeld, moreError };
}
