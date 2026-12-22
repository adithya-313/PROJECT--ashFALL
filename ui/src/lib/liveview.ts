// File: ui/src/lib/liveview.ts
// Purpose: Pure rules of the Live screen, so Vitest can prove them: which stretch of time the chart shows, how the
// glass window on the 30-minute strip maps to it, which new rows wait while the pointer is on the list, what one
// what-if request carries, and safe IST clock text. Times are world times in milliseconds from the API's event_time.

/** The strip always covers this much time, ending at the newest decision. */
export const STRIP_MS = 30 * 60 * 1000;

/** The shortest stretch the glass window can zoom to. */
export const MIN_SPAN_MS = 10 * 1000;

/** The stretch of time the chart shows. */
export interface View {
  /** How long the stretch is. */
  readonly spanMs: number;
  /** When it ends; null follows the newest decision. */
  readonly endMs: number | null;
}

/** The glass window's place on the strip, as fractions of the strip's width. */
export interface Lens {
  readonly left: number;
  readonly width: number;
}

/** Keeps a number inside a range. */
function clamp(value: number, low: number, high: number): number {
  return Math.min(high, Math.max(low, value));
}

/** Where the glass window sits for a view. */
export function lensOf(view: View, newestMs: number): Lens {
  const width = clamp(view.spanMs / STRIP_MS, 0, 1);
  const right = 1 - (newestMs - (view.endMs ?? newestMs)) / STRIP_MS;
  return { left: clamp(right - width, 0, 1 - width), width };
}

/**
 * Builds a view from a wanted start and end, keeping it on the strip.
 *
 * @param startMs The wanted start.
 * @param endMs The wanted end.
 * @param newestMs The newest decision's time, which is the strip's right edge.
 * @returns A view that follows live when its end reaches the newest decision.
 */
export function viewBetween(startMs: number, endMs: number, newestMs: number): View {
  const spanMs = clamp(endMs - startMs, MIN_SPAN_MS, STRIP_MS);
  const end = clamp(endMs, newestMs - STRIP_MS + spanMs, newestMs);
  return { spanMs, endMs: end >= newestMs ? null : end };
}

/**
 * Moves or resizes a view by a drag on the glass window.
 *
 * @param view The view when the drag began.
 * @param part What is dragged: the whole window, its left edge or its right edge.
 * @param deltaMs How far the pointer has moved, in strip time.
 * @param newestMs The newest decision's time.
 */
export function dragView(view: View, part: "move" | "start" | "end", deltaMs: number, newestMs: number): View {
  const end = view.endMs ?? newestMs;
  const start = end - view.spanMs;
  if (part === "start") {
    return viewBetween(Math.min(start + deltaMs, end - MIN_SPAN_MS), end, newestMs);
  }
  if (part === "end") {
    return viewBetween(start, Math.max(end + deltaMs, start + MIN_SPAN_MS), newestMs);
  }
  const moved = clamp(end + deltaMs, newestMs - STRIP_MS + view.spanMs, newestMs);
  return viewBetween(moved - view.spanMs, moved, newestMs);
}

/**
 * Splits a newest-first list into the rows to show and the number of newer rows waiting.
 *
 * @param items The list, newest first.
 * @param frozen The payment ids showing when the pointer arrived, or null when it is not on the list.
 */
export function holdBack<T extends { payment_id: string }>(
  items: readonly T[],
  frozen: ReadonlySet<string> | null,
): { shown: readonly T[]; waiting: number } {
  if (frozen === null) {
    return { shown: items, waiting: 0 };
  }
  const first = items.findIndex((item) => frozen.has(item.payment_id));
  const waiting = first === -1 ? items.length : first;
  return { shown: items.slice(waiting), waiting };
}

/** The body of one what-if request. */
export interface WhatIfRequestBody {
  changes: Record<string, unknown>;
  model_unavailable: boolean;
}

/** The switch that stands for the model server failing rather than for a feature. */
export const MODEL_DOWN_SWITCH = "model_server_down";

/**
 * Builds one what-if request from every switch that is on, so their effects are replayed together.
 *
 * @param switches The names of the switches that are on.
 * @returns The request, or null when none is on. A balance switch sends 0; the other feature switches send false.
 */
export function whatIfRequest(switches: ReadonlySet<string>): WhatIfRequestBody | null {
  if (switches.size === 0) {
    return null;
  }
  const changes: Record<string, unknown> = {};
  for (const feature of switches) {
    if (feature !== MODEL_DOWN_SWITCH) {
      changes[feature] = feature === "current_balance_paise" ? 0 : false;
    }
  }
  return { changes, model_unavailable: switches.has(MODEL_DOWN_SWITCH) };
}

/** HH:MM:SS in IST, or a dash when there is no usable time. */
export function clockIst(time: string | number | null | undefined): string {
  const date = new Date(time ?? Number.NaN);
  if (Number.isNaN(date.getTime())) {
    return "—";
  }
  return new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Kolkata",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).format(date);
}
