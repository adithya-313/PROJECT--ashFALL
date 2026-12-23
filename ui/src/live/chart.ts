// File: ui/src/live/chart.ts
// Purpose: The one scale of the time chart. The canvas drawing and the buttons over held dots both place a decision
// with these functions and the same measured width, so a button always sits on its dot.

/** The chart's height in CSS pixels. */
export const CHART_HEIGHT = 286;

/** Room kept at the left for the axis numbers and at the right and bottom for text. */
export const PAD = { left: 36, right: 12, top: 18, bottom: 26 };

/** The log axis runs over this range of milliseconds; values outside are drawn on the edge. */
const MIN_MS = 0.5;
const MAX_MS = 200;

/** Maps an event time to a horizontal position inside a chart of this width. */
export function timeToX(timeMs: number, startMs: number, endMs: number, width: number): number {
  const span = Math.max(1, endMs - startMs);
  return PAD.left + ((timeMs - startMs) / span) * (width - PAD.left - PAD.right);
}

/** Maps a measured stage time to a vertical position on the log axis. */
export function stageToY(value: number): number {
  const clamped = Math.min(MAX_MS, Math.max(MIN_MS, value));
  const fraction = Math.log(clamped / MIN_MS) / Math.log(MAX_MS / MIN_MS);
  return CHART_HEIGHT - PAD.bottom - fraction * (CHART_HEIGHT - PAD.top - PAD.bottom);
}
