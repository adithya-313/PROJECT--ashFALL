// File: ui/src/live/chart.ts
// Purpose: Pure helpers for the measured-stage chart: axis mapping and the canvas drawing inputs. Keeping the
// mapping here lets the canvas component stay small and testable.

import { amountDotRadius, logScalePosition } from "@/lib/live";

/** Maps an event time to a horizontal canvas coordinate. */
export function timeToX(eventTime: string, minTime: number, maxTime: number, width: number): number {
  const span = Math.max(1, maxTime - minTime);
  return ((new Date(eventTime).getTime() - minTime) / span) * (width - 40) + 20;
}

/** Maps a measured stage time to a vertical canvas coordinate on a log scale 0.5-200 ms. */
export function stageToY(value: number, height: number, _limit: number): number {
  void _limit;
  const min = 0.5;
  const max = 200;
  const clamped = Math.min(max, Math.max(min, value));
  const logMin = Math.log10(min);
  const logMax = Math.log10(max);
  const pos = (Math.log10(clamped) - logMin) / (logMax - logMin);
  return height - 20 - pos * (height - 40);
}

/** Re-exports the shared dot-size helper under a chart-friendly name. */
export function dotRadius(amountPaise: number): number {
  return amountDotRadius(amountPaise);
}

/** Re-exports the shared log-scale helper for the score bar. */
export function scorePosition(value: number, min: number, max: number): number {
  return logScalePosition(value, min, max);
}
