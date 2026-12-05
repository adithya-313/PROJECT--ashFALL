// File: ui/src/model/format.ts
// Purpose: The formatting rules the model page shares: the comparison metric order, the fraction/hours display,
// and the SHA-256 shortening. Every value comes from the saved file; nothing here invents a number.

/** True when a string looks like a full SHA-256 hex digest. */
export function isSha256(value: unknown): value is string {
  return typeof value === "string" && /^[0-9a-fA-F]{64}$/.test(value);
}

/** The first 12 characters of a digest, which is what the page shows. */
export function shortSha(value: string): string {
  return value.slice(0, 12);
}

/** The five comparison metrics, in the order the comparison table shows its columns. */
export const COMPARISON_METRICS = [
  "recall_at_capacity",
  "genuine_restriction_rate",
  "median_time_to_detection_hours",
  "yield_measured",
  "yield_reweighted",
] as const;

/** One stored metric: its median, its p10 and p90, its unit, and how many worlds it covers. */
export type MetricPoint = {
  median?: unknown;
  p10?: unknown;
  p90?: unknown;
  unit?: unknown;
  world_count?: unknown;
};

/** Formats one stored value in its own unit: a fraction as a percentage with one decimal, hours with " h". */
export function formatMetric(value: unknown, unit: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "—";
  }
  if (unit === "fraction") {
    return `${(value * 100).toFixed(1)}%`;
  }
  if (unit === "hours") {
    return `${value.toFixed(1)} h`;
  }
  return String(value);
}

/** Formats a metric's p10–p90 pair in the same format as its median. */
export function formatRange(point: MetricPoint): string {
  return `${formatMetric(point.p10, point.unit)}–${formatMetric(point.p90, point.unit)}`;
}
