// File: ui/src/lib/live.ts
// Purpose: Pure helpers for the live decisions screen: log-scale mapping for dot size, counting over-limit and
// unrecorded decisions, merging streamed decisions without duplicates, contribution signing and stage grouping
// for display. Keeping these pure lets Vitest prove them without rendering.

/** Maps an amount to a dot radius on a log scale, clamped to a readable range. */
export function amountDotRadius(amountPaise: number): number {
  const amount = Math.max(1, amountPaise / 100);
  const scaled = Math.log10(amount + 1) * 3.5;
  return Math.min(14, Math.max(4, scaled));
}

/** Counts plotted points whose measured stage time is strictly above the 100 ms limit. */
export function countOverLimit(points: ReadonlyArray<{ measured: number | null }>): number {
  return points.reduce((count, point) => (point.measured !== null && point.measured > 100 ? count + 1 : count), 0);
}

/** Counts decisions whose measured stage time is null. */
export function countNotRecorded(decisions: ReadonlyArray<{ measured_stage_ms: number | null }>): number {
  return decisions.reduce((count, decision) => (decision.measured_stage_ms === null ? count + 1 : count), 0);
}

/** Merges a streamed decision into a list, keeping the first occurrence of each payment id. */
export function mergeStreamedDecisions<T extends { payment_id: string }>(
  existing: ReadonlyArray<T>,
  incoming: T,
): T[] {
  if (existing.some((item) => item.payment_id === incoming.payment_id)) {
    return [...existing];
  }
  return [incoming, ...existing];
}

/** Signs a contribution for display: positive means towards hold, negative towards allow. */
export function signedContribution(value: number): number {
  return value;
}

/** Sorts contributions by absolute value, largest first. */
export function sortContributionsByMagnitude<T extends { contribution: number }>(items: ReadonlyArray<T>): T[] {
  return [...items].sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
}

/** Groups a stage name into the display bucket used by the time bar. */
export function stageDisplayGroup(name: string, waiting: ReadonlySet<string>): "waiting" | "own" {
  return waiting.has(name) ? "waiting" : "own";
}

/** Returns the stages in run order with their display group, for the time bar legend. */
export function stageDisplayList(
  stages: ReadonlyArray<{ name: string; ms: number }>,
  waiting: ReadonlySet<string>,
): Array<{ name: string; ms: number; group: "waiting" | "own" }> {
  return stages.map((stage) => ({ ...stage, group: stageDisplayGroup(stage.name, waiting) }));
}

/** Formats an IST event time as HH:MM:SS for an aria label. */
export function formatTimeLabel(eventTime: string): string {
  const date = new Date(eventTime);
  return new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Kolkata",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).format(date);
}

/** Maps a raw score to a horizontal position on a log scale from 0.001 to 1. */
export function logScalePosition(value: number, min: number, max: number): number {
  const clamped = Math.min(max, Math.max(min, value));
  const numerator = Math.log(clamped) - Math.log(min);
  const denominator = Math.log(max) - Math.log(min);
  return denominator === 0 ? 0 : numerator / denominator;
}