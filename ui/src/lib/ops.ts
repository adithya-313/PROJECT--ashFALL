// File: ui/src/lib/ops.ts
// Purpose: The words and the small sums of the Ops page. Everything is worked out from the committed load report.

import type { OpsResponse } from "@/api/engine/ops";

export type LoadReport = NonNullable<OpsResponse["report"]>;
export type LoadConfiguration = LoadReport["configurations"][number];
export type LoadStep = LoadConfiguration["steps"][number];
export type AnswerCounts = LoadStep["answers"];
export type LagLine = LoadConfiguration["lag"][number];

/** What ran in a configuration, for a reader who has never seen its name. */
export function configurationLabel(configuration: LoadConfiguration): string {
  if (configuration.with_live_facts) {
    return "Everything: plus tracer and live scoring";
  }
  return configuration.with_pipeline ? "Plus pipeline and day close" : "Decisions alone";
}

/**
 * A part of a whole in percent. A part that is not everything is never shown as 100 %, and one that is something is
 * never shown as 0 %. Example: 2,399 of 2,400 gives "99.9%", not "100%".
 */
export function share(part: number, whole: number): string {
  if (whole === 0) {
    return "—";
  }
  const percent = (part / whole) * 100;
  if (part < whole && percent > 99.9) {
    return "99.9%";
  }
  if (part > 0 && percent < 0.1) {
    return "0.1%";
  }
  return `${percent.toFixed(Number.isInteger(percent) ? 0 : 1)}%`;
}

/** How long a bar for a time is, in percent of the space, which ends at twice the budget. Longer times stay inside. */
export function timeBar(milliseconds: number, budget: number): number {
  return Math.min((milliseconds / (2 * budget)) * 100, 100);
}

/** The highest value of a chart with its unit. Example: (12.34, "s") gives "12.3 s"; a chart without points "—". */
export function lagValue(line: LagLine): string {
  if (line.highest === null) {
    return "—";
  }
  if (line.unit === "s") {
    return line.highest < 1 ? `${Math.round(line.highest * 1000)} ms` : `${line.highest.toFixed(1)} s`;
  }
  return Math.round(line.highest).toLocaleString("en-IN");
}
