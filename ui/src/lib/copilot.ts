// File: ui/src/lib/copilot.ts
// Purpose: The words of the copilot panel that depend on the data. Kept apart from the drawing, so they can be tested.

import type { CaseExplanation } from "@/api/engine/copilot";

type Claim = CaseExplanation["claims"][number];

/** How many values were checked, in words. Example: "All 7 values match the stored records". */
export function groundingSummary(claims: readonly Claim[]): string {
  const verified = claims.filter((claim) => claim.verified).length;
  if (claims.length === 0) {
    return "No stored values are shown";
  }
  if (verified < claims.length) {
    return `${verified} of ${claims.length} values match the stored records`;
  }
  return claims.length === 1 ? "The 1 value matches the stored record" : `All ${claims.length} values match the stored records`;
}

/** Where the decision's score came from. A decision from before scores were labelled has none. */
export function scoreSource(source: CaseExplanation["score"]["source"]): string {
  if (source === "live") {
    return "Live score, made during the day";
  }
  return source === "day_close" ? "Score from the closed day" : "Not recorded";
}

/** The tables behind the values, in a reviewer's words. An unknown table keeps its own name. */
const TABLE_NAMES: Record<string, string> = {
  decisions: "The decision",
  case_reasons: "The account's facts at the time",
  traces: "The money trace",
  trace_holds: "Requests to other banks",
};

/** Names the record a value was read from. */
export function recordName(table: string): string {
  return TABLE_NAMES[table] ?? table;
}
