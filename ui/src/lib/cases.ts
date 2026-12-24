// File: ui/src/lib/cases.ts
// Purpose: Pure helpers of the case screens: words for verdicts and label sources, the height of a queue bar, and
// the split of an account's payments into those drawn one by one and those folded into a circle.

/** The longest reason the API accepts. */
export const REASON_LIMIT = 1000;

/** The words for the two verdicts, as a reviewer would say them. */
const VERDICT_WORDS: Readonly<Record<string, string>> = {
  fraud: "Mule",
  not_fraud: "Genuine",
};

/** The words for where a label came from. */
const SOURCE_WORDS: Readonly<Record<string, string>> = {
  complaint: "Complaint",
  police_bulk: "Police list",
  registry: "Shared fraud list",
  analyst: "Reviewer",
};

/** The word for a verdict; an unknown value is shown as it came. */
export function verdictWord(verdict: string): string {
  return VERDICT_WORDS[verdict] ?? verdict;
}

/** The word for a label source; an unknown value is shown as it came. */
export function sourceWord(source: string): string {
  return SOURCE_WORDS[source] ?? source;
}

/**
 * The height of one bar of the queue strip, in percent of the strip.
 *
 * @param harmPaise The waiting harm of the case.
 * @param largestPaise The largest waiting harm in the strip.
 * @returns At least 4, so a small case can still be seen and clicked. Zero harm everywhere gives 4 for each.
 */
export function harmBarHeight(harmPaise: number, largestPaise: number): number {
  if (largestPaise <= 0) {
    return 4;
  }
  return Math.max(4, (harmPaise / largestPaise) * 100);
}

/** True when a typed reason may be sent: something other than spaces, and within the API's limit. */
export function reasonIsUsable(reason: string): boolean {
  const length = reason.trim().length;
  return length > 0 && length <= REASON_LIMIT;
}

/**
 * Chooses the payments drawn one by one. Payments the engine did not simply allow come first, because they are the
 * ones worth opening; the newest of each kind win.
 *
 * @param payments One side of an account's payments, newest first.
 * @param most How many may be drawn.
 * @returns The payments to draw, in the order they were given.
 */
export function paymentsToDraw<T extends { readonly decision: string }>(payments: readonly T[], most: number): T[] {
  const notable = payments.filter((payment) => payment.decision !== "allow");
  const ordinary = payments.filter((payment) => payment.decision === "allow");
  const chosen = new Set([...notable, ...ordinary].slice(0, most));
  return payments.filter((payment) => chosen.has(payment));
}
