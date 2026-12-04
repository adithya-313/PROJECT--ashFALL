// File: ui/src/lib/format.ts
// Purpose: Formats the two quantities every console screen shows: money in paise as rupees with Indian grouping,
// and stage timings in milliseconds with one decimal. Amounts are never rounded to whole rupees, so a payment of
// one paisa still reads as a real amount.

/**
 * Formats an amount of paise as rupees, always with two decimals.
 *
 * @param paise The amount in paise (1 rupee = 100 paise).
 * @returns For example "₹12,34,567.89", using the Indian digit grouping.
 */
export function formatRupees(paise: number): string {
  const rupees = paise / 100;
  return `₹${new Intl.NumberFormat("en-IN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(rupees)}`;
}

/**
 * Formats a duration in milliseconds with exactly one decimal place.
 *
 * @param milliseconds The duration, for example 46.75.
 * @returns For example "46.8 ms".
 */
export function formatMilliseconds(milliseconds: number): string {
  return `${milliseconds.toFixed(1)} ms`;
}
