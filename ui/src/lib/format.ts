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

/**
 * Formats an ISO timestamp as a readable date and time in Indian Standard Time.
 *
 * @param iso The ISO 8601 timestamp to format.
 * @returns For example "10 Sep 2026, 17:30 IST".
 */
export function formatIstDateTime(iso: string): string {
  const date = new Date(iso);
  return new Intl.DateTimeFormat("en-IN", {
    timeZone: "Asia/Kolkata",
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(date) + " IST";
}

/**
 * Formats an ISO timestamp as a readable date in Indian Standard Time.
 *
 * @param iso The ISO 8601 timestamp to format.
 * @returns For example "9 Oct 2026".
 */
const MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"] as const;

export function formatIstDate(iso: string): string {
  const date = new Date(iso);
  const parts = new Intl.DateTimeFormat("en-IN", {
    timeZone: "Asia/Kolkata",
    day: "numeric",
    month: "numeric",
    year: "numeric",
  }).formatToParts(date);
  const part = (type: Intl.DateTimeFormatPartTypes): string =>
    parts.find((item) => item.type === type)?.value ?? "";
  const monthIndex = Number(part("month")) - 1;
  return `${Number(part("day"))} ${MONTH_NAMES[monthIndex] ?? part("month")} ${part("year")}`;
}
