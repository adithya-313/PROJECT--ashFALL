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
 * Formats the time between now and an expiry as a short relative phrase.
 *
 * @param expires The expiry timestamp, as an ISO string or a Date.
 * @param now The current time, as an ISO string or a Date.
 * @returns For example "in 29 d", "in 6 h" or "released 2 d ago".
 */
export function formatRelative(expires: string | Date, now: string | Date): string {
  const expiryDate = expires instanceof Date ? expires : new Date(expires);
  const nowDate = now instanceof Date ? now : new Date(now);
  const diffMs = expiryDate.getTime() - nowDate.getTime();
  if (diffMs >= 0) {
    const hours = Math.ceil(diffMs / (60 * 60 * 1000));
    if (hours >= 24) {
      return `in ${Math.floor(diffMs / (24 * 60 * 60 * 1000))} d`;
    }
    return `in ${Math.max(1, hours)} h`;
  }
  const days = Math.floor(-diffMs / (24 * 60 * 60 * 1000));
  return `released ${Math.max(1, days)} d ago`;
}
