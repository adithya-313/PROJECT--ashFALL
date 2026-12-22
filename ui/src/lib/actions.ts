// File: ui/src/lib/actions.ts
// Purpose: Pure helpers for the actions and approvals screens: grouping active action rows by the decision that
// produced them, turning held amounts into bar segment widths, and reading world-time expiry data. No clock is
// read here: every comparison uses the event times stored on the action rows.

import { formatIstDate } from "./format";

/** One group of action rows that came from the same decision. */
export interface LienGroup<T> {
  /** The decision that produced these rows. */
  readonly decision_id: number;
  /** The action rows of that decision, in the order they were given. */
  readonly items: readonly T[];
}

/**
 * Groups action rows by their decision id, keeping the order in which each decision first appears.
 *
 * @param actions The action rows to group, for example the active liens from GET /actions?status=active.
 * @returns One group per distinct decision id.
 */
export function groupLiensByDecision<T extends { readonly decision_id: number }>(
  actions: ReadonlyArray<T>,
): LienGroup<T>[] {
  const groups: LienGroup<T>[] = [];
  const indexByDecision = new Map<number, number>();
  for (const action of actions) {
    const existingIndex = indexByDecision.get(action.decision_id);
    if (existingIndex === undefined) {
      indexByDecision.set(action.decision_id, groups.length);
      groups.push({ decision_id: action.decision_id, items: [action] });
    } else {
      const group = groups[existingIndex];
      groups[existingIndex] = { decision_id: group.decision_id, items: [...group.items, action] };
    }
  }
  return groups;
}

/**
 * Turns held amounts into percentage widths of a balance bar. Each width is held divided by balance, so two
 * rows whose held amounts sum to the balance give widths that sum to 100.
 *
 * @param heldPaise The held amount of each segment, in paise.
 * @param balancePaise The account balance the bar represents, in paise.
 * @returns One percentage per segment. A zero or negative balance gives zeros.
 */
export function segmentWidths(heldPaise: ReadonlyArray<number>, balancePaise: number): number[] {
  if (balancePaise <= 0) {
    return heldPaise.map(() => 0);
  }
  return heldPaise.map((held) => (held / balancePaise) * 100);
}

/** Alias kept for callers that pass lien rows instead of bare amounts. */
export function lienSegmentWidths(
  heldPaise: ReadonlyArray<number>,
  balancePaise: number,
): number[] {
  return segmentWidths(heldPaise, balancePaise);
}
const ACTION_LABELS: Readonly<Record<string, string>> = {
  no_action: "No action",
  pre_payment_warning: "Pre-payment warning",
  short_payment_delay: "Short payment delay",
  hold_reported_amount: "Hold reported amount",
  lien_on_disputed_amount: "Lien on disputed amount",
  suspend_digital_services: "Suspend digital services",
  temporary_debit_hold_rbi_draft: "Temporary debit hold (RBI draft)",
  full_account_freeze: "Full account freeze",
};

const STATUS_LABELS: Readonly<Record<string, string>> = {
  active: "ACTIVE",
  pending_approval: "NEEDS APPROVAL",
  released: "RELEASED",
  rejected: "REJECTED",
  expired: "EXPIRED",
};

const DAY_MS = 24 * 60 * 60 * 1000;

/** The expiry fields shared by an action row and an action detail. */
export interface ExpiryRow {
  readonly status: string;
  readonly decided_at: string;
  readonly expires_at: string;
  readonly released_at: string | null;
}

/**
 * Returns the length of an action in whole days, from its own decided_at to its own expires_at.
 *
 * @param decidedAt The decision time, as an ISO string.
 * @param expiresAt The expiry time, as an ISO string.
 * @returns The length in days, for example 30 or 1.
 */
export function actionLengthDays(decidedAt: string, expiresAt: string): number {
  const diff = Date.parse(expiresAt) - Date.parse(decidedAt);
  return Math.round(diff / DAY_MS);
}

/**
 * Returns the short tail of an account id that tells two accounts apart, for example "…_000006".
 *
 * @param accountId The full account id.
 * @returns The tail after the last underscore, or the whole id when it has no underscore.
 */
export function accountTail(accountId: string): string {
  const separator = accountId.lastIndexOf("_");
  if (separator === -1) return accountId;
  return `…_${accountId.slice(separator + 1)}`;
}

/**
 * Returns the EXPIRES text for one action row, using world (event) times only.
 *
 * @param row The action row with its status and stored times.
 * @returns For example "9 Oct 2026 · 30-day", "released 18 Sep 2026" or "not started".
 */
export function expiryLabel(row: ExpiryRow): string {
  if (row.status === "pending_approval" || row.status === "rejected") {
    return "not started";
  }
  if (row.status === "released" && row.released_at !== null) {
    return `released ${formatIstDate(row.released_at)}`;
  }
  const length = actionLengthDays(row.decided_at, row.expires_at);
  return `${formatIstDate(row.expires_at)} · ${length}-day`;
}

/**
 * Counts active actions whose expiry is within 24 hours after the newest decided_at in the list.
 *
 * @param rows The action rows currently in the list.
 * @returns The number of active actions that expire in that 24-hour world-time window.
 */
export function countExpiringSoon(rows: ReadonlyArray<ExpiryRow>): number {
  const decidedTimes = rows
    .map((row) => Date.parse(row.decided_at))
    .filter((time) => Number.isFinite(time));
  if (decidedTimes.length === 0) return 0;
  const newestDecided = Math.max(...decidedTimes);
  return rows.filter((row) => {
    if (row.status !== "active") return false;
    const expires = Date.parse(row.expires_at);
    if (!Number.isFinite(expires)) return false;
    return expires >= newestDecided && expires - newestDecided <= DAY_MS;
  }).length;
}

/**
 * Returns the mockup wording for one action key.
 *
 * @param action The action key from the console API.
 * @returns The plain-English label, for example "Lien on disputed amount".
 * @throws Error when the key is not one of the known actions.
 */
export function actionLabel(action: string): string {
  const label = ACTION_LABELS[action];
  if (label === undefined) {
    throw new Error(`unknown action key: ${action}`);
  }
  return label;
}

/**
 * Returns the mockup wording for one action status.
 *
 * @param status The status key from the console API.
 * @returns The uppercase label, for example "NEEDS APPROVAL".
 * @throws Error when the key is not one of the known statuses.
 */
export function statusLabel(status: string): string {
  const label = STATUS_LABELS[status];
  if (label === undefined) {
    throw new Error(`unknown status key: ${status}`);
  }
  return label;
}
