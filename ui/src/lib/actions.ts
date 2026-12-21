// File: ui/src/lib/actions.ts
// Purpose: Pure helpers for the actions and approvals screens: grouping active action rows by the decision that
// produced them, and turning held amounts into bar segment widths. No number is recomputed here except the bar
// widths, which are held divided by balance.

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
