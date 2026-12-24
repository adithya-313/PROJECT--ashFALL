// File: ui/src/lib/trace.ts
// Purpose: Turns one stored trace into the boxes and arrows of the picture: which box a payment starts and ends at, and
// where each box stands. Every amount is a stored one picked for the chosen rule; nothing is added up here.

import type { TraceDetailResponse } from "@/api/engine/traces";
import { formatRupees } from "@/lib/format";

/** The two allocation rules. The API stores every amount under both. */
export type Rule = "fifo" | "proportional";

export type TraceHop = TraceDetailResponse["hops"][number];
export type TraceAccount = TraceDetailResponse["accounts"][number];
export type TraceHold = TraceDetailResponse["holds"][number];
export type TraceProposal = TraceDetailResponse["proposals"][number];
type Amounts = TraceAccount["present"];

/** Where the money ended when it did not stay in an account. */
export type StopKind = "shop" | "cash_out" | "other_bank" | "refunded" | "not_followed";

/** One box. Positions are in the picture's own units, from its top left corner. */
export type TraceBox = {
  readonly id: string;
  readonly x: number;
  readonly y: number;
} & (
  | { readonly kind: "source"; readonly title: string; readonly note: string }
  | { readonly kind: "account"; readonly account: TraceAccount; readonly proposal: TraceProposal | null }
  | { readonly kind: "stop"; readonly stop: StopKind; readonly bankId: string | null; readonly hops: readonly TraceHop[]; readonly holds: readonly TraceHold[] }
);

/** One arrow: every payment between the same two boxes. */
export interface TraceArrow {
  readonly id: string;
  readonly from: string;
  readonly to: string;
  readonly hops: readonly TraceHop[];
}

export interface TracePicture {
  readonly boxes: readonly TraceBox[];
  readonly arrows: readonly TraceArrow[];
  /** The area that belongs to this bank, drawn as a frame; null when the money passed straight through. */
  readonly frame: { readonly x: number; readonly y: number; readonly width: number; readonly height: number } | null;
  readonly columns: number;
  /** The height of everything, and the line below all boxes on which money runs back to an earlier account. */
  readonly height: number;
  readonly floor: number;
}

export const BOX_WIDTH = 178;
export const BOX_HEIGHT = 86;
const COLUMN = 278;
const ROW = 118;
const FRAME_PAD = 20;
const FRAME_HEAD = 44;
/** Room below the boxes for payments that run back to an earlier account. */
const BACK_ROOM = 40;

/** The stored amount under one rule. */
export function amountOf(amounts: Amounts, rule: Rule): number {
  return rule === "fifo" ? amounts.fifo_paise : amounts.proportional_paise;
}

/** Says where a payment comes from when that is not an account the trace followed. */
function sourceOf(hop: TraceHop, trace: TraceDetailResponse): { id: string; title: string; note: string } {
  if (hop.from_account !== null) {
    return { id: `source:${hop.from_account}`, title: hop.from_account, note: "The victim" };
  }
  if (trace.from_bank_id !== null) {
    return { id: "source", title: trace.from_bank_id, note: "Asked for a hold" };
  }
  return { id: "source", title: "Another bank", note: "The victim's payment" };
}

/** Groups items by a key, keeping the order in which each key first appears. */
function groupBy<T>(items: readonly T[], keyOf: (item: T) => string): Map<string, T[]> {
  const groups = new Map<string, T[]>();
  for (const item of items) {
    const key = keyOf(item);
    const group = groups.get(key);
    if (group === undefined) {
      groups.set(key, [item]);
    } else {
      group.push(item);
    }
  }
  return groups;
}

/**
 * Places the trace: where the money came from on the left, this bank's accounts in the middle, one column per payment
 * further from the victim, and everything that left on the right.
 *
 * @param trace A finished trace.
 * @returns The boxes, the arrows and the frame around this bank's accounts.
 */
export function drawTrace(trace: TraceDetailResponse): TracePicture {
  const followed = new Set(trace.accounts.map((account) => account.account_id));
  const sources = new Map<string, { id: string; title: string; note: string }>();

  function startOf(hop: TraceHop): string {
    if (hop.from_account !== null && followed.has(hop.from_account)) {
      return `account:${hop.from_account}`;
    }
    const source = sourceOf(hop, trace);
    sources.set(source.id, source);
    return source.id;
  }

  function endOf(hop: TraceHop): string {
    if (hop.kind === "account" && hop.to_account !== null) {
      return `account:${hop.to_account}`;
    }
    // One box per origin and kind, so an arrow never has to cross the whole picture to reach a shared box.
    return `${hop.kind}:${hop.kind === "other_bank" ? (hop.to_bank_id ?? "") : ""}:${startOf(hop)}`;
  }

  const arrows: TraceArrow[] = [...groupBy(trace.hops, (hop) => `${startOf(hop)}>${endOf(hop)}`)].map(([id, hops]) => ({
    id,
    from: startOf(hops[0]),
    to: endOf(hops[0]),
    hops,
  }));

  const firstDepth = Math.min(...trace.accounts.map((account) => account.depth), Infinity);
  const columnOf = (account: TraceAccount) => account.depth - firstDepth + 1;
  const columns = Math.max(...trace.accounts.map(columnOf), 0);

  // Each column follows the order of the boxes that pay it, so arrows cross as little as possible.
  const order = new Map<string, number>();
  const payerPlace = (id: string) =>
    Math.min(...arrows.filter((arrow) => arrow.to === id).map((arrow) => order.get(arrow.from) ?? Infinity));
  const inOrder = (ids: string[]): string[] => {
    const places = new Map(ids.map((id) => [id, payerPlace(id)]));
    const sorted = [...ids].sort((a, b) => (places.get(a) ?? 0) - (places.get(b) ?? 0) || 0);
    sorted.forEach((id, index) => order.set(id, index));
    return sorted;
  };
  const layers: string[][] = [inOrder([...sources.keys()])];
  for (let column = 1; column <= columns; column += 1) {
    layers.push(
      inOrder(trace.accounts.filter((account) => columnOf(account) === column).map((account) => `account:${account.account_id}`)),
    );
  }
  const stops = groupBy(
    trace.hops.filter((hop) => hop.kind !== "account"),
    endOf,
  );
  layers.push(inOrder([...stops.keys()]));

  const rows = Math.max(...layers.map((layer) => layer.length), 1);
  const accounts = new Map(trace.accounts.map((account) => [`account:${account.account_id}`, account]));
  const proposals = new Map(trace.proposals.map((proposal) => [proposal.account_id, proposal]));
  const holds = new Map(trace.holds.map((hold) => [hold.payment_id, hold]));

  const boxes = layers.flatMap((layer, column) =>
    layer.map((id, index): TraceBox => {
      const place = { id, x: column * COLUMN, y: ((rows - layer.length) / 2 + index) * ROW };
      const account = accounts.get(id);
      if (account !== undefined) {
        return { ...place, kind: "account", account, proposal: proposals.get(account.account_id) ?? null };
      }
      const hops = stops.get(id);
      if (hops !== undefined) {
        const bankId = hops[0].kind === "other_bank" ? hops[0].to_bank_id : null;
        const asked = hops.flatMap((hop) => holds.get(hop.ref) ?? []);
        return { ...place, kind: "stop", stop: hops[0].kind as StopKind, bankId, hops, holds: asked };
      }
      const source = sources.get(id);
      return { ...place, kind: "source", title: source?.title ?? "", note: source?.note ?? "" };
    }),
  );

  const xOf = new Map(boxes.map((box) => [box.id, box.x]));
  const runsBack = arrows.some((arrow) => (xOf.get(arrow.to) ?? 0) <= (xOf.get(arrow.from) ?? 0));
  const bottom = (rows - 1) * ROW + BOX_HEIGHT;
  const under = FRAME_PAD + (runsBack ? BACK_ROOM : 0);
  return {
    boxes,
    arrows,
    columns: columns + 2,
    height: FRAME_HEAD + bottom + under,
    floor: bottom + BACK_ROOM - 8,
    frame:
      columns === 0
        ? null
        : {
            x: COLUMN - FRAME_PAD,
            y: -FRAME_HEAD,
            width: (columns - 1) * COLUMN + BOX_WIDTH + FRAME_PAD * 2,
            height: FRAME_HEAD + bottom + under,
          },
  };
}

/** An amount for the picture, where space is short: paise are written only when there are any. */
export function shortRupees(paise: number): string {
  const whole = formatRupees(paise);
  return whole.endsWith(".00") ? whole.slice(0, -3) : whole;
}

/** The words for each state of a trace. */
export const TRACE_STATUS: Readonly<Record<TraceDetailResponse["status"], { word: string; chip: string; says: string }>> = {
  complete: { word: "Finished", chip: "chip-allow", says: "" },
  running: {
    word: "Running",
    chip: "chip-unscored",
    says: "The bank is still following this money. Amounts appear when the trace is finished.",
  },
  interrupted: {
    word: "Interrupted",
    chip: "chip-warn",
    says: "The connection to the ledger was lost. The trace starts again by itself, and no hold is asked for twice.",
  },
  failed: {
    word: "Failed",
    chip: "chip-warn",
    says: "The ledger is incomplete or does not add up, so no amount is shown. A wrong amount could hold a stranger's money.",
  },
};

/** The words for each answer to a hold request. */
export const HOLD_WORDS: Readonly<Record<TraceHold["status"], string>> = {
  requested: "Waiting for an answer",
  applied: "Held there",
  too_late: "Too late, the money had left",
  missed: "Not held, the bank did not act in time",
};

/** Why the engine was not asked about an account; an unknown reason is shown as it came. */
export function skipWord(reason: string): string {
  const words: Record<string, string> = {
    already_held: "Another complaint already holds this money.",
    no_prior_day_score: "The account has no risk score from the day before, so nothing was decided.",
    no_account_type: "The bank has not said what kind of account this is, so nothing was decided.",
    no_balance: "The account's balance is not known, so nothing was decided.",
  };
  return words[reason] ?? reason;
}

/** The short form of a complaint id: the run in front of it is the same for every row of a screen. */
export function shortComplaint(complaintId: string, runId: string): string {
  return complaintId.startsWith(`${runId}-`) ? complaintId.slice(runId.length + 1) : complaintId;
}

/** A delay as people say it: at once, 30 min, 3 h, 7 days. */
export function delayLabel(minutes: number): string {
  if (minutes === 0) {
    return "at once";
  }
  if (minutes < 60) {
    return `${minutes} min`;
  }
  if (minutes < 1440) {
    return `${minutes / 60} h`;
  }
  return minutes === 1440 ? "1 day" : `${minutes / 1440} days`;
}
