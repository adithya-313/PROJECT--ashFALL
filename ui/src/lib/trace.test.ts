// File: ui/src/lib/trace.test.ts
// Purpose: The layout of a trace: every payment is drawn once, between the right boxes, and an amount is always a stored
// one of the chosen rule.

import { describe, expect, it } from "vitest";

import type { TraceDetailResponse } from "@/api/engine/traces";
import { amountOf, delayLabel, drawTrace, shortComplaint, shortRupees } from "@/lib/trace";
import type { TraceHop } from "@/lib/trace";

const AT = "2026-09-10T10:00:00+05:30";

function hop(ref: string, from: string | null, to: string | null, kind: TraceHop["kind"], bank: string | null = null): TraceHop {
  return { ref, at: AT, depth: 1, kind, from_account: from, to_account: to, to_bank_id: bank, amount_paise: 100, traced: { fifo_paise: 40, proportional_paise: 60 }, note: "" };
}

function account(id: string, depth: number, rank = 1): TraceDetailResponse["accounts"][number] {
  const some = { fifo_paise: 10, proportional_paise: 20 };
  return { rank, account_id: id, account_type: "person", depth, received: some, present: some, balance_paise: 30, first_traced_at: AT, last_traced_at: AT };
}

function trace(accounts: TraceDetailResponse["accounts"], hops: TraceHop[], more: Partial<TraceDetailResponse> = {}): TraceDetailResponse {
  const none = { fifo_paise: 0, proportional_paise: 0 };
  return {
    trace_id: 1, run_id: "run", complaint_id: "run-L1", origin: "complaint", from_bank_id: null, status: "complete", as_of: AT,
    disputed: none, present: none, account_count: accounts.length, hold_count: 0, attempts: 1, failure_reason: null, hold_rule: "fifo",
    stopped: { shop: none, cash_out: none, other_bank: none, refunded: none, not_followed: none },
    accounts, hops, proposals: [], holds: [], answer: null, held_here_paise: 0, held_elsewhere_paise: 0, ...more,
  };
}

describe("drawTrace", () => {
  it("draws a split, a merge and a cycle with every payment on exactly one arrow", () => {
    const hops = [
      hop("theft", null, "a", "account"),
      hop("ab", "a", "b", "account"),
      hop("ac", "a", "c", "account"),
      hop("bd", "b", "d", "account"),
      hop("cd", "c", "d", "account"),
      hop("da", "d", "a", "account"),
      hop("atm", "d", null, "cash_out"),
    ];
    const picture = drawTrace(trace([account("a", 1), account("b", 2), account("c", 2), account("d", 3)], hops));
    expect(picture.arrows.flatMap((arrow) => arrow.hops.map((item) => item.ref)).sort()).toEqual(hops.map((item) => item.ref).sort());
    const ids = new Set(picture.boxes.map((box) => box.id));
    expect(ids.size).toBe(picture.boxes.length);
    expect(picture.arrows.every((arrow) => ids.has(arrow.from) && ids.has(arrow.to))).toBe(true);
    const x = Object.fromEntries(picture.boxes.map((box) => [box.id, box.x]));
    expect(x["account:b"]).toBe(x["account:c"]);
    expect(x["account:d"]).toBeGreaterThan(x["account:b"]);
    // Only a payment that runs back makes the picture lower than its boxes need.
    const straight = drawTrace(trace([account("a", 1), account("b", 2), account("c", 2), account("d", 3)], hops.filter((item) => item.ref !== "da")));
    expect(picture.height).toBeGreaterThan(straight.height);
  });

  it("never puts two boxes on the same place", () => {
    const names = Array.from({ length: 30 }, (_unused, index) => `n${index}`);
    const picture = drawTrace(
      trace([account("hub", 1), ...names.map((name) => account(name, 2))], [hop("theft", null, "hub", "account"), ...names.map((name) => hop(`to-${name}`, "hub", name, "account"))]),
    );
    expect(new Set(picture.boxes.map((box) => `${box.x}:${box.y}`)).size).toBe(picture.boxes.length);
  });

  it("puts several payments between the same two accounts on one arrow", () => {
    const picture = drawTrace(trace([account("a", 1), account("b", 2)], [hop("theft", null, "a", "account"), hop("p1", "a", "b", "account"), hop("p2", "a", "b", "account")]));
    expect(picture.arrows.map((arrow) => arrow.hops.length)).toEqual([1, 2]);
  });

  it("attaches each hold request to the payment it was sent for", () => {
    const hold = { to_bank_id: "bank_2", requested_paise: 40, requested_at: AT, held_paise: 0, answered_at: AT } as const;
    const picture = drawTrace(
      trace([account("a", 1), account("b", 1)], [hop("x", "a", null, "other_bank", "bank_2"), hop("y", "b", null, "other_bank", "bank_2")], {
        holds: [{ ...hold, payment_id: "x", status: "too_late" }, { ...hold, payment_id: "y", status: "applied" }],
      }),
    );
    const stops = picture.boxes.flatMap((box) => (box.kind === "stop" ? [box.holds.map((item) => item.payment_id)] : []));
    expect(stops.sort()).toEqual([["x"], ["y"]]);
  });

  it("names where the money came from, and counts depth from the bank's own first account", () => {
    const asked = drawTrace(trace([account("a", 4)], [hop("theft", null, "a", "account")], { origin: "hold_request", from_bank_id: "bank_0" }));
    expect(asked.boxes[0]).toMatchObject({ kind: "source", title: "bank_0", x: 0 });
    expect(asked.columns).toBe(3);
    const passed = drawTrace(trace([], [hop("theft", "sita", null, "other_bank", "bank_1")]));
    expect(passed.boxes.map((box) => box.kind)).toEqual(["source", "stop"]);
    expect(passed.boxes[0]).toMatchObject({ title: "sita" });
    expect(passed.frame).toBeNull();
  });
});

describe("small helpers", () => {
  it("pick the stored amount of a rule", () => {
    const amounts = { fifo_paise: 1, proportional_paise: 2 };
    expect([amountOf(amounts, "fifo"), amountOf(amounts, "proportional")]).toEqual([1, 2]);
  });

  it("write paise only when there are any", () => {
    expect([shortRupees(2_300_000), shortRupees(2_403_846)]).toEqual(["₹23,000", "₹24,038.46"]);
  });

  it("shorten a complaint of this run only", () => {
    expect([shortComplaint("run-L1", "run"), shortComplaint("other-L1", "run")]).toEqual(["L1", "other-L1"]);
  });

  it("say a delay in words", () => {
    expect([0, 30, 180, 1440, 21600].map(delayLabel)).toEqual(["at once", "30 min", "3 h", "1 day", "15 days"]);
  });
});
