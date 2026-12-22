// File: ui/src/lib/liveview.test.ts
// Purpose: Proves the Live screen's view, glass window, held-back rows and what-if request rules.

import { describe, expect, it } from "vitest";

import { clockIst, dragView, holdBack, lensOf, MIN_SPAN_MS, STRIP_MS, viewBetween, whatIfRequest } from "@/lib/liveview";

const NEWEST = 10_000_000;

describe("glass window", () => {
  it("sits at the right edge while live and moves left when looking back", () => {
    expect(lensOf({ spanMs: STRIP_MS / 6, endMs: null }, NEWEST).left).toBeCloseTo(5 / 6);
    expect(lensOf({ spanMs: STRIP_MS / 6, endMs: NEWEST - STRIP_MS / 2 }, NEWEST).left).toBeCloseTo(1 / 3);
  });

  it("stays on the strip and follows live again at the newest end", () => {
    const view = { spanMs: 60_000, endMs: null };
    expect(dragView(view, "move", -10 * STRIP_MS, NEWEST)).toEqual({ spanMs: 60_000, endMs: NEWEST - STRIP_MS + 60_000 });
    expect(dragView({ spanMs: 60_000, endMs: NEWEST - 5000 }, "move", 60_000, NEWEST).endMs).toBeNull();
  });

  it("never zooms below the shortest stretch or past the strip", () => {
    const view = { spanMs: 60_000, endMs: null };
    expect(dragView(view, "start", 10 * STRIP_MS, NEWEST).spanMs).toBe(MIN_SPAN_MS);
    expect(viewBetween(NEWEST - 3 * STRIP_MS, NEWEST, NEWEST).spanMs).toBe(STRIP_MS);
  });
});

describe("holdBack", () => {
  const items = [{ payment_id: "c" }, { payment_id: "b" }, { payment_id: "a" }];

  it("shows everything when the pointer is away", () => {
    expect(holdBack(items, null)).toEqual({ shown: items, waiting: 0 });
  });

  it("holds back only the rows newer than the ones showing", () => {
    expect(holdBack(items, new Set(["b", "a"]))).toEqual({ shown: items.slice(1), waiting: 1 });
    expect(holdBack(items, new Set())).toEqual({ shown: [], waiting: 3 });
  });
});

describe("whatIfRequest", () => {
  it("carries every switched-on change together", () => {
    expect(whatIfRequest(new Set(["first_payment_to_payee", "current_balance_paise", "model_server_down"]))).toEqual({
      changes: { first_payment_to_payee: false, current_balance_paise: 0 },
      model_unavailable: true,
    });
  });

  it("asks nothing when no switch is on", () => {
    expect(whatIfRequest(new Set())).toBeNull();
  });
});

describe("clockIst", () => {
  it("writes IST and a dash for a missing time", () => {
    expect(clockIst("2026-10-28T06:29:00Z")).toBe("11:59:00");
    expect(clockIst(undefined)).toBe("—");
  });
});
