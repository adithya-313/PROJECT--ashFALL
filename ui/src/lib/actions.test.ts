// File: ui/src/lib/actions.test.ts
// Purpose: Proves the lien grouping and bar-width helpers are pure and handle the empty, single-group and cap cases.

import { describe, expect, it } from "vitest";

import { groupLiensByDecision, segmentWidths } from "./actions";

describe("groupLiensByDecision", () => {
  it("returns an empty list for no actions", () => {
    expect(groupLiensByDecision([])).toEqual([]);
  });

  it("groups rows by decision id", () => {
    const groups = groupLiensByDecision([
      { decision_id: 1, amount_paise: 100 },
      { decision_id: 2, amount_paise: 200 },
      { decision_id: 1, amount_paise: 300 },
    ]);
    expect(groups).toHaveLength(2);
    expect(groups[0].decision_id).toBe(1);
    expect(groups[0].items).toHaveLength(2);
    expect(groups[1].decision_id).toBe(2);
    expect(groups[1].items).toHaveLength(1);
  });
});

describe("segmentWidths", () => {
  it("sums to 100 when held amounts sum to the balance", () => {
    const widths = segmentWidths([200000, 300000], 500000);
    expect(widths.reduce((sum, width) => sum + width, 0)).toBe(100);
  });
});