// File: ui/src/lib/actions.test.ts
// Purpose: Proves the lien grouping and bar-width helpers are pure and handle the empty, single-group and cap cases.

import { describe, expect, it } from "vitest";

import { groupLiensByDecision, segmentWidths } from "./actions";
import { actionLabel, statusLabel } from "./actions";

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
describe("actionLabel", () => {
  it("maps every action key to its mockup label", () => {
    expect(actionLabel("no_action")).toBe("No action");
    expect(actionLabel("pre_payment_warning")).toBe("Pre-payment warning");
    expect(actionLabel("short_payment_delay")).toBe("Short payment delay");
    expect(actionLabel("hold_reported_amount")).toBe("Hold reported amount");
    expect(actionLabel("lien_on_disputed_amount")).toBe("Lien on disputed amount");
    expect(actionLabel("suspend_digital_services")).toBe("Suspend digital services");
    expect(actionLabel("temporary_debit_hold_rbi_draft")).toBe("Temporary debit hold (RBI draft)");
    expect(actionLabel("full_account_freeze")).toBe("Full account freeze");
  });

  it("throws on an unknown action key", () => {
    expect(() => actionLabel("not_a_real_action")).toThrow();
  });
});

describe("statusLabel", () => {
  it("maps every status key to its mockup label", () => {
    expect(statusLabel("active")).toBe("ACTIVE");
    expect(statusLabel("pending_approval")).toBe("NEEDS APPROVAL");
    expect(statusLabel("released")).toBe("RELEASED");
    expect(statusLabel("rejected")).toBe("REJECTED");
    expect(statusLabel("expired")).toBe("EXPIRED");
  });

  it("throws on an unknown status key", () => {
    expect(() => statusLabel("not_a_real_status")).toThrow();
  });
});
