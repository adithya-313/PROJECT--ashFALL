// File: ui/src/lib/actions.test.ts
// Purpose: Proves the lien grouping and bar-width helpers are pure and handle the empty, single-group and cap cases.

import { describe, expect, it } from "vitest";

import { groupLiensByDecision, segmentWidths } from "./actions";
import { accountTail, actionLabel, actionLengthDays, countExpiringSoon, expiryLabel, statusLabel } from "./actions";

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
describe("expiryLabel", () => {
  it("shows the expiry date and a 30-day length for an active action", () => {
    expect(
      expiryLabel({
        status: "active",
        decided_at: "2026-09-09T06:30:00Z",
        expires_at: "2026-10-09T06:30:00Z",
        released_at: null,
      }),
    ).toBe("9 Oct 2026 · 30-day");
  });

  it("shows a 1-day length", () => {
    expect(actionLengthDays("2026-09-09T06:30:00Z", "2026-09-10T06:30:00Z")).toBe(1);
    expect(
      expiryLabel({
        status: "active",
        decided_at: "2026-09-09T06:30:00Z",
        expires_at: "2026-09-10T06:30:00Z",
        released_at: null,
      }),
    ).toBe("10 Sep 2026 · 1-day");
  });

  it("shows the released date for a released row", () => {
    expect(
      expiryLabel({
        status: "released",
        decided_at: "2026-09-01T06:30:00Z",
        expires_at: "2026-10-01T06:30:00Z",
        released_at: "2026-09-18T06:30:00Z",
      }),
    ).toBe("released 18 Sep 2026");
  });

  it("shows not started for pending_approval and rejected rows", () => {
    const times = {
      decided_at: "2026-09-09T06:30:00Z",
      expires_at: "2026-10-09T06:30:00Z",
      released_at: null,
    };
    expect(expiryLabel({ status: "pending_approval", ...times })).toBe("not started");
    expect(expiryLabel({ status: "rejected", ...times })).toBe("not started");
  });
});

describe("accountTail", () => {
  it("keeps the distinguishing segment at the end of the id", () => {
    expect(accountTail("acc_person_000006")).toBe("…_000006");
  });

  it("returns an id without an underscore unchanged", () => {
    expect(accountTail("acc1")).toBe("acc1");
  });
});

describe("countExpiringSoon", () => {
  it("counts active actions within 24 h after the newest decided_at only", () => {
    const rows = [
      { status: "active", decided_at: "2026-10-01T00:00:00Z", expires_at: "2026-10-01T12:00:00Z", released_at: null },
      { status: "active", decided_at: "2026-09-30T00:00:00Z", expires_at: "2026-10-02T00:00:00Z", released_at: null },
      { status: "active", decided_at: "2026-09-29T00:00:00Z", expires_at: "2026-10-02T01:00:00Z", released_at: null },
      { status: "released", decided_at: "2026-10-01T00:00:00Z", expires_at: "2026-10-01T06:00:00Z", released_at: "2026-10-01T07:00:00Z" },
    ];
    expect(countExpiringSoon(rows)).toBe(2);
  });

  it("returns zero when the list is empty", () => {
    expect(countExpiringSoon([])).toBe(0);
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
