// File: ui/src/lib/ops.test.ts
// Purpose: The Ops page never rounds a failure away, and names every configuration for a newcomer.

import { describe, expect, it } from "vitest";

import { configurationLabel, lagValue, share, timeBar } from "@/lib/ops";
import type { LoadConfiguration } from "@/lib/ops";

describe("share", () => {
  it("does not call almost everything everything, nor almost nothing nothing", () => {
    expect(share(99_999, 100_000)).toBe("99.9%");
    expect(share(1, 100_000)).toBe("0.1%");
  });

  it("shows whole and broken percentages, and a dash for a part of nothing", () => {
    expect(share(240, 240)).toBe("100%");
    expect(share(0, 240)).toBe("0%");
    expect(share(1, 3)).toBe("33.3%");
    expect(share(0, 0)).toBe("—");
  });
});

describe("timeBar", () => {
  it("puts the budget in the middle and keeps long times inside", () => {
    expect(timeBar(100, 100)).toBe(50);
    expect(timeBar(900, 100)).toBe(100);
  });
});

describe("lagValue", () => {
  it("writes the unit, and a dash where nothing was measured", () => {
    expect(lagValue({ title: "a", unit: "s", highest: 0.25 })).toBe("250 ms");
    expect(lagValue({ title: "a", unit: "s", highest: 12.34 })).toBe("12.3 s");
    expect(lagValue({ title: "a", unit: "short", highest: 1234 })).toBe("1,234");
    expect(lagValue({ title: "a", unit: "s", highest: null })).toBe("—");
  });
});

describe("configurationLabel", () => {
  it("says what ran", () => {
    const with_ = (with_pipeline: boolean, with_live_facts: boolean) =>
      configurationLabel({ with_pipeline, with_live_facts } as LoadConfiguration);
    expect(with_(false, false)).toBe("Decisions alone");
    expect(with_(true, false)).toBe("Plus pipeline and day close");
    expect(with_(true, true)).toBe("Everything: plus tracer and live scoring");
  });
});
