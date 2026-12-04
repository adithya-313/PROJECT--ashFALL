// File: ui/src/lib/format.test.ts
// Purpose: Proves the money formatter uses Indian digit grouping and two decimals, and the timing formatter always
// shows one decimal.

import { describe, expect, it } from "vitest";

import { formatMilliseconds, formatRupees } from "@/lib/format";

describe("formatRupees", () => {
  it("groups rupees the Indian way and keeps two decimals", () => {
    expect(formatRupees(123456789)).toBe("₹12,34,567.89");
  });

  it("keeps the smallest amount visible instead of rounding it to zero", () => {
    expect(formatRupees(1)).toBe("₹0.01");
  });

  it("formats zero as a real amount", () => {
    expect(formatRupees(0)).toBe("₹0.00");
  });
});

describe("formatMilliseconds", () => {
  it("rounds to one decimal place", () => {
    expect(formatMilliseconds(46.75)).toBe("46.8 ms");
  });

  it("always shows the decimal, even for a whole number", () => {
    expect(formatMilliseconds(2)).toBe("2.0 ms");
  });
});
