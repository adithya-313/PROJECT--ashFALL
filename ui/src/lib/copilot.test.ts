// File: ui/src/lib/copilot.test.ts
// Purpose: The summary never claims more than was checked.

import { describe, expect, it } from "vitest";

import { groundingSummary, recordName, scoreSource } from "@/lib/copilot";

const claim = (verified: boolean) => ({ fact: "score", shown: "92.3%", verified, table: "decisions", column: "mule_probability" });

describe("groundingSummary", () => {
  it("says all only when every value is verified", () => {
    expect(groundingSummary([claim(true), claim(true)])).toBe("All 2 values match the stored records");
    expect(groundingSummary([claim(true), claim(false)])).toBe("1 of 2 values match the stored records");
    expect(groundingSummary([claim(false)])).toBe("0 of 1 values match the stored records");
    expect(groundingSummary([claim(true)])).toBe("The 1 value matches the stored record");
    expect(groundingSummary([])).toBe("No stored values are shown");
  });
});

describe("words", () => {
  it("names every score source, also a missing one", () => {
    expect(scoreSource("live")).toContain("Live");
    expect(scoreSource("day_close")).toContain("closed day");
    expect(scoreSource(null)).toBe("Not recorded");
  });

  it("keeps the name of a table it does not know", () => {
    expect(recordName("traces")).toBe("The money trace");
    expect(recordName("new_table")).toBe("new_table");
  });
});
