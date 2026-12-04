// File: ui/src/lib/bank.test.ts
// Purpose: Proves the selected bank comes from the URL, that an unknown bank falls back to the default, and that
// writing a bank keeps the other query parameters.

import { describe, expect, it } from "vitest";

import { readBankFromSearch, writeBankToSearch } from "@/lib/bank";

describe("readBankFromSearch", () => {
  it("returns a bank the console knows", () => {
    expect(readBankFromSearch("?bank=bank_1", ["bank_0", "bank_1"])).toBe("bank_1");
  });

  it("falls back to the default when the URL names an unknown bank", () => {
    expect(readBankFromSearch("?bank=bank_9", ["bank_0", "bank_1"])).toBe("bank_0");
  });

  it("falls back to the default when the URL names no bank", () => {
    expect(readBankFromSearch("", [])).toBe("bank_0");
  });
});

describe("writeBankToSearch", () => {
  it("sets the bank and keeps every other parameter", () => {
    expect(writeBankToSearch("?bank=bank_0&tab=2", "bank_2")).toBe("?bank=bank_2&tab=2");
  });

  it("creates a query string when there was none", () => {
    expect(writeBankToSearch("", "bank_1")).toBe("?bank=bank_1");
  });
});
