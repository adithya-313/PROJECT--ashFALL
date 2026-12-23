// File: ui/src/lib/cases.test.ts
// Purpose: Checks the pure rules of the case screens.

import { describe, expect, it } from "vitest";

import { harmBarHeight, paymentsToDraw, REASON_LIMIT, reasonIsUsable, sourceWord, verdictWord } from "./cases";

describe("words", () => {
  it("names verdicts and sources, and shows an unknown value as it came", () => {
    expect(verdictWord("fraud")).toBe("Mule");
    expect(verdictWord("not_fraud")).toBe("Genuine");
    expect(verdictWord("later")).toBe("later");
    expect(sourceWord("analyst")).toBe("Reviewer");
    expect(sourceWord("new_source")).toBe("new_source");
  });
});

describe("harmBarHeight", () => {
  it("scales to the largest harm and keeps small cases visible", () => {
    expect(harmBarHeight(50, 200)).toBe(25);
    expect(harmBarHeight(200, 200)).toBe(100);
    expect(harmBarHeight(1, 100_000)).toBe(4);
    expect(harmBarHeight(0, 0)).toBe(4);
  });
});

describe("reasonIsUsable", () => {
  it("needs words and respects the API's limit after trimming", () => {
    expect(reasonIsUsable("   ")).toBe(false);
    expect(reasonIsUsable(" ok ")).toBe(true);
    expect(reasonIsUsable("x".repeat(REASON_LIMIT))).toBe(true);
    expect(reasonIsUsable("x".repeat(REASON_LIMIT + 1))).toBe(false);
  });
});

describe("paymentsToDraw", () => {
  const payments = ["allow", "hold", "allow", "warn"].map((decision, id) => ({ id, decision }));

  it("prefers payments that were not simply allowed and keeps the given order", () => {
    expect(paymentsToDraw(payments, 3).map((payment) => payment.id)).toEqual([0, 1, 3]);
    expect(paymentsToDraw(payments, 2).map((payment) => payment.id)).toEqual([1, 3]);
    expect(paymentsToDraw(payments, 9)).toHaveLength(4);
  });
});
