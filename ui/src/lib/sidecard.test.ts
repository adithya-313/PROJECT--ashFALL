// File: ui/src/lib/sidecard.test.ts
// Purpose: Proves the side card's close rules.

import { describe, expect, it } from "vitest";

import { CLOSE_DRAG_PX, dragCloses, dragOffset, keyCloses } from "@/lib/sidecard";

describe("side card close rules", () => {
  it("follows the pointer only in the closing direction", () => {
    expect(dragOffset(80, 300, false)).toBe(80);
    expect(dragOffset(80, 300, true)).toBe(300);
    expect(dragOffset(-80, 0, false)).toBe(0);
    expect(dragOffset(0, -80, true)).toBe(0);
  });

  it("closes only past the drag distance", () => {
    expect(dragCloses(CLOSE_DRAG_PX)).toBe(false);
    expect(dragCloses(CLOSE_DRAG_PX + 1)).toBe(true);
  });

  it("closes on an Escape nothing else used", () => {
    expect(keyCloses("Escape", false)).toBe(true);
    expect(keyCloses("Escape", true)).toBe(false);
    expect(keyCloses("Enter", false)).toBe(false);
  });
});
