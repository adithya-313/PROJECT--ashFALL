// File: ui/src/lib/dropdown.test.ts
// Purpose: Proves the dropdown's keyboard rules.

import { describe, expect, it } from "vitest";

import { CLOSED, dropdownKey, filterOptions, openOn, TYPEAHEAD_GAP_MS } from "@/lib/dropdown";

const OPTIONS = ["alpha", "beta", "bravo", "gamma"];

describe("dropdownKey", () => {
  it("opens on the current value", () => {
    const step = dropdownKey(CLOSED, "ArrowDown", OPTIONS, "bravo", 0, false);
    expect(step.state).toMatchObject({ open: true, active: 2 });
    expect(step.handled).toBe(true);
  });

  it("stops at both ends and jumps with Home and End", () => {
    const open = openOn(OPTIONS, "alpha");
    expect(dropdownKey(open, "ArrowUp", OPTIONS, "alpha", 0, false).state.active).toBe(0);
    const end = dropdownKey(open, "End", OPTIONS, "alpha", 0, false).state;
    expect(end.active).toBe(3);
    expect(dropdownKey(end, "ArrowDown", OPTIONS, "alpha", 0, false).state.active).toBe(3);
    expect(dropdownKey(end, "Home", OPTIONS, "alpha", 0, false).state.active).toBe(0);
  });

  it("chooses with Enter and Space and closes", () => {
    const open = openOn(OPTIONS, "beta");
    for (const key of ["Enter", " "]) {
      const step = dropdownKey(open, key, OPTIONS, "beta", 0, false);
      expect(step.chosen).toBe("beta");
      expect(step.state.open).toBe(false);
    }
  });

  it("closes on Escape and Tab without choosing, and lets Tab move focus", () => {
    const open = openOn(OPTIONS, "beta");
    expect(dropdownKey(open, "Escape", OPTIONS, "beta", 0, false)).toMatchObject({ handled: true, state: CLOSED });
    const tab = dropdownKey(open, "Tab", OPTIONS, "beta", 0, false);
    expect(tab.handled).toBe(false);
    expect(tab.state.open).toBe(false);
    expect(tab.chosen).toBeUndefined();
  });

  it("jumps by typed letters, and starts a new word after a pause", () => {
    const first = dropdownKey(openOn(OPTIONS, "alpha"), "b", OPTIONS, "alpha", 1000, false).state;
    expect(first.active).toBe(1);
    const second = dropdownKey(first, "r", OPTIONS, "alpha", 1100, false).state;
    expect(second.active).toBe(2);
    const later = dropdownKey(second, "g", OPTIONS, "alpha", 1100 + TYPEAHEAD_GAP_MS + 1, false).state;
    expect(later.active).toBe(3);
  });

  it("leaves characters and Space to the search box", () => {
    const open = openOn(OPTIONS, "alpha");
    expect(dropdownKey(open, "b", OPTIONS, "alpha", 0, true).handled).toBe(false);
    expect(dropdownKey(open, " ", OPTIONS, "alpha", 0, true).handled).toBe(false);
  });

  it("chooses nothing from an empty filtered list", () => {
    const step = dropdownKey(openOn([], "alpha"), "Enter", [], "alpha", 0, true);
    expect(step.chosen).toBeUndefined();
    expect(step.state.open).toBe(true);
  });
});

describe("filterOptions", () => {
  it("matches any part of an option, ignoring case", () => {
    expect(filterOptions(OPTIONS, "AV")).toEqual(["bravo"]);
    expect(filterOptions(OPTIONS, " ")).toEqual(OPTIONS);
  });
});
