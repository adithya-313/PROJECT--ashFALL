// File: ui/src/hooks/useEndpoint.test.ts
// Purpose: Proves the state machine every page uses: a success with data becomes ready, an empty answer becomes
// empty, and a failure becomes unavailable with the previous data gone.

import { describe, expect, it } from "vitest";

import type { EndpointState } from "@/hooks/useEndpoint";
import { endpointReducer } from "@/hooks/useEndpoint";

const previousData = { decisions: ["pmt_1"] };

describe("endpointReducer", () => {
  it("shows a non-empty answer as ready", () => {
    const next = endpointReducer<typeof previousData>(
      { kind: "loading" },
      { type: "success", data: previousData, empty: false },
    );

    expect(next).toEqual({ kind: "ready", data: previousData });
  });

  it("maps an empty answer to the empty state", () => {
    const next = endpointReducer<typeof previousData>(
      { kind: "loading" },
      { type: "success", data: { decisions: [] }, empty: true },
    );

    expect(next).toEqual({ kind: "empty" });
  });

  it("clears previous data when a new request starts", () => {
    const next = endpointReducer<typeof previousData>(
      { kind: "ready", data: previousData },
      { type: "load" },
    );

    expect(next).toEqual({ kind: "loading" });
  });

  it("clears previous data when the request fails", () => {
    const ready: EndpointState<typeof previousData> = { kind: "ready", data: previousData };
    const next = endpointReducer(ready, { type: "failure" });

    expect(next).toEqual({ kind: "unavailable" });
    expect("data" in next).toBe(false);
  });
});
