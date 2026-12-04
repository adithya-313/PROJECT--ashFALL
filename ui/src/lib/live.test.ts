import { describe, expect, it } from "vitest";

import {
  amountDotRadius,
  countNotRecorded,
  countOverLimit,
  logScalePosition,
  mergeStreamedDecisions,
  sortContributionsByMagnitude,
  stageDisplayList,
} from "./live";

describe("live helpers", () => {
  it("counts over-limit points", () => {
    expect(countOverLimit([{ measured: 120 }, { measured: 90 }, { measured: null }])).toBe(1);
  });

  it("counts unrecorded decisions", () => {
    expect(countNotRecorded([{ measured_stage_ms: null }, { measured_stage_ms: 10 }])).toBe(1);
  });

  it("merges streamed decisions without duplicates", () => {
    const first = { payment_id: "p1" };
    const second = { payment_id: "p2" };
    const merged = mergeStreamedDecisions([first], second);
    expect(merged.map((item) => item.payment_id)).toEqual(["p2", "p1"]);
    expect(mergeStreamedDecisions(merged, first).map((item) => item.payment_id)).toEqual(["p2", "p1"]);
  });

  it("maps amount to a clamped radius", () => {
    expect(amountDotRadius(100)).toBeGreaterThanOrEqual(4);
    expect(amountDotRadius(100000000)).toBeLessThanOrEqual(14);
  });

  it("maps a raw score on a log scale", () => {
    expect(logScalePosition(0.001, 0.001, 1)).toBe(0);
    expect(logScalePosition(1, 0.001, 1)).toBe(1);
  });

  it("sorts contributions by magnitude", () => {
    const sorted = sortContributionsByMagnitude([
      { contribution: 1 },
      { contribution: -5 },
      { contribution: 2 },
    ]);
    expect(sorted.map((item) => item.contribution)).toEqual([-5, 2, 1]);
  });

  it("groups stages for display", () => {
    const grouped = stageDisplayList(
      [{ name: "decision.feature_compute", ms: 10 }, { name: "decision.model_scoring", ms: 30 }],
      new Set(["decision.model_scoring"]),
    );
    expect(grouped).toEqual([
      { name: "decision.feature_compute", ms: 10, group: "own" },
      { name: "decision.model_scoring", ms: 30, group: "waiting" },
    ]);
  });
});