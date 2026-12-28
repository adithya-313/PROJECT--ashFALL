// File: ui/src/lib/insideModel.test.ts
// Purpose: The running line ends at the score, and questions and typed values are read correctly.

import { describe, expect, it } from "vitest";

import { questionWords, runningScores, shortNumber, strongestTree, typedNumber, valueWords, voteText } from "@/lib/insideModel";
import type { ModelFact, TreePath } from "@/lib/insideModel";

const trees: TreePath[] = [0.8, -0.1, -2.4].map((vote, index) => ({ tree: index + 1, questions: [], vote }));

describe("votes", () => {
  it("adds every vote to the start; the example of the API's explanation", () => {
    const scores = runningScores(-2, [0.8, -0.1, 2.4].map((vote, index) => ({ tree: index + 1, questions: [], vote })));
    expect(scores).toHaveLength(4);
    expect(scores[0]).toBeCloseTo(0.1192, 4);
    expect(scores[3]).toBeCloseTo(0.7503, 4);
  });

  it("finds the strongest vote in either direction and shows the sign", () => {
    expect(strongestTree(trees)).toBe(3);
    expect(voteText(-2.4)).toBe("−2.400");
    expect(voteText(0.8)).toBe("+0.800");
  });
});

describe("questions", () => {
  const channel: ModelFact = { name: "channel", value: "web", group: null, definition: null, words: ["atm", "upi_app", "web"] };

  it("writes the words behind a number", () => {
    const question = { fact: "channel", value: 2, limit: 2, answer: "no" as const };
    expect(questionWords(question, channel)).toBe("one of atm, upi app?");
    expect(questionWords({ ...question, limit: 0.31218 }, undefined)).toBe("below 0.3122?");
  });
});

describe("values", () => {
  it("reads numbers only", () => {
    expect(typedNumber(" 0.5 ")).toBe(0.5);
    expect(typedNumber("")).toBeNull();
    expect(typedNumber("much")).toBeNull();
    expect(typedNumber("1e999")).toBeNull();
  });

  it("shows missing values and long numbers", () => {
    expect(valueWords(null)).toBe("not known");
    expect(valueWords(true)).toBe("yes");
    expect(shortNumber(1234567.8)).toBe("12,34,568");
    expect(shortNumber(0.123456)).toBe("0.1235");
  });
});
