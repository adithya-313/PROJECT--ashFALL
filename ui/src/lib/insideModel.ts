// File: ui/src/lib/insideModel.ts
// Purpose: The words and small sums of "Inside the model". The votes and questions come from the API; here they are
// only added up for the running line and put into words.

import type { InsideModelResponse } from "@/api/engine/insideModel";

export type ModelVotes = NonNullable<InsideModelResponse["logged"]>;
export type TreePath = ModelVotes["trees"][number];
export type TreeQuestion = TreePath["questions"][number];
export type ModelFact = NonNullable<InsideModelResponse["facts"]>[number];

/** Turns a sum of votes into the score from 0 to 1. */
export function scoreOf(margin: number): number {
  return 1 / (1 + Math.exp(-margin));
}

/** The score after each tree: the start alone, then after tree 1, after tree 2 and so on. One longer than the trees. */
export function runningScores(start: number, trees: readonly TreePath[]): number[] {
  let margin = start;
  return [scoreOf(margin), ...trees.map((tree) => scoreOf((margin += tree.vote)))];
}

/** The number of the tree with the strongest vote, in either direction. */
export function strongestTree(trees: readonly TreePath[]): number {
  return trees.reduce((best, tree) => (Math.abs(tree.vote) > Math.abs(best.vote) ? tree : best)).tree;
}

/** A fact's name in words: "small_credit_count_7d" becomes "Small credit count 7d". */
export function factWords(name: string): string {
  const spaced = name.replaceAll("_", " ");
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

/** A number short enough to read: large ones whole, small ones with four digits that count. */
export function shortNumber(value: number): string {
  if (Number.isInteger(value) || Math.abs(value) >= 10_000) {
    return Math.round(value).toLocaleString("en-IN");
  }
  return String(Number(value.toPrecision(4)));
}

/** A vote with its sign, for example "+0.649". */
export function voteText(vote: number): string {
  return `${vote >= 0 ? "+" : "−"}${Math.abs(vote).toFixed(3)}`;
}

/** A stored value of a fact in words. */
export function valueWords(value: unknown): string {
  if (value === null || value === undefined) {
    return "not known";
  }
  if (typeof value === "boolean") {
    return value ? "yes" : "no";
  }
  return typeof value === "number" ? shortNumber(value) : String(value);
}

/**
 * What a question compared. A fact made of words is stored in the model as its place in a list, so "channel 1 below
 * 1.5" is written as the words it stands for: "one of atm, upi app".
 */
export function questionWords(question: TreeQuestion, fact: ModelFact | undefined): string {
  if (fact?.words == null) {
    return `below ${shortNumber(question.limit)}?`;
  }
  const below = fact.words.filter((_word, place) => place < question.limit).map((word) => word.replaceAll("_", " "));
  return below.length === 0 ? "none of its words?" : `one of ${below.join(", ")}?`;
}

/**
 * Reads what somebody typed as the new value of a fact. Returns null for text that is no number. An empty field is no
 * number either: "not known" has its own button, so it is never chosen by accident.
 */
export function typedNumber(text: string): number | null {
  const trimmed = text.trim();
  const value = Number(trimmed);
  return trimmed === "" || !Number.isFinite(value) ? null : value;
}
