// File: ui/src/live/format.ts
// Purpose: Small, pure formatting helpers for the live screen. Each helper has one job and a clear name, so the
// components stay free of nested ternaries and template-literal logic.

import { formatRupees } from "@/lib/format";

/** Formats a rupee amount for display. */
export function formatAmount(amountPaise: number | null | undefined): string {
  if (amountPaise == null) {
    return "—";
  }
  return formatRupees(amountPaise);
}

/** Formats a percentage of total decisions, or "0.0" when there are none. */
export function formatPercent(part: number, total: number): string {
  if (total <= 0) {
    return "—";
  }
  return ((part / total) * 100).toFixed(1);
}

/** Formats a measured stage time in milliseconds. */
export function formatStageMs(value: number | null | undefined): string {
  if (value == null) {
    return "not recorded";
  }
  return `${Number(value).toFixed(1)} ms`;
}

/** Formats a raw score for display. */
export function formatRawScore(value: number | null | undefined): string {
  if (value == null) {
    return "—";
  }
  return Number(value).toFixed(4);
}

/** Formats a calibrated probability for display. */
export function formatCalibratedScore(value: number | null | undefined): string {
  if (value == null) {
    return "—";
  }
  return `${(value * 100).toFixed(1)}%`;
}

/** Formats an event time relative to the newest decision. */
export function formatRelativeTime(eventTime: string, newestTime: number): string {
  const diff = Math.max(0, newestTime - new Date(eventTime).getTime());
  const seconds = Math.round(diff / 1000);
  if (seconds < 60) {
    return `${seconds}s ago`;
  }
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) {
    return `${minutes}m ago`;
  }
  return `${Math.round(minutes / 60)}h ago`;
}

/** Builds the verdict sentence shown under the answer. */
export function verdictSentence(decision: string, path: string | null, fallback: string | null): string {
  if (decision === "hold") {
    return "The decision path held this payment.";
  }
  if (decision === "warn") {
    return "The decision path warned on this payment.";
  }
  if (decision === "allow") {
    return "The decision path allowed this payment.";
  }
  if (path === "rules") {
    return "The rules path answered without a model score.";
  }
  if (fallback !== null) {
    return `The rules path answered because ${fallback}.`;
  }
  return "No model score was produced for this payment.";
}

/** The sentence for a model decision, which its raw score's place against the lines explains. */
const MODEL_REASON: Record<string, string> = {
  hold: "Held because the raw score is at or above the hold line.",
  warn: "Warned because the raw score is at or above the warn line and below the hold line.",
  allow: "Allowed because the raw score is below the warn line.",
};

/** Why a payment got its answer, in one sentence: the score's place against the lines, or the path that answered. */
export function reasonSentence(detail: {
  readonly decision?: string;
  readonly decision_path?: string | null;
  readonly fallback_reason?: string | null;
}): string {
  const decision = detail.decision ?? "unscored";
  const fromScore = detail.decision_path === "model" ? MODEL_REASON[decision] : undefined;
  return fromScore ?? verdictSentence(decision, detail.decision_path ?? null, detail.fallback_reason ?? null);
}
