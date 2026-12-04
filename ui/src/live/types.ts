// File: ui/src/live/types.ts
// Purpose: Shared types for the live decisions screen. Keeping them here lets the split components agree on
// shapes without importing the page, and keeps LivePage focused on wiring data and selection.

/** One decision as it appears in a list or stream. */
export type LiveDecision = {
  payment_id: string;
  event_time: string;
  amount_paise: number;
  receiver_vpa: string | null;
  decision: string;
  score_raw?: number | null;
  score_calibrated: number | null;
  measured_stage_ms: number | null;
  decision_path?: string | null;
  reason_codes?: string[] | null;
  fallback_reason?: string | null;
  stage_times?: ReadonlyArray<{ name: string; group: string; ms: number }> | null;
  switches?: ReadonlyArray<{ feature: string; label: string; change: string }>;
};

/** One bank's overview for the selected window. */
export type LiveOverview = {
  total: number;
  allow: number;
  warn: number;
  hold: number;
  unscored: number;
  recorded: number;
  not_recorded: number;
  p50_measured_stage_ms: number | null;
  p95_measured_stage_ms: number | null;
};

/** The model page fields the live screen reads. */
export type LiveModel = {
  thresholds: { hold: number; warn: number };
  explanations: { enabled: boolean; reason: string | null };
};
