// File: ui/src/live/AnswerSection.tsx
// Purpose: Section 01 of the X-ray panel: the verdict word, amount, payment id, verdict sentence, and the
// what-if banner with its restore button.

import { formatAmount, verdictSentence } from "./format";
import type { DecisionDetailResponse } from "@/api/engine/client";

type AnswerSectionProps = {
  detail: DecisionDetailResponse;
  displayDetail: DecisionDetailResponse;
  isWhatIf: boolean;
  onRestore: () => void;
};

const VERDICT_COLOUR: Record<string, string> = {
  hold: "text-ember",
  warn: "text-amber",
  allow: "text-blue",
  unscored: "text-label",
};

function verdictColour(decision: string): string {
  return VERDICT_COLOUR[decision] ?? "text-ink";
}

export function AnswerSection({ displayDetail, isWhatIf, onRestore }: AnswerSectionProps) {
  const decision = displayDetail.decision ?? "unscored";
  const path = displayDetail.decision_path ?? null;
  const fallback = displayDetail.fallback_reason ?? null;

  return (
    <section className="rounded-panel border border-line bg-panel p-4">
      <p className="text-xs font-semibold text-label">01 THE ANSWER</p>
      <p className={`mt-2 font-display text-2xl ${verdictColour(decision)}`} data-testid="verdict-word">
        {displayDetail.decision?.toUpperCase() ?? "—"}
      </p>
      <p className="mt-1 font-mono text-sm text-ink" data-testid="amount">{formatAmount(displayDetail.amount_paise)}</p>
      <p className="mt-1 font-mono text-xs text-muted" data-testid="payment-id">
        {displayDetail.payment_id ?? "—"}
      </p>
      <p className="mt-2 text-sm text-muted">{verdictSentence(decision, path, fallback)}</p>
      {isWhatIf ? (
        <div className="mt-3 rounded-control border border-amber bg-amber/10 p-2 text-xs text-amber" data-testid="whatif-banner">
          WHAT-IF PREVIEW · the real decision is unchanged, nothing was saved
          <button type="button" className="ml-2 underline" onClick={onRestore}>
            Back to the real decision
          </button>
        </div>
      ) : null}
    </section>
  );
}
