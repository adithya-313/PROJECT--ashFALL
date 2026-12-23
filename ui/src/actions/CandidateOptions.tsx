// File: ui/src/actions/CandidateOptions.tsx
// Purpose: The "Every option" tab: each candidate of GET /actions/{id} with its stored harm, and for the picked one
// (the chosen one at first) the stored parts of that harm with the inputs from its "formula". Nothing is worked out
// here: each sentence only places API values next to each other.

import { useState } from "react";

import type { ActionDetailResponse } from "@/api/engine/client";
import { actionLabel } from "@/lib/actions";
import { formatRupees } from "@/lib/format";

type Decision = ActionDetailResponse["decision"];
type Candidate = Decision["candidates"][number];

/** A probability as a percentage, one decimal. */
function percent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

/** One stored amount of the breakdown, with the sentence that says where it comes from. */
function Line({ label, sentence, paise }: { readonly label: string; readonly sentence: string | null; readonly paise: number }) {
  return (
    <div className="flex items-start justify-between gap-3 border-b border-line-subtle py-2">
      <dt className="text-ink">
        {label}
        {sentence === null ? null : <span className="block text-small text-muted">{sentence}</span>}
      </dt>
      <dd className="whitespace-nowrap font-mono text-ink">{formatRupees(paise)}</dd>
    </div>
  );
}

/** The stored parts of one candidate's harm. */
function Breakdown({ candidate, note }: { readonly candidate: Candidate; readonly note: string | null }) {
  const formula = candidate.formula ?? null;
  return (
    <section className="mt-4" data-testid="formula">
      <h3 className="font-display text-section text-ink">{actionLabel(candidate.action)}</h3>
      {formula === null && note !== null ? <p className="mt-1 text-sm text-amber">{note}</p> : null}
      <dl className="text-sm">
        <Line
          label="Protects"
          sentence={formula === null ? null : `of ${formatRupees(formula.at_risk_paise)} at risk`}
          paise={candidate.protected_paise}
        />
        <Line
          label="Fraud that may still get through"
          sentence={
            formula === null
              ? null
              : `${percent(formula.mule_probability)} mule × (${formatRupees(formula.at_risk_paise)} at risk − ${formatRupees(formula.protected_paise)} protected)`
          }
          paise={candidate.fraud_harm_paise}
        />
        <Line
          label="Harm if the customer is innocent"
          sentence={
            formula === null
              ? null
              : `(100% − ${percent(formula.mule_probability)}) × ${formula.restriction_days} days × ${formatRupees(formula.restriction_day_cost_paise)} a day × segment weight ${formula.segment_weight} × ${percent(formula.share_restricted)} restricted`
          }
          paise={candidate.genuine_harm_paise}
        />
        <Line
          label="Review cost"
          sentence={
            formula === null
              ? null
              : formula.analyst_cost_paise === null
                ? "no analyst needed"
                : `one analyst approval, ${formatRupees(formula.analyst_cost_paise)}`
          }
          paise={candidate.review_cost_paise}
        />
        <Line label="Expected harm" sentence={null} paise={candidate.expected_harm_paise} />
      </dl>
    </section>
  );
}

/** All candidates, then the breakdown of the picked one. */
export function CandidateOptions({ decision }: { readonly decision: Decision }) {
  const [picked, setPicked] = useState(decision.chosen_action);
  const shown = decision.candidates.find((candidate) => candidate.action === picked);
  return (
    <>
      <div data-testid="candidates-table-box">
        <table className="w-full text-sm" data-testid="candidates-table">
          <thead>
            <tr className="text-left text-small text-label">
              <th className="py-1 font-medium">Option</th>
              <th className="py-1 pl-3 text-right font-medium">Protects</th>
              <th className="py-1 pl-3 text-right font-medium">Harm</th>
            </tr>
          </thead>
          <tbody>
            {decision.candidates.map((candidate) => {
              const chosen = candidate.action === decision.chosen_action;
              return (
                <tr
                  key={candidate.action}
                  data-testid="candidate-row"
                  className={`border-t border-line-subtle ${candidate.action === picked ? "bg-ink/10" : ""}`}
                >
                  <td className="py-1 pr-2">
                    <button
                      type="button"
                      aria-pressed={candidate.action === picked}
                      className="min-h-11 cursor-pointer text-left"
                      onClick={() => setPicked(candidate.action)}
                    >
                      <span className={candidate.precondition_met ? "text-ink" : "text-muted"}>
                        {actionLabel(candidate.action)}
                      </span>
                      <span className={`block text-small ${chosen ? "text-ember-text" : "text-muted"}`}>
                        {chosen
                          ? "chosen, lowest harm"
                          : candidate.precondition_met
                            ? "allowed"
                            : `not allowed: ${candidate.unmet_reason ?? "reason not stored"}`}
                      </span>
                    </button>
                  </td>
                  <td className="whitespace-nowrap py-1 pl-3 text-right font-mono text-muted">
                    {formatRupees(candidate.protected_paise)}
                  </td>
                  <td
                    className={`whitespace-nowrap py-1 pl-3 text-right font-mono ${chosen ? "text-ember-text" : "text-ink"}`}
                    data-testid={chosen ? "chosen-candidate-harm" : undefined}
                  >
                    {formatRupees(candidate.expected_harm_paise)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {shown === undefined ? null : <Breakdown candidate={shown} note={decision.formula_note} />}
    </>
  );
}
