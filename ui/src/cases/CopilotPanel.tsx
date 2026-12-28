// File: ui/src/cases/CopilotPanel.tsx
// Purpose: "Why this case was opened": the copilot's stored explanation, with a mark on every value that was found
// again in its record. It loads by itself, so the rest of the case page works when the copilot is off or fails.
//
// What the reader must always be able to tell apart:
//   the explanation   belongs to the decision and never changes
//   what is not known written by our own code, not by the model
//   since then        newer scores, which had no part in the decision

import { Check, ChevronDown, CircleAlert, X } from "lucide-react";

import { fetchCaseExplanation } from "@/api/engine/copilot";
import type { CaseExplanation } from "@/api/engine/copilot";
import { FactLine } from "@/components/Facts";
import { useEndpoint } from "@/hooks/useEndpoint";
import { groundingSummary, recordName, scoreSource } from "@/lib/copilot";
import { formatIstDateTime } from "@/lib/format";
import { formatRawScore } from "@/live/format";

type Sentence = CaseExplanation["sentences"][number];
type Claims = ReadonlyMap<string, CaseExplanation["claims"][number]>;

/** One stored value inside a sentence. The mark says whether the checker found the same value in its record. */
function Value({ text, claim }: { readonly text: string; readonly claim: CaseExplanation["claims"][number] | undefined }) {
  const verified = claim?.verified === true;
  const Mark = verified ? Check : X;
  return (
    <span
      className={`rounded-sm font-medium text-ink underline decoration-1 underline-offset-4 ${verified ? "decoration-violet" : "decoration-ember"}`}
      data-testid="copilot-value"
      data-verified={verified}
    >
      {text}
      <Mark aria-hidden="true" className={`ml-0.5 inline h-3 w-3 -translate-y-1 ${verified ? "text-violet" : "text-ember-text"}`} />
      <span className="sr-only">{verified ? " (verified)" : " (not verified)"}</span>
    </span>
  );
}

/** A sentence, put together from ordinary words and stored values. */
function Words({ sentence, claims }: { readonly sentence: Sentence; readonly claims: Claims }) {
  return (
    <>
      {sentence.map((piece, index) =>
        piece.fact === null ? <span key={index}>{piece.text}</span> : <Value key={index} text={piece.text} claim={claims.get(piece.fact)} />,
      )}
    </>
  );
}

/** The text that passed its check, what is not known, and the record behind every value. */
function Checked({ explanation }: { readonly explanation: CaseExplanation }) {
  const claims: Claims = new Map(explanation.claims.map((claim) => [claim.fact, claim]));
  return (
    <>
      <div className="mt-3 max-w-[68ch] space-y-2 text-sm leading-7 text-muted" data-testid="copilot-text">
        {explanation.sentences.map((sentence, index) => (
          <p key={index}>
            <Words sentence={sentence} claims={claims} />
          </p>
        ))}
      </div>
      {explanation.cautions.length === 0 ? null : (
        <div className="mt-4 border-l-2 border-amber pl-4" data-testid="copilot-cautions">
          <h3 className="flex items-center gap-2 text-sm font-medium text-ink">
            <CircleAlert aria-hidden="true" className="h-4 w-4 text-amber" /> What is not certain
          </h3>
          <ul className="mt-1.5 max-w-[66ch] space-y-1.5 text-sm leading-6 text-muted">
            {explanation.cautions.map((sentence, index) => (
              <li key={index}>
                <Words sentence={sentence} claims={claims} />
              </li>
            ))}
          </ul>
        </div>
      )}
      <details className="group mt-4 border-t border-line-subtle pt-1">
        <summary className="flex min-h-11 cursor-pointer items-center justify-between gap-3 text-small text-muted hover:text-ink" data-testid="copilot-summary">
          {groundingSummary(explanation.claims)}
          <ChevronDown aria-hidden="true" className="h-4 w-4 shrink-0 transition-transform group-open:rotate-180 motion-reduce:transition-none" />
        </summary>
        <ul className="pb-2">
          {explanation.claims.map((claim) => (
            <li key={claim.fact} className="flex flex-wrap items-baseline justify-between gap-x-4 border-b border-line-subtle py-2 text-small last:border-b-0">
              <span className="min-w-0 break-words text-ink">{claim.shown}</span>
              <span className="text-muted">
                {recordName(claim.table)}, {claim.verified ? "verified" : "not verified"}
              </span>
            </li>
          ))}
        </ul>
      </details>
    </>
  );
}

/** What the panel says when there is no text to show. */
const NO_TEXT: Record<Exclude<CaseExplanation["state"], "checked">, string> = {
  waiting: "No explanation has been written for this case yet. Everything else on this page is complete without it.",
  refused: "The copilot wrote a text that did not pass the check of its values, so it is not shown.",
};

/** Newer scores of the account, clearly apart from the explanation. */
function SinceThen({ explanation }: { readonly explanation: CaseExplanation }) {
  const { score, since_then: later } = explanation;
  if (later.state === "none") {
    return null;
  }
  return (
    <div className="mt-4 border-t border-line pt-3" data-testid="copilot-since-then">
      <h3 className="text-sm font-medium text-ink">Since then</h3>
      {later.state === "unavailable" ? (
        <p className="mt-1 text-small text-muted">The store of the scores does not answer, so newer scores cannot be shown now.</p>
      ) : (
        <>
          <p className="mt-1 text-small text-muted">
            Newer raw scores of the account. They had no part in this decision
            {score.raw_score === null ? "." : `, which used the raw score ${formatRawScore(score.raw_score)}.`}
          </p>
          <ul className="mt-1 max-h-40 overflow-auto">
            {later.points.map((point) => (
              <li key={`${point.source}:${point.moment}`} className="flex justify-between gap-4 py-1.5 text-small">
                <span className="text-muted">
                  {formatIstDateTime(point.moment)}, {point.source === "live" ? "live" : "day close"}
                </span>
                <span className="font-mono text-ink">{formatRawScore(point.raw_score)}</span>
              </li>
            ))}
          </ul>
        </>
      )}
    </div>
  );
}

/** The panel on the case page. */
export function CopilotPanel({ bank, caseId }: { readonly bank: string; readonly caseId: number }) {
  const state = useEndpoint<CaseExplanation>({
    key: `case-explanation:${bank}:${caseId}`,
    load: (signal) => fetchCaseExplanation(bank, caseId, signal),
    isEmpty: () => false,
  });
  const explanation = state.kind === "ready" ? state.data : null;
  return (
    <section className="box p-5" aria-label="Why this case was opened" data-testid="copilot" data-state={explanation?.state ?? state.kind}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="font-display text-section text-ink">Why this case was opened</h2>
        <p className="text-small text-label">
          {explanation?.state === "checked" && explanation.written_at !== null
            ? `Written by the copilot, ${formatIstDateTime(explanation.written_at)}`
            : "Copilot"}
        </p>
      </div>
      {state.kind === "loading" ? <p className="mt-3 text-sm text-muted">Loading the explanation</p> : null}
      {state.kind === "unavailable" ? (
        <p className="mt-3 text-sm text-muted">The explanation cannot be read now. The rest of the case is not affected.</p>
      ) : null}
      {explanation === null ? null : (
        <>
          {explanation.state === "checked" ? (
            <Checked explanation={explanation} />
          ) : (
            <p className="mt-3 max-w-[68ch] text-sm text-muted">{NO_TEXT[explanation.state]}</p>
          )}
          <dl className="mt-3 border-t border-line pt-1" data-testid="copilot-score">
            <FactLine label="Score used">{scoreSource(explanation.score.source)}</FactLine>
            {explanation.score.scored_at === null ? null : <FactLine label="Made for">{formatIstDateTime(explanation.score.scored_at)}</FactLine>}
          </dl>
          <SinceThen explanation={explanation} />
        </>
      )}
    </section>
  );
}
