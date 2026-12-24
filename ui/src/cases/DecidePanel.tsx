// File: ui/src/cases/DecidePanel.tsx
// Purpose: Where a person gives the verdict of one case. The choices are the API's verdict_choices, a reason is
// required, and the answer goes to POST /cases/{id}/decision and nowhere else. The panel shows "recorded" only after
// the API has answered with the closed case; a refusal shows the API's own words and keeps what was typed.

import { useState } from "react";

import { postCaseVerdict } from "@/api/engine/client";
import type { CaseDetailResponse } from "@/api/engine/client";
import { FactLine } from "@/components/Facts";
import { ReasonBox } from "@/components/ReasonBox";
import { VerdictMark } from "@/components/VerdictMark";
import { reasonIsUsable, verdictWord } from "@/lib/cases";
import { formatIstDateTime } from "@/lib/format";

type Verdict = CaseDetailResponse["verdict_choices"][number];

/** What each verdict says about the account. */
const MEANING: Record<Verdict, string> = {
  fraud: "This account moves money for fraudsters.",
  not_fraud: "This account belongs to an honest customer.",
};

/** The stored verdict of a closed case. */
function Recorded({ detail }: { readonly detail: CaseDetailResponse }) {
  return (
    <section className="box p-5" data-testid="recorded-verdict">
      <h2 className="font-display text-section text-ink">The verdict</h2>
      <p className="mt-2 text-lg">
        <VerdictMark verdict={detail.verdict} unknown="No verdict" />
      </p>
      <p className="mt-2 whitespace-pre-wrap break-words text-sm text-ink">{detail.reason}</p>
      <dl className="mt-3 border-t border-line pt-2">
        <FactLine label="Given by">{detail.reviewer === "simulated_analyst" ? "simulated analyst" : "a person"}</FactLine>
        {detail.closed_at === null ? null : <FactLine label="Closed">{formatIstDateTime(detail.closed_at)}</FactLine>}
      </dl>
    </section>
  );
}

/** The verdict form of an open case, or the stored verdict of a closed one. */
export function DecidePanel({ bank, detail, onClosed }: {
  readonly bank: string;
  readonly detail: CaseDetailResponse;
  /** Called with the closed case the API returned. */
  readonly onClosed: (closed: CaseDetailResponse) => void;
}) {
  const [verdict, setVerdict] = useState<Verdict | null>(null);
  const [reason, setReason] = useState("");
  const [sending, setSending] = useState(false);
  const [refusal, setRefusal] = useState<string | null>(null);

  if (detail.status === "closed") {
    return <Recorded detail={detail} />;
  }

  function send(chosen: Verdict): void {
    setSending(true);
    setRefusal(null);
    postCaseVerdict(bank, detail.case_id, { verdict: chosen, reason: reason.trim() })
      .then(onClosed)
      .catch((error: unknown) => {
        setRefusal(error instanceof Error ? error.message : "The verdict was not stored.");
        setSending(false);
      });
  }

  const locked = sending || !detail.can_decide;
  return (
    <section className="box p-5" data-testid="decide-panel">
      <h2 className="font-display text-section text-ink">Your verdict</h2>
      <div className="mt-3 grid gap-2" role="radiogroup" aria-label="Verdict">
        {detail.verdict_choices.map((choice) => (
          <label
            key={choice}
            className={`flex min-h-14 items-center gap-3 rounded-control border px-3 py-2 ${
              verdict === choice ? "border-ink bg-ink/10" : "border-line"
            } ${locked ? "cursor-not-allowed opacity-60" : "cursor-pointer hover:bg-ink/5"}`}
          >
            <input
              type="radio"
              name="verdict"
              value={choice}
              checked={verdict === choice}
              disabled={locked}
              onChange={() => setVerdict(choice)}
              className="h-5 w-5 accent-ink"
            />
            <span>
              <VerdictMark verdict={choice} unknown="" />
              <span className="block text-small text-muted">{MEANING[choice]}</span>
            </span>
          </label>
        ))}
      </div>
      <div className="mt-3">
        <ReasonBox value={reason} disabled={locked} onChange={setReason} />
      </div>
      {refusal === null ? null : (
        <p role="alert" className="mt-2 text-sm text-amber">
          Not stored: {refusal}
        </p>
      )}
      <button
        type="button"
        className="btn mt-3 w-full"
        disabled={locked || verdict === null || !reasonIsUsable(reason)}
        onClick={() => verdict !== null && send(verdict)}
      >
        {sending ? "Storing…" : verdict === null ? "Choose a verdict" : `Close as ${verdictWord(verdict)}`}
      </button>
      <p className="mt-3 text-small text-muted">
        {detail.can_decide
          ? "Stores one label about this account. The engine's action stays as it is: releasing a lien needs an appeal."
          : "Console writes are switched off on this machine, so cases can be read but not closed here."}
      </p>
    </section>
  );
}
