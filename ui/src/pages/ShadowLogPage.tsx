// File: ui/src/pages/ShadowLogPage.tsx
// Purpose: The shadow log from GET /shadow-log: every decision of the bank next to what it has learned since. The two
// totals and every outcome are the API's. An outcome stays unknown until a label arrives, and always when the
// receiving account is at another bank, because a bank cannot see another bank's labels.

import { useState } from "react";

import { Link } from "react-router";

import { fetchShadowLog } from "@/api/engine/client";
import type { ShadowLogResponse } from "@/api/engine/client";
import { Readout } from "@/components/Facts";
import { PageHeading } from "@/components/PageHeading";
import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { VerdictMark } from "@/components/VerdictMark";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { actionLabel } from "@/lib/actions";
import { sourceWord } from "@/lib/cases";
import { formatIstDateTime } from "@/lib/format";
import { formatCalibratedScore } from "@/live/format";
import { StatusChip } from "@/live/StatusShape";

const LIMIT = 200;

const DESCRIPTION = "What the engine answered, and what turned out to be true. Outcomes fill in by themselves as reports arrive.";

const KINDS = [
  { value: undefined, label: "All" },
  { value: "payment", label: "Payments" },
  { value: "account", label: "Accounts" },
];

const OUTCOMES = [
  { value: undefined, label: "Any outcome" },
  { value: true, label: "Known" },
  { value: false, label: "Still unknown" },
];

type Item = ShadowLogResponse["items"][number];

/** One decision. A payment opens its Investigate screen, an account decision opens the account. */
function LogRow({ bank, item }: { readonly bank: string; readonly item: Item }) {
  const payment = item.decision_kind === "payment";
  const to = payment
    ? `/engine/payments/${encodeURIComponent(item.reference)}?bank=${bank}`
    : `/engine/accounts/${encodeURIComponent(item.account_id)}?bank=${bank}`;
  return (
    <tr data-testid="log-row" className="border-b border-line-subtle">
      <td className="whitespace-nowrap px-4 py-2 text-small text-muted">{formatIstDateTime(item.decided_at)}</td>
      <td className="px-2 py-2">
        <Link className="flex min-h-11 flex-col justify-center break-all text-ink underline-offset-4 hover:underline" to={to}>
          {payment ? item.reference : item.account_id}
          <span className="text-small text-muted no-underline">{payment ? `from ${item.account_id}` : "account decision"}</span>
        </Link>
      </td>
      <td className="px-2 py-2 text-ink">{payment ? <StatusChip decision={item.answer} /> : actionLabel(item.answer)}</td>
      <td className="px-2 py-2 text-right font-mono text-ink">{formatCalibratedScore(item.probability)}</td>
      <td className="px-4 py-2">
        <VerdictMark verdict={item.outcome} unknown="Unknown" />
        {item.outcome_source === null || item.outcome_arrived_at === null ? null : (
          <span className="block text-small text-muted">
            {sourceWord(item.outcome_source)}, {formatIstDateTime(item.outcome_arrived_at)}
          </span>
        )}
      </td>
    </tr>
  );
}

/** The shadow log. */
export function ShadowLogPage() {
  const { bank } = useBank();
  // Keyed by bank, so a filter set for one bank never hides another bank's rows.
  return <ShadowLog key={bank} bank={bank} />;
}

function ShadowLog({ bank }: { readonly bank: string }) {
  const [kind, setKind] = useState<string | undefined>(undefined);
  const [hasOutcome, setHasOutcome] = useState<boolean | undefined>(undefined);
  const unfiltered = kind === undefined && hasOutcome === undefined;
  const state = useEndpoint<ShadowLogResponse>({
    key: `shadow:${bank}:${kind ?? "all"}:${String(hasOutcome)}`,
    load: (signal) => fetchShadowLog(bank, { kind, hasOutcome, limit: LIMIT }, signal),
    // With no filter, no rows means the bank decided nothing. A filter with no rows keeps the filters on screen.
    isEmpty: (data) => unfiltered && data.items.length === 0,
  });

  return (
    <article>
      <PageHeading title="Shadow log" description={DESCRIPTION} />
      {state.kind === "empty" ? <Empty title="No decisions yet" message="This bank has not decided anything." /> : null}
      {state.kind === "unavailable" ? <Unavailable /> : null}
      {state.kind === "loading" && unfiltered ? <Loading label="the shadow log" /> : null}
      {state.kind === "ready" || (state.kind === "loading" && !unfiltered) ? (
        <>
          <dl className="box mb-5 grid grid-cols-2 gap-px overflow-hidden bg-line-subtle">
            <Readout label="Decisions" value={state.kind === "ready" ? String(state.data.total) : "…"} testId="log-total" />
            <Readout label="Outcome known" value={state.kind === "ready" ? String(state.data.with_outcome) : "…"} testId="log-known" />
          </dl>
          <section className="box overflow-hidden">
            <div className="flex flex-wrap gap-2 p-2">
              <div className="seg flex-wrap" role="group" aria-label="Kind of decision">
                {KINDS.map((choice) => (
                  <button key={choice.label} type="button" className="seg-item" aria-pressed={kind === choice.value} onClick={() => setKind(choice.value)}>
                    {choice.label}
                  </button>
                ))}
              </div>
              <div className="seg flex-wrap" role="group" aria-label="Outcome">
                {OUTCOMES.map((choice) => (
                  <button
                    key={choice.label}
                    type="button"
                    className="seg-item"
                    aria-pressed={hasOutcome === choice.value}
                    onClick={() => setHasOutcome(choice.value)}
                  >
                    {choice.label}
                  </button>
                ))}
              </div>
            </div>
            {state.kind === "ready" ? <LogTable bank={bank} log={state.data} /> : <Loading label="the shadow log" />}
          </section>
        </>
      ) : null}
    </article>
  );
}

/** The decisions of one answer, newest first. */
function LogTable({ bank, log }: { readonly bank: string; readonly log: ShadowLogResponse }) {
  return (
    <>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[820px] text-sm" data-testid="log-table">
          <thead>
            <tr className="border-y border-line text-left text-small text-label">
              <th className="px-4 py-2 font-medium">Decided</th>
              <th className="px-2 py-2 font-medium">Payment or account</th>
              <th className="px-2 py-2 font-medium">The engine answered</th>
              <th className="px-2 py-2 text-right font-medium">Probability</th>
              <th className="px-4 py-2 font-medium">What turned out</th>
            </tr>
          </thead>
          <tbody>
            {log.items.map((item) => (
              <LogRow key={`${item.decision_kind}:${item.run_id}:${item.reference}`} bank={bank} item={item} />
            ))}
          </tbody>
        </table>
      </div>
      {log.items.length === 0 ? <p className="px-4 py-6 text-sm text-muted">No decision matches these filters.</p> : null}
      {log.truncated ? <p className="px-4 py-3 text-small text-label">Showing the newest {log.items.length}.</p> : null}
      <p className="px-4 pb-4 pt-2 text-small text-label">
        A payment to another bank stays unknown: a bank cannot see another bank&apos;s reports.
      </p>
      <div className="hidden" data-testid="ready-count">
        {log.items.length}
      </div>
    </>
  );
}
