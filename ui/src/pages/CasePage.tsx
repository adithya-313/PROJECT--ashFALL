// File: ui/src/pages/CasePage.tsx
// Purpose: One account under review: the money around it, the reports the bank holds, how the engine priced every
// option, the copilot's explanation, and the verdict panel. It reads GET /cases/{id} and the account's payments; the
// explanation loads by itself, so the page works without it. The account endpoint answers 404
// when the bank holds no payment for the account; the page then says so instead of failing.

import { useState } from "react";

import { Link, useParams } from "react-router";

import { CandidateOptions } from "@/actions/CandidateOptions";
import { fetchAccount, fetchCase } from "@/api/engine/client";
import type { AccountResponse, CaseDetailResponse } from "@/api/engine/client";
import { orMissing } from "@/api/http";
import { CaseTrace } from "@/cases/CaseTrace";
import { CopilotPanel } from "@/cases/CopilotPanel";
import { DecidePanel } from "@/cases/DecidePanel";
import { ActionStatus } from "@/components/ActionStatus";
import { FactLine } from "@/components/Facts";
import { MoneyFlow } from "@/components/MoneyFlow";
import type { FlowPayment, FlowSide } from "@/components/MoneyFlow";
import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { VerdictMark } from "@/components/VerdictMark";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { actionLabel, expiryLabel } from "@/lib/actions";
import { paymentsToDraw, sourceWord } from "@/lib/cases";
import { formatIstDate, formatIstDateTime, formatRupees } from "@/lib/format";
import { statusWord } from "@/live/StatusShape";

/** The most payments drawn on one side of the picture. */
const DRAWN = 5;

type RecentPayment = AccountResponse["recent_payments"][number];

interface Loaded {
  /** Null when the bank has no such case. */
  readonly detail: CaseDetailResponse | null;
  /** Null when the bank holds no payment for the account. */
  readonly account: AccountResponse | null;
}

/** The case page. */
export function CasePage() {
  const { caseId } = useParams<{ caseId: string }>();
  const { bank, banks } = useBank();
  // Until the bank list has loaded, "bank" is only the default. Asking it for another bank's row would answer 404.
  if (banks.kind === "loading") {
    return <Loading label="the case" />;
  }
  // Keyed, so a verdict half typed for one case never carries to another.
  return <Case key={`${bank}:${caseId ?? ""}`} bank={bank} caseId={caseId ?? ""} />;
}

function Case({ bank, caseId }: { readonly bank: string; readonly caseId: string }) {
  const [closed, setClosed] = useState<CaseDetailResponse | null>(null);
  const state = useEndpoint<Loaded>({
    key: `case:${bank}:${caseId}`,
    load: async (signal) => {
      const detail = await orMissing(fetchCase(bank, caseId, signal));
      const account = detail === null ? null : await orMissing(fetchAccount(bank, detail.account_id, signal));
      return { detail, account };
    },
    isEmpty: (data) => data.detail === null,
  });
  if (state.kind === "ready" && state.data.detail !== null) {
    return <CaseBody bank={bank} detail={closed ?? state.data.detail} account={state.data.account} onClosed={setClosed} />;
  }
  return (
    <article>
      <h1 className="mb-4 font-display text-2xl font-semibold text-ink">Case {caseId}</h1>
      {state.kind === "loading" ? <Loading label="the case" /> : null}
      {state.kind === "empty" ? <Empty title="No such case" message="This bank has no case with the number in the URL." /> : null}
      {state.kind === "unavailable" ? <Unavailable /> : null}
    </article>
  );
}

function CaseBody({ bank, detail, account, onClosed }: {
  readonly bank: string;
  readonly detail: CaseDetailResponse;
  readonly account: AccountResponse | null;
  readonly onClosed: (closed: CaseDetailResponse) => void;
}) {
  const accountPath = `/engine/accounts/${encodeURIComponent(detail.account_id)}?bank=${bank}`;
  const recent = account?.recent_payments ?? [];

  function toFlow(payment: RecentPayment): FlowPayment {
    return {
      id: payment.payment_id,
      decision: payment.decision,
      title: formatRupees(payment.amount_paise),
      note: `${statusWord(payment.decision)}, ${formatIstDate(payment.event_time)}`,
      to: `/engine/payments/${encodeURIComponent(payment.payment_id)}?bank=${bank}`,
    };
  }

  /** One side of the picture: amounts are known for the newest 20 payments, the rest are counted. */
  function side(heading: string, direction: "in" | "out", payments: RecentPayment[], total: number): FlowSide {
    const drawn = paymentsToDraw(payments, DRAWN);
    return {
      heading,
      direction,
      payments: drawn.map(toFlow),
      folded: total > drawn.length ? { count: total - drawn.length, to: accountPath } : null,
      none: "None recorded",
    };
  }

  const received = recent.filter((payment) => payment.sender_account_id !== detail.account_id);
  const sent = recent.filter((payment) => payment.sender_account_id === detail.account_id);

  return (
    <article>
      <nav aria-label="Trail" className="mb-3 text-sm text-muted">
        <Link className="hover:text-ink" to={`/engine/cases?bank=${bank}`}>
          Cases
        </Link>
        <span className="mx-2">/</span>
        <span className="text-ink">Case {detail.case_id}</span>
      </nav>
      <div className="mb-5 flex flex-wrap items-center gap-x-4 gap-y-2">
        <h1 className="break-all font-mono text-title font-semibold text-ink">{detail.account_id}</h1>
        <VerdictMark verdict={detail.verdict} unknown="Waiting for a verdict" />
        <span className="ml-auto text-small text-muted">Opened {formatIstDateTime(detail.opened_at)}</span>
      </div>

      <div className="grid items-start gap-5 min-[1081px]:grid-cols-[minmax(0,1fr)_400px]">
        <div className="min-w-0 space-y-5">
          <CopilotPanel bank={bank} caseId={detail.case_id} />
          <section className="box overflow-hidden">
            <h2 className="border-b border-line px-5 py-3.5 font-display text-section text-ink">Money around this account</h2>
            {account === null ? (
              <p className="p-5 text-sm text-muted">This bank holds no payments for the account.</p>
            ) : (
              <MoneyFlow
                label={`Payments to and from ${detail.account_id}`}
                left={side("Money in", "in", received, account.received.length)}
                chain={[{ title: detail.account_id, note: `${detail.account_type}, open account`, decision: null, to: accountPath }]}
                right={side("Money out", "out", sent, account.sent.length)}
              />
            )}
          </section>

          <section className="box p-5">
            <h2 className="font-display text-section text-ink">What the bank was told</h2>
            {detail.labels.length === 0 ? (
              <p className="mt-2 text-sm text-muted">No report names this account in this run.</p>
            ) : (
              <ul className="mt-2" data-testid="case-labels">
                {detail.labels.map((label) => (
                  <li
                    key={`${label.source}:${label.label_id}`}
                    className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-line-subtle py-2.5 text-sm last:border-b-0"
                  >
                    <VerdictMark verdict={label.verdict} unknown="" />
                    <span className="text-ink">{sourceWord(label.source)}</span>
                    {label.claimed_type === null ? null : <span className="text-muted">{label.claimed_type}</span>}
                    <span className="ml-auto text-small text-muted">{formatIstDateTime(label.arrival_time)}</span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>

        <div className="space-y-5 min-[1081px]:sticky min-[1081px]:top-[130px] min-[1081px]:row-span-2">
          <DecidePanel bank={bank} detail={detail} onClosed={onClosed} />
          <section className="box p-5">
            <h2 className="font-display text-section text-ink">What the engine did</h2>
            <dl className="mt-2">
              <FactLine label="Mule probability">{(detail.decision.mule_probability * 100).toFixed(1)}%</FactLine>
              <FactLine label="Balance">{formatRupees(detail.decision.balance_paise)}</FactLine>
              <FactLine label="Complaints">{detail.decision.complaint_ids.length}</FactLine>
              <FactLine label="Expected harm">{formatRupees(detail.decision.expected_harm_paise)}</FactLine>
            </dl>
            <ul className="mt-2 border-t border-line" data-testid="case-actions">
              {detail.actions.map((action) => (
                <li key={action.action_id} className="border-b border-line-subtle py-2.5 last:border-b-0">
                  <Link className="flex min-h-11 items-center justify-between gap-3 hover:text-ink" to={`/engine/actions?bank=${bank}&action=${action.action_id}`}>
                    <span className="text-sm text-ink">
                      {actionLabel(action.action)}
                      <span className="block text-small text-muted">
                        {formatRupees(action.amount_paise)}, {expiryLabel(action)}
                      </span>
                    </span>
                    <ActionStatus status={action.status} />
                  </Link>
                </li>
              ))}
            </ul>
            {detail.approval_tasks.some((task) => task.status === "open") ? (
              <Link className="ctl mt-3 w-full" to={`/engine/approvals?bank=${bank}`}>
                Answer the approval
              </Link>
            ) : null}
          </section>
        </div>

        <section className="box min-w-0 p-5">
          <h2 className="mb-2 font-display text-section text-ink">How the engine priced each option</h2>
          <CandidateOptions decision={detail.decision} />
        </section>
      </div>
      <div className="mt-6">
        <CaseTrace bank={bank} runId={detail.run_id} accountId={detail.account_id} />
      </div>
      <div className="hidden" data-testid="ready-count">
        {detail.labels.length}
      </div>
    </article>
  );
}
