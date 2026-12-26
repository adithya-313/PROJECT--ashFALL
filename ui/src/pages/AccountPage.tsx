// File: ui/src/pages/AccountPage.tsx
// Purpose: The account page, built only from GET /accounts/{id}: the risk chart of sent and received payments, the
// picked payment, the risk of the account itself, the reports (labels) about it and its recent payments.

import { useState } from "react";

import { Link, useNavigate, useParams } from "react-router";

import { AccountRiskSection } from "@/account/AccountRiskSection";
import { RiskChart, timeRange } from "@/account/RiskChart";
import type { AccountPoint } from "@/account/RiskChart";
import { fetchAccount } from "@/api/engine/client";
import type { AccountResponse } from "@/api/engine/client";
import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { formatIstDateTime, formatRupees } from "@/lib/format";
import { formatCalibratedScore } from "@/live/format";
import { StatusChip } from "@/live/StatusShape";

/** The account page. */
export function AccountPage() {
  const { accountId } = useParams<{ accountId: string }>();
  const { bank } = useBank();
  const account = accountId ?? "";
  // Keyed, so a selection made on one account never carries to another.
  return <Account key={`${bank}:${account}`} bank={bank} account={account} />;
}

function Account({ bank, account }: { readonly bank: string; readonly account: string }) {
  const navigate = useNavigate();
  const state = useEndpoint<AccountResponse>({
    key: `account:${bank}:${account}`,
    load: (signal) => fetchAccount(bank, account, signal),
    isEmpty: (data) =>
      data.sent.length === 0 && data.received.length === 0 && data.labels.length === 0 && data.recent_payments.length === 0,
  });

  return (
    <article>
      <div className="mb-4 flex flex-wrap items-center gap-4">
        <h1 className="break-all font-mono text-title font-semibold text-ink">{account}</h1>
        <button type="button" className="ctl" onClick={() => void navigate(-1)}>
          Back
        </button>
      </div>
      {state.kind === "loading" ? <Loading label="account payments" /> : null}
      {state.kind === "empty" ? (
        <Empty title="Nothing recorded for this account" message="This bank holds no payments or labels for the account in the URL." />
      ) : null}
      {state.kind === "unavailable" ? <Unavailable /> : null}
      {state.kind === "ready" ? <AccountBody bank={bank} data={state.data} /> : null}
    </article>
  );
}

/** The picked payment's details. */
function Selected({
  bank,
  point,
  data,
}: {
  readonly bank: string;
  readonly point: AccountPoint;
  readonly data: AccountResponse;
}) {
  const known = data.labels.filter((label) => Date.parse(label.arrival_time) <= Date.parse(point.event_time));
  const sent = data.sent.some((item) => item.payment_id === point.payment_id);
  const rows = [
    { label: "Payment", value: point.payment_id },
    { label: "Direction", value: sent ? "sent" : "received" },
    { label: "Time", value: formatIstDateTime(point.event_time) },
  ];
  return (
    <section className="box p-4" data-testid="account-detail">
      <div data-testid="account-verdict">
        <StatusChip decision={point.decision} />
      </div>
      <dl className="mt-3 space-y-1 text-sm">
        {rows.map((row) => (
          <div key={row.label} className="flex justify-between gap-3">
            <dt className="text-muted">{row.label}</dt>
            <dd className="break-all text-right font-mono text-ink">{row.value}</dd>
          </div>
        ))}
        <div className="flex justify-between gap-3">
          <dt className="text-muted">Calibrated probability</dt>
          <dd className="font-mono text-ink" data-testid="account-score">
            {formatCalibratedScore(point.score_calibrated)}
          </dd>
        </div>
        <div className="flex justify-between gap-3">
          <dt className="text-muted">Decided by</dt>
          <dd className="font-mono text-ink" data-testid="account-decision-path">
            {point.decision_path ?? "—"}
          </dd>
        </div>
      </dl>
      <p className="mt-3 text-small text-muted">Reason codes at decision time</p>
      <ul className="font-mono text-small text-ink" data-testid="account-reason-codes">
        {(point.reason_codes ?? []).map((code) => (
          <li key={code}>{code}</li>
        ))}
        {(point.reason_codes ?? []).length === 0 ? <li>—</li> : null}
      </ul>
      <p className="mt-3 text-small text-muted">Reports known at this payment</p>
      <ul className="text-small text-ink" data-testid="account-labels-at-point">
        {known.map((label) => (
          <li key={label.label_id}>
            {label.verdict}, arrived {formatIstDateTime(label.arrival_time)}
          </li>
        ))}
        {known.length === 0 ? <li>—</li> : null}
      </ul>
      <Link
        className="btn mt-4 w-full"
        to={`/engine/live?bank=${encodeURIComponent(bank)}&payment=${encodeURIComponent(point.payment_id)}`}
        data-testid="xray-link"
      >
        Investigate this payment
      </Link>
    </section>
  );
}

function AccountBody({ bank, data }: { readonly bank: string; readonly data: AccountResponse }) {
  const points = [...data.sent, ...data.received];
  const [picked, setPicked] = useState<string | null>(null);
  const [cursor, setCursor] = useState(() => timeRange(data).to);
  const selected = points.find((point) => point.payment_id === picked) ?? data.sent[0] ?? data.received[0];

  return (
    <>
      <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_360px]">
        <div className="min-w-0 space-y-4">
          <section className="box overflow-hidden">
            <div className="flex flex-wrap items-baseline justify-between gap-2 px-4 pt-3">
              <h2 className="font-display text-section text-ink">Risk of each payment</h2>
              <p className="text-small text-muted">Filled marks were sent, hollow ones received</p>
            </div>
            {data.sent_truncated || data.received_truncated ? (
              <p className="px-4 text-small text-muted" data-testid="truncated-note">
                showing the latest 2000
              </p>
            ) : null}
            <p className="px-4 text-small text-label">
              Calibrated probability. The warn and hold lines apply to the raw score, so they are not drawn here.
            </p>
            <RiskChart
              data={data}
              cursor={cursor}
              onCursorChange={setCursor}
              selectedPaymentId={selected?.payment_id ?? null}
              onSelect={setPicked}
            />
          </section>

          <AccountRiskSection history={data.account_risk} />

          <section className="box overflow-hidden">
            <h2 className="px-4 py-3 font-display text-section text-ink">Recent payments</h2>
            <div className="overflow-x-auto" data-testid="recent-payments">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-y border-line text-left text-small text-label">
                    <th className="px-4 py-2 font-medium">Time</th>
                    <th className="px-2 py-2 text-right font-medium">Amount</th>
                    <th className="px-4 py-2 font-medium">With</th>
                    <th className="px-2 py-2 font-medium">Decision</th>
                    <th className="px-4 py-2 text-right font-medium">Probability</th>
                  </tr>
                </thead>
                <tbody>
                  {data.recent_payments.map((payment) => (
                    <tr key={payment.payment_id} className="border-b border-line-subtle">
                      <td className="whitespace-nowrap px-4 py-2 font-mono text-muted">
                        {formatIstDateTime(payment.event_time)}
                      </td>
                      <td className="whitespace-nowrap px-2 py-2 text-right font-mono text-ink">
                        {payment.amount_paise == null ? "—" : formatRupees(payment.amount_paise)}
                      </td>
                      <td className="max-w-[220px] truncate px-4 py-2 text-muted">
                        {payment.sender_account_id === data.account_id
                          ? `to ${payment.receiver_vpa ?? "—"}`
                          : `from ${payment.sender_account_id ?? "—"}`}
                      </td>
                      <td className="px-2 py-2">
                        <StatusChip decision={payment.decision} />
                      </td>
                      <td className="px-4 py-2 text-right font-mono text-ink">
                        {formatCalibratedScore(payment.score_calibrated)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>

        <div className="space-y-4">
          {selected === undefined ? null : <Selected bank={bank} point={selected} data={data} />}
          <section className="box p-4" data-testid="labels-lane">
            <h2 className="font-display text-section text-ink">Reports about this account</h2>
            {data.labels.length === 0 ? <p className="mt-2 text-sm text-muted">No reports.</p> : null}
            <ul>
              {data.labels.map((label) => (
                <li
                  key={label.label_id}
                  className={`border-b border-line-subtle py-2 text-sm ${Date.parse(label.arrival_time) > cursor ? "opacity-35" : ""}`}
                >
                  <p className="text-ink">
                    {label.source}: {label.verdict}
                  </p>
                  <p className="text-small text-muted">
                    {label.claimed_type == null ? "" : `${label.claimed_type}, `}
                    {label.payment_ids?.length ?? 0} payments, arrived {formatIstDateTime(label.arrival_time)}
                  </p>
                </li>
              ))}
            </ul>
          </section>
        </div>
      </div>
      <div data-testid="ready-count" className="hidden">
        {points.length}
      </div>
    </>
  );
}
