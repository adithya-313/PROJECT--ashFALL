// File: ui/src/actions/ActionCard.tsx
// Purpose: The side card of one action, from GET /actions/{id}: the action and amount, its status and dates, the
// case facts, and the Every option, Reasons and Appeal tabs.

import { useState } from "react";

import { Link } from "react-router";

import { fetchAction } from "@/api/engine/client";
import type { ActionDetailResponse } from "@/api/engine/client";
import { ActionStatus } from "@/components/ActionStatus";
import { SideCard } from "@/components/ui/SideCard";
import { useEndpoint } from "@/hooks/useEndpoint";
import { actionLabel, expiryLabel } from "@/lib/actions";
import { formatIstDateTime, formatRupees } from "@/lib/format";

import { CandidateOptions } from "./CandidateOptions";

const TABS = [
  { id: "options", label: "Every option" },
  { id: "reasons", label: "Reasons" },
  { id: "appeal", label: "Appeal" },
];

/** One labelled case fact. */
function Fact({ label, children }: { readonly label: string; readonly children: React.ReactNode }) {
  return (
    <div>
      <dt className="text-small text-muted">{label}</dt>
      <dd className="break-all font-mono text-ink">{children}</dd>
    </div>
  );
}

interface ActionCardProps {
  readonly bank: string;
  readonly actionId: number;
  readonly onClose: () => void;
}

/** The card for one action. The caller remounts it (by key) for another action. */
export function ActionCard({ bank, actionId, onClose }: ActionCardProps) {
  const [tab, setTab] = useState("options");
  const state = useEndpoint<ActionDetailResponse>({
    key: `action-detail:${bank}:${actionId}`,
    load: (signal) => fetchAction(bank, actionId, signal),
    isEmpty: () => false,
  });

  if (state.kind !== "ready") {
    return (
      <aside className="glass h-fit rounded-sheet p-4 text-sm text-muted" role="status">
        {state.kind === "loading" ? "Loading action detail…" : "This action's detail is unavailable."}
        <button type="button" className="ctl ml-3" onClick={onClose}>
          Close
        </button>
      </aside>
    );
  }

  const detail = state.data;
  const account = (
    <Link className="underline" to={`/engine/accounts/${encodeURIComponent(detail.account_id)}?bank=${bank}`}>
      {detail.account_id}
    </Link>
  );

  return (
    <SideCard
      label="Action explained"
      header={
        <div data-testid="action-detail-header">
          <h2 className="font-display text-xl font-semibold text-ink">
            {actionLabel(detail.action)} on <span className="whitespace-nowrap">{formatRupees(detail.amount_paise)}</span>
          </h2>
          <p className="mt-1 flex flex-wrap items-center gap-2 text-small text-muted">
            <ActionStatus status={detail.status} />
            Decided {formatIstDateTime(detail.decided_at)} · expires: {expiryLabel(detail)}
          </p>
        </div>
      }
      compactHeader={
        <span className="text-ink">
          {actionLabel(detail.action)} · {formatRupees(detail.amount_paise)}
        </span>
      }
      summary={
        <dl className="grid grid-cols-2 gap-3">
          <Fact label="Mule probability">{(detail.decision.mule_probability * 100).toFixed(1)}%</Fact>
          <Fact label="Balance">{formatRupees(detail.decision.balance_paise)}</Fact>
          <Fact label="Complaints">{detail.decision.complaint_ids.length}</Fact>
          <Fact label={`Account, ${detail.account_type}`}>{account}</Fact>
        </dl>
      }
      tabs={TABS}
      activeTab={tab}
      onTabChange={setTab}
      onClose={onClose}
    >
      {tab === "options" ? <CandidateOptions decision={detail.decision} /> : null}
      {tab === "reasons" ? (
        <ul className="space-y-2 text-sm text-ink" data-testid="reasons-list">
          {detail.decision.reasons.map((reason, index) => (
            <li key={index}>{reason}</li>
          ))}
          {detail.decision.reasons.length === 0 ? <li className="text-muted">No reasons stored.</li> : null}
        </ul>
      ) : null}
      {tab === "appeal" ? (
        <div data-testid="appeal-list">
          {detail.appeals.length === 0 ? (
            <p className="text-sm text-muted">No appeal has been made.</p>
          ) : (
            <ul className="space-y-2 text-sm">
              {detail.appeals.map((appeal) => (
                <li key={appeal.appeal_id} className="box p-3">
                  <p className="font-mono text-small text-muted">
                    appeal {appeal.appeal_id} · {appeal.status}
                  </p>
                  <p className="mt-1 break-words text-ink">{appeal.reason}</p>
                  <p className="mt-1 text-small text-muted">opened {formatIstDateTime(appeal.opened_at)}</p>
                </li>
              ))}
            </ul>
          )}
        </div>
      ) : null}
    </SideCard>
  );
}
