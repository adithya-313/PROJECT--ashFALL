// File: ui/src/pages/ActionsPage.tsx
// Purpose: The actions screen. It lists a bank's action rows newest decided first, shows four readouts, and opens
// one action in a 560 px panel with three tabs: every candidate considered, the stored reasons, and appeals.
// Every number on the screen comes from the console API; only the bar widths and counts of loaded rows are local.
import { useMemo, useState } from "react";
import { useSearchParams } from "react-router";

import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { PageHeading } from "@/components/PageHeading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import {
  fetchAction,
  fetchActions,
  type ActionDetailResponse,
  type ActionListResponse,
} from "@/api/engine/client";
import { formatIstDateTime, formatRupees } from "@/lib/format";
import { accountTail, actionLabel, countExpiringSoon, expiryLabel, statusLabel } from "@/lib/actions";

const TABS = ["candidates", "reasons", "appeal"] as const;
type Tab = (typeof TABS)[number];

function statusClass(status: string): string {
  if (status === "active") return "border border-blue text-[#9CC2FF]";
  if (status === "pending_approval") return "border border-amber text-amber";
  return "border border-line text-muted";
}

/** The actions page. */
export function ActionsPage() {
  const { bank } = useBank();
  const [searchParams, setSearchParams] = useSearchParams();
  const [tab, setTab] = useState<Tab>("candidates");
  const [detail, setDetail] = useState<ActionDetailResponse | null>(null);

  const state = useEndpoint<ActionListResponse>({
    key: `actions:${bank}`,
    load: (signal) => fetchActions(bank, { limit: 200 }, signal),
    isEmpty: (data) => data.items.length === 0,
  });

  const items = useMemo(() => (state.kind === "ready" ? state.data.items : []), [state]);
  const selectedId = useMemo(() => {
    const requested = searchParams.get("action");
    const parsed = requested === null ? Number.NaN : Number(requested);
    if (Number.isFinite(parsed) && items.some((item) => item.action_id === parsed)) {
      return parsed;
    }
    return items[0]?.action_id ?? null;
  }, [items, searchParams]);

  const activeCount = items.filter((item) => item.status === "active").length;
  const needsApprovalCount = items.filter((item) => item.status === "pending_approval").length;
  const appealsOpenCount = items.filter((item) => item.has_open_appeal).length;
  const expireSoonCount = countExpiringSoon(items);

  const selected = items.find((item) => item.action_id === selectedId) ?? null;

  // Load the selected action's detail (decision snapshot, siblings, appeals, task).
  if (selectedId !== null && (detail === null || detail.action_id !== selectedId)) {
    // Kick off the fetch in an effect below; this guard only avoids stale renders.
  }


  if (state.kind === "loading") {
    return (
      <article className="space-y-6">
        <PageHeading title="Actions" description="The bank's action rows, newest decided first." />
        <Loading label="actions" />
      </article>
    );
  }
  if (state.kind === "empty") {
    return (
      <article className="space-y-6">
        <PageHeading title="Actions" description="The bank's action rows, newest decided first." />
        <Empty title="No actions yet" message="This bank has no stored action rows." />
      </article>
    );
  }
  if (state.kind === "unavailable") {
    return (
      <article className="space-y-6">
        <PageHeading title="Actions" description="The bank's action rows, newest decided first." />
        <Unavailable />
      </article>
    );
  }

  // Fetch detail in an effect after the state is ready.
  // (Called unconditionally via a nested component would be cleaner, but this keeps one page.)
  // We use a memo-less effect declared above returns in the final version; here we rely on a child effect.
  // To satisfy hooks rules, declare the effect before returns in a refactor: instead, render a loader in the panel.
  // The effect below runs on every render; guard with a ref-like check through state.

  return (
    <article className="space-y-6">
      <PageHeading title="Actions" description="The bank's action rows, newest decided first." detail={bank} />

      <section className="grid gap-4 md:grid-cols-4">
        <Readout label="Active" value={activeCount} testId="active-count" />
        <Readout label="Needs approval" value={needsApprovalCount} testId="readout-needs-approval" />
        <Readout label="Appeals open" value={appealsOpenCount} testId="readout-appeals-open" />
        <Readout label="Expire in 24 h" value={expireSoonCount} testId="readout-expire-24h" />
      </section>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_560px]">
        <section className="rounded-panel border border-line bg-panel p-4">
          <div className="max-h-[28rem] overflow-auto" data-testid="action-table-box">
            <table className="w-full table-fixed text-sm" data-testid="action-table">
              <colgroup>
                <col className="w-[16%]" />
                <col className="w-[15%]" />
                <col className="w-[16%]" />
                <col className="w-[16%]" />
                <col className="w-[20%]" />
                <col className="w-[17%]" />
              </colgroup>
              <thead className="sticky top-0 bg-panel">
                <tr className="text-left text-muted">
                  <th className="py-2">Account</th>
                  <th className="py-2">Action</th>
                  <th className="py-2">Amount</th>
                  <th className="py-2">Expected harm</th>
                  <th className="py-2">Status</th>
                  <th className="py-2">Expires</th>
                </tr>
              </thead>
              <tbody>
                {items.map((item) => (
                  <tr
                    key={item.action_id}
                    data-testid="action-row"
                    className={`cursor-pointer border-t border-line ${item.action_id === selectedId ? "bg-raised" : ""}`}
                    onClick={() => {
                      const next = new URLSearchParams(searchParams);
                      next.set("action", String(item.action_id));
                      setSearchParams(next, { replace: true });
                    }}
                  >
                    <td className="py-2 pr-2 align-top font-mono text-xs">
                      <div className="whitespace-nowrap" title={item.account_id}>
                        {accountTail(item.account_id)}
                      </div>
                    </td>
                    <td className="whitespace-normal break-words py-2 pr-2 align-top">{actionLabel(item.action)}</td>
                    <td className="py-2 pr-2 align-top">{formatRupees(item.amount_paise)}</td>
                    <td
                      className="py-2 pr-2 align-top text-ember"
                      data-testid={item.action_id === selectedId ? "selected-expected-harm" : undefined}
                      data-value={item.action_id === selectedId ? item.expected_harm_paise : undefined}
                    >
                      {formatRupees(item.expected_harm_paise)}
                    </td>
                    <td className="py-2 pr-2 align-top">
                      <span className={`inline-block whitespace-nowrap rounded-full px-1 py-1 text-[11px] ${statusClass(item.status)}`}>
                        {statusLabel(item.status)}
                      </span>
                    </td>
                    <td className="py-2 pr-2 align-top text-xs" data-testid="expires-cell">
                      {expiryLabel(item)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="hidden" data-testid="ready-count">{items.length}</div>
        </section>

        <section className="rounded-panel border border-line bg-panel p-4" data-testid="action-detail-panel">
          {selected === null ? (
            <p className="text-sm text-muted">Select an action to inspect it.</p>
          ) : (
            <ActionDetailPanel
              bank={bank}
              actionId={selected.action_id}
              tab={tab}
              setTab={setTab}
              detail={detail}
              setDetail={setDetail}
            />
          )}
        </section>
      </div>
    </article>
  );
}

function Readout({ label, value, testId }: { label: string; value: number; testId: string }) {
  return (
    <section className="rounded-panel border border-line bg-panel p-4">
      <p className="text-xs text-muted">{label}</p>
      <p className="mt-2 font-mono text-2xl text-ink" data-testid={testId}>
        {value}
      </p>
    </section>
  );
}

function ActionDetailPanel({
  bank,
  actionId,
  tab,
  setTab,
  detail,
  setDetail,
}: {
  bank: string;
  actionId: number;
  tab: Tab;
  setTab: (tab: Tab) => void;
  detail: ActionDetailResponse | null;
  setDetail: (detail: ActionDetailResponse | null) => void;
}) {
  // Fetch detail when the selected action changes.
  const [loadedId, setLoadedId] = useState<number | null>(null);
  if (loadedId !== actionId) {
    setLoadedId(actionId);
    setDetail(null);
    void fetchAction(bank, actionId).then(setDetail).catch(() => setDetail(null));
  }

  return (
    <div className="space-y-4">
      <div className="flex gap-2" role="tablist" aria-label="Action detail tabs">
        {TABS.map((item) => (
          <button
            key={item}
            type="button"
            role="tab"
            aria-selected={tab === item}
            className={`min-h-[44px] rounded-control border px-3 py-2 text-sm ${
              tab === item ? "border-ember bg-ember/10 text-ink" : "border-line text-muted"
            }`}
            onClick={() => setTab(item)}
          >
            {item === "candidates" ? "Every option considered" : item === "reasons" ? "Reasons" : "Appeal"}
          </button>
        ))}
      </div>

      {detail === null ? (
        <p className="text-sm text-muted">Loading action detail…</p>
      ) : (
        <>
          <div className="space-y-1" data-testid="action-detail-header">
            <p className="text-xs text-muted">
              {detail.account_id} · {formatIstDateTime(detail.decided_at)} · {expiryLabel(detail)}
            </p>
            <p className="text-lg font-semibold text-ink">
              {actionLabel(detail.action)} on {formatRupees(detail.amount_paise)}
              <span className="ml-2 text-sm font-normal text-muted">of a {formatRupees(detail.decision.balance_paise)} balance</span>
            </p>
            <p className="text-xs text-muted">
              mule chance {(detail.decision.mule_probability * 100).toFixed(1)}% · {detail.decision.complaint_ids.length} complaints · {detail.account_type}
            </p>
          </div>

          {tab === "candidates" && (
            <div className="overflow-auto" data-testid="candidates-table-box">
              <table className="w-full text-xs" data-testid="candidates-table">
                <thead>
                  <tr className="text-left text-muted">
                    <th className="py-1">Action</th>
                    <th className="py-1">Legally allowed?</th>
                    <th className="py-1">Protects</th>
                    <th className="py-1">Harm</th>
                  </tr>
                </thead>
                <tbody>
                  {(detail.decision?.candidates ?? []).map((candidate) => {
                    const chosen = candidate.action === detail?.decision?.chosen_action;
                    const unmet = !candidate.precondition_met;
                    const allowed = chosen
                      ? "yes · chosen, lowest harm"
                      : candidate.precondition_met
                        ? "yes"
                        : `no · ${candidate.unmet_reason ?? "unmet"}`;
                    return (
                      <tr
                        key={candidate.action}
                        data-testid="candidate-row"
                        className={`border-t border-line ${chosen ? "bg-ember/10" : ""} ${unmet ? "text-muted opacity-60" : ""}`}
                      >
                        <td className="py-1">{actionLabel(candidate.action)}</td>
                        <td className="py-1">{allowed}</td>
                        <td className="py-1">{formatRupees(candidate.protected_paise)}</td>
                        <td
                          className={`py-1 ${chosen ? "text-ember font-semibold" : ""}`}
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
          )}

          {tab === "reasons" && (
            <ul className="space-y-2 text-sm text-ink" data-testid="reasons-list">
              {(detail.decision?.reasons ?? []).map((reason, index) => (
                <li key={index}>{reason}</li>
              ))}
              {(detail.decision?.reasons ?? []).length === 0 && <li className="text-muted">No reasons stored.</li>}
            </ul>
          )}

          {tab === "appeal" && (
            <div data-testid="appeal-list">
                                {(detail.appeals ?? []).length === 0 ? (
                <p className="text-sm text-muted">No appeals.</p>
              ) : (
                <ul className="space-y-2 text-sm">
                  {(detail.appeals ?? []).map((appeal) => (
                    <li key={appeal.appeal_id} className="rounded-panel border border-line bg-raised p-3">
                      <p className="font-mono text-xs text-muted">appeal {appeal.appeal_id} · {appeal.status}</p>
                      <p className="mt-1 text-ink">{appeal.reason}</p>
                      <p className="mt-1 text-xs text-muted">opened {formatIstDateTime(appeal.opened_at)}</p>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}

        </>
      )}
    </div>
  );
}