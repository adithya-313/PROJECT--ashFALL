// File: ui/src/pages/ApprovalsPage.tsx
// Purpose: The approvals screen. The left side lists open approval tasks with the case facts and the disabled
// approve/reject buttons. The right side groups active liens by complaint for one decision, draws a balance bar,
// and shows a released shop lien card when one exists. Values come from the console API.
import { useMemo, useState } from "react";

import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { PageHeading } from "@/components/PageHeading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import {
  fetchAction,
  fetchActions,
  fetchApprovals,
  type ActionDetailResponse,
  type ActionListResponse,
  type ApprovalListResponse,
} from "@/api/engine/client";
import { actionLabel, expiryLabel, groupLiensByDecision, segmentWidths, statusLabel } from "@/lib/actions";
import { formatRupees } from "@/lib/format";

/** The approvals page. */
export function ApprovalsPage() {
  const { bank } = useBank();

  const actionsState = useEndpoint<ActionListResponse>({
    key: `actions-all:${bank}`,
    load: (signal) => fetchActions(bank, { limit: 200 }, signal),
    isEmpty: (data) => data.items.length === 0,
  });
  const approvalsState = useEndpoint<ApprovalListResponse>({
    key: `approvals:${bank}`,
    load: (signal) => fetchApprovals(bank, signal),
    isEmpty: (data) => data.items.length === 0,
  });

  const allActions = useMemo(() => (actionsState.kind === "ready" ? actionsState.data.items : []), [actionsState]);
  const activeActions = useMemo(() => allActions.filter((item) => item.status === "active"), [allActions]);
  const lienGroups = useMemo(
    () => groupLiensByDecision(activeActions).filter((group) => group.items.length >= 2),
    [activeActions],
  );
  const selectedGroup = lienGroups[0] ?? null;
  const releasedShop = useMemo(
    () => allActions.find((item) => item.status === "released" && item.account_type === "shop") ?? null,
    [allActions],
  );

  if (actionsState.kind === "loading" || approvalsState.kind === "loading") {
    return (
      <article className="space-y-6">
        <PageHeading title="Approvals" description="Open approval tasks and the liens of one decision." />
        <Loading label="approvals" />
      </article>
    );
  }
  if (actionsState.kind === "unavailable" || approvalsState.kind === "unavailable") {
    return (
      <article className="space-y-6">
        <PageHeading title="Approvals" description="Open approval tasks and the liens of one decision." />
        <Unavailable />
      </article>
    );
  }
  if (actionsState.kind === "empty" || approvalsState.kind === "empty") {
    return (
      <article className="space-y-6">
        <PageHeading title="Approvals" description="Open approval tasks and the liens of one decision." />
        <Empty title="Nothing to approve" message="This bank has no open approval tasks or active liens." />
      </article>
    );
  }

  const approvals = approvalsState.kind === "ready" ? approvalsState.data.items : [];

  return (
    <article className="space-y-6">
      <PageHeading title="Approvals" description="Open approval tasks and the liens of one decision." detail={bank} />

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_560px]">
        <section className="space-y-4" data-testid="approval-list">
          {approvals.map((item) => (
            <article key={item.task_id} className="rounded-panel border border-line bg-panel p-4" data-testid="approval-item">
              <div className="flex items-center gap-2">
                <span className="rounded-full bg-amber/10 px-2 py-1 text-xs text-amber">NEEDS APPROVAL</span>
                <span className="font-mono text-xs text-muted">task {item.task_id}</span>
              </div>
              <p className="mt-2 text-sm text-ink">{item.action.account_id}</p>
              <p className="text-sm text-muted">{actionLabel(item.action.action)}</p>
              <dl className="mt-3 grid grid-cols-2 gap-2 text-xs">
                <div>
                  <dt className="text-muted">protects</dt>
                  <dd className="text-ink">{formatRupees(item.action.amount_paise)}</dd>
                </div>
                <div>
                  <dt className="text-muted">mule chance</dt>
                  <dd className="text-ink">{(item.mule_probability * 100).toFixed(1)}%</dd>
                </div>
                <div>
                  <dt className="text-muted">complaints</dt>
                  <dd className="text-ink">{item.complaint_count}</dd>
                </div>
                <div>
                  <dt className="text-muted">expected harm</dt>
                  <dd className="text-ink" data-testid="task-expected-harm" data-value={item.action.expected_harm_paise}>
                    {formatRupees(item.action.expected_harm_paise)}
                  </dd>
                </div>
                <div className="col-span-2">
                  <dt className="text-muted">next best</dt>
                  <dd className="text-ink">
                    {item.next_best_action === null ? "—" : actionLabel(item.next_best_action)}
                    <span className="ml-2" data-testid="next-best-harm">
                      {item.next_best_expected_harm_paise === null
                        ? "—"
                        : formatRupees(item.next_best_expected_harm_paise)}
                    </span>
                  </dd>
                </div>
              </dl>
              <div className="mt-4 flex gap-2">
                <button type="button" disabled className="min-h-[44px] rounded-control border border-line px-3 py-2 text-sm text-muted">
                  Approve (arrive in Part 22u)
                </button>
                <button type="button" disabled className="min-h-[44px] rounded-control border border-line px-3 py-2 text-sm text-muted">
                  Reject (arrive in Part 22u)
                </button>
              </div>
            </article>
          ))}
          {approvals.length === 0 && <Empty title="No open approvals" message="This bank has no pending approval tasks." />}
        </section>

        <section className="rounded-panel border border-line bg-panel p-4" data-testid="liens-panel">
          {selectedGroup === null ? (
            <p className="text-sm text-muted">No stacked liens.</p>
          ) : (
            <LienPanel bank={bank} group={selectedGroup} releasedShop={releasedShop} />
          )}
        </section>
      </div>

      <div className="hidden" data-testid="ready-count">{approvals.length}</div>
    </article>
  );
}

function LienPanel({
  bank,
  group,
  releasedShop,
}: {
  bank: string;
  group: { decision_id: number; items: readonly ActionListResponse["items"][number][] };
  releasedShop: ActionListResponse["items"][number] | null;
}) {
  const [detail, setDetail] = useState<ActionDetailResponse | null>(null);
  const [loadedId, setLoadedId] = useState<number | null>(null);
  const firstId = group.items[0]?.action_id ?? null;

  if (loadedId !== firstId && firstId !== null) {
    setLoadedId(firstId);
    setDetail(null);
    void fetchAction(bank, firstId).then(setDetail).catch(() => setDetail(null));
  }

  const balance = detail?.decision.balance_paise ?? 0;
  const siblingActions = detail?.sibling_actions ?? group.items;
  const widths = segmentWidths(siblingActions.map((item) => item.amount_paise), balance);

  return (
    <div className="space-y-4" data-testid="liens-content" data-detail-ready={detail === null ? "false" : "true"}>
      <h2 className="text-sm font-semibold text-ink">Liens by complaint</h2>
      <p className="text-xs text-muted">Decision {group.decision_id}</p>

      <div className="flex h-6 w-full overflow-hidden rounded-full border border-line" data-testid="balance-bar">
        {siblingActions.map((item, index) => (
          <div
            key={item.action_id}
            className={`h-full ${index % 2 === 0 ? "bg-ember/70" : "bg-ember/40"}`}
            style={{ width: `${widths[index] ?? 0}%` }}
            data-testid="bar-segment"
            title={`${item.complaint_id ?? "—"} · ${formatRupees(item.amount_paise)}`}
          />
        ))}
      </div>

      <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted" data-testid="bar-legend">
        {siblingActions.map((item, index) => (
          <li key={item.action_id} className="flex items-center gap-1.5">
            <span className={`inline-block h-2 w-2 rounded-full ${index % 2 === 0 ? "bg-ember/70" : "bg-ember/40"}`} />
            {item.complaint_id ?? "—"} · {formatRupees(item.amount_paise)}
          </li>
        ))}
      </ul>

      <div className="max-h-[24rem] overflow-auto" data-testid="lien-table-box">
        <table className="w-full table-fixed text-xs" data-testid="lien-table">
          <colgroup>
            <col className="w-[30%]" />
            <col className="w-[22%]" />
            <col className="w-[24%]" />
            <col className="w-[24%]" />
          </colgroup>
          <thead>
            <tr className="text-left text-muted">
              <th className="py-1 pr-2">Complaint</th>
              <th className="py-1 pr-2">Held</th>
              <th className="py-1 pr-2">Status</th>
              <th className="py-1">Expires</th>
            </tr>
          </thead>
          <tbody>
            {group.items.map((item, index) => (
              <tr key={item.action_id} className="border-t border-line" data-testid="lien-row">
                <td className="break-words py-1 pr-2 align-top">{item.complaint_id ?? "—"}</td>
                <td className="py-1 pr-2 align-top" data-testid={index === 0 ? "first-lien-held" : undefined} data-value={index === 0 ? item.amount_paise : undefined}>
                  {formatRupees(item.amount_paise)}
                </td>
                <td className="py-1 pr-2 align-top">{statusLabel(item.status)}</td>
                <td className="py-1 align-top">{expiryLabel(item)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {releasedShop !== null && (
        <section className="rounded-panel border border-line bg-raised p-3" data-testid="released-shop-card">
          <p className="text-xs text-muted">Released shop lien</p>
          <p className="mt-1 text-sm text-ink">{releasedShop.account_id}</p>
          <p className="text-xs text-muted">{formatRupees(releasedShop.amount_paise)}</p>
        </section>
      )}
    </div>
  );
}