// File: ui/src/pages/ActionsPage.tsx
// Purpose: The actions screen: four totals, the bank's action rows newest decided first, and the side card of the
// picked one. The totals are the API's "totals" (counted over every row), never counted from the rows loaded here.
// All / Active / Needs approval / Released ask GET /actions for that status.

import { useCallback, useState } from "react";

import { useSearchParams } from "react-router";

import { ActionCard } from "@/actions/ActionCard";
import { fetchActions } from "@/api/engine/client";
import type { ActionListResponse } from "@/api/engine/client";
import { ActionStatus } from "@/components/ActionStatus";
import { PageHeading } from "@/components/PageHeading";
import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { actionLabel, expiryLabel } from "@/lib/actions";
import { formatRupees } from "@/lib/format";

/** The most rows one page asks for; the API allows no more. */
const LIMIT = 200;

const FILTERS = [
  { status: undefined, label: "All" },
  { status: "active", label: "Active" },
  { status: "pending_approval", label: "Needs approval" },
  { status: "released", label: "Released" },
];

const DESCRIPTION =
  "For each suspicious account the engine prices every possible action, rules out the unlawful ones, and takes the one with the least expected harm.";

/** One total from the API. */
function Readout({ label, value, testId }: { readonly label: string; readonly value: number; readonly testId: string }) {
  return (
    <div className="bg-panel px-4 py-3">
      <dt className="text-small text-muted">{label}</dt>
      <dd className="font-mono text-xl text-ink" data-testid={testId}>
        {value}
      </dd>
    </div>
  );
}

/** The actions page. */
export function ActionsPage() {
  const { bank } = useBank();
  // Keyed by bank, so a choice or a filter made for one bank never carries to another.
  return <Actions key={bank} bank={bank} />;
}

function Actions({ bank }: { readonly bank: string }) {
  const [searchParams, setSearchParams] = useSearchParams();
  const [status, setStatus] = useState<string | undefined>(undefined);
  const [closed, setClosed] = useState(false);
  const state = useEndpoint<ActionListResponse>({
    key: `actions:${bank}:${status ?? "all"}`,
    load: (signal) => fetchActions(bank, { status, limit: LIMIT }, signal),
    // With no filter, no rows means the bank has none. A filter with no rows keeps the filters on screen.
    isEmpty: (data) => status === undefined && data.items.length === 0,
  });
  const close = useCallback(() => setClosed(true), []);

  if (state.kind !== "ready") {
    return (
      <article>
        <PageHeading title="Actions" description={DESCRIPTION} />
        {state.kind === "loading" ? <Loading label="actions" /> : null}
        {state.kind === "empty" ? <Empty title="No actions yet" message="This bank has no stored action rows." /> : null}
        {state.kind === "unavailable" ? <Unavailable /> : null}
      </article>
    );
  }

  const { items, totals, truncated } = state.data;
  const requested = Number(searchParams.get("action") ?? Number.NaN);
  const picked = items.find((item) => item.action_id === requested) ?? items[0];
  const selectedId = closed || picked === undefined ? null : picked.action_id;

  function select(actionId: number): void {
    setClosed(false);
    const next = new URLSearchParams(searchParams);
    next.set("action", String(actionId));
    setSearchParams(next, { replace: true });
  }

  return (
    <article>
      <PageHeading title="Actions" description={DESCRIPTION} />
      <dl className="box mb-4 grid grid-cols-2 gap-px overflow-hidden bg-line-subtle md:grid-cols-4">
        <Readout label="Active" value={totals.active} testId="active-count" />
        <Readout label="Needs approval" value={totals.pending_approval} testId="readout-needs-approval" />
        <Readout label="Open appeals" value={totals.open_appeals} testId="readout-appeals-open" />
        <Readout label="Expire within 24 h" value={totals.expiring_24h} testId="readout-expire-24h" />
      </dl>

      <div className={selectedId === null ? "" : "grid gap-5 min-[1081px]:grid-cols-[minmax(0,1fr)_440px]"}>
        <section className="box h-fit min-w-0 overflow-hidden">
          <div className="seg m-2 flex-wrap" role="group" aria-label="Status">
            {FILTERS.map((filter) => (
              <button
                key={filter.label}
                type="button"
                className="seg-item"
                aria-pressed={status === filter.status}
                onClick={() => setStatus(filter.status)}
              >
                {filter.label}
              </button>
            ))}
          </div>
          <div className="max-h-[36rem] overflow-auto" data-testid="action-table-box">
            <table className="w-full text-sm" data-testid="action-table">
              <thead className="sticky top-0 bg-panel">
                <tr className="border-y border-line text-left text-small text-label">
                  <th className="px-4 py-2 font-medium">Action</th>
                  <th className="px-2 py-2 text-right font-medium">Amount</th>
                  <th className="px-2 py-2 text-right font-medium">Expected harm</th>
                  <th className="px-2 py-2 font-medium">Status</th>
                  <th className="px-4 py-2 font-medium">Expires</th>
                </tr>
              </thead>
              <tbody>
                {items.map((item) => (
                  <tr
                    key={item.action_id}
                    data-testid="action-row"
                    tabIndex={0}
                    aria-selected={item.action_id === selectedId}
                    className={`cursor-pointer border-b border-line-subtle hover:bg-ink/5 ${
                      item.action_id === selectedId ? "bg-ink/10 shadow-[inset_3px_0_0_var(--color-ink)]" : ""
                    }`}
                    onClick={() => select(item.action_id)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        select(item.action_id);
                      }
                    }}
                  >
                    <td className="px-4 py-2">
                      <span className="text-ink">{actionLabel(item.action)}</span>
                      <span className="block break-all text-small text-muted">
                        {item.account_id}, {item.account_type}
                        {item.has_open_appeal ? ", open appeal" : ""}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-2 py-2 text-right font-mono text-ink">
                      {formatRupees(item.amount_paise)}
                    </td>
                    <td
                      className="whitespace-nowrap px-2 py-2 text-right font-mono text-muted"
                      data-testid={item.action_id === selectedId ? "selected-expected-harm" : undefined}
                    >
                      {formatRupees(item.expected_harm_paise)}
                    </td>
                    <td className="px-2 py-2">
                      <ActionStatus status={item.status} />
                    </td>
                    <td className="px-4 py-2 text-small text-muted" data-testid="expires-cell">
                      {expiryLabel(item)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {items.length === 0 ? <p className="px-4 py-6 text-sm text-muted">No actions with this status.</p> : null}
          </div>
          {truncated ? <p className="px-4 py-2 text-small text-label">Showing the newest {items.length} rows.</p> : null}
        </section>

        {selectedId === null ? null : (
          <div data-testid="action-detail-panel">
            <ActionCard key={selectedId} bank={bank} actionId={selectedId} onClose={close} />
          </div>
        )}
      </div>
      <div className="hidden" data-testid="ready-count">
        {items.length}
      </div>
    </article>
  );
}
