// File: ui/src/approvals/LienPanel.tsx
// Purpose: "Liens by complaint": the active action rows of one decision that name a complaint, stacked against the
// account balance from GET /actions/{id}, and listed in a table. The reader picks the decision.

import { useState } from "react";

import { fetchAction } from "@/api/engine/client";
import type { ActionDetailResponse, ActionListResponse } from "@/api/engine/client";
import { ActionStatus } from "@/components/ActionStatus";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { Dropdown } from "@/components/ui/Dropdown";
import { useEndpoint } from "@/hooks/useEndpoint";
import { expiryLabel, segmentWidths } from "@/lib/actions";
import type { LienGroup } from "@/lib/actions";
import { formatRupees } from "@/lib/format";

type ActionRow = ActionListResponse["items"][number];

/** Two shades, so neighbouring complaints stay apart. */
const SHADES = ["bg-ember", "bg-ember/55"];

/** The bar and table of one decision's liens. */
function Liens({ bank, rows }: { readonly bank: string; readonly rows: readonly ActionRow[] }) {
  const firstId = rows[0]?.action_id ?? 0;
  const state = useEndpoint<ActionDetailResponse>({
    key: `lien-detail:${bank}:${firstId}`,
    load: (signal) => fetchAction(bank, firstId, signal),
    isEmpty: () => false,
  });
  if (state.kind === "unavailable") {
    return <Unavailable />;
  }
  const balance = state.kind === "ready" ? state.data.decision.balance_paise : null;
  const heights = balance === null ? [] : segmentWidths(rows.map((row) => row.amount_paise), balance);

  return (
    <div data-testid="liens-content" data-detail-ready={balance === null ? "false" : "true"}>
      {balance === null ? (
        <Loading label="balance" />
      ) : (
        <>
          <p className="mt-3 text-small text-muted">Balance {formatRupees(balance)}</p>
          <div
            className="mt-1 flex h-48 flex-col-reverse overflow-hidden rounded-panel border border-line bg-ground"
            data-testid="balance-bar"
          >
            {rows.map((row, index) => (
              <div
                key={row.action_id}
                data-testid="bar-segment"
                className={`w-full border-t border-ground ${SHADES[index % 2]}`}
                style={{ height: `${heights[index] ?? 0}%` }}
                title={`${row.complaint_id} · ${formatRupees(row.amount_paise)}`}
              />
            ))}
          </div>
          <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-small text-muted" data-testid="bar-legend">
            {rows.map((row, index) => (
              <li key={row.action_id} className="flex items-center gap-1.5">
                <span className={`inline-block h-2 w-2 rounded-sm ${SHADES[index % 2]}`} />
                {row.complaint_id} · {formatRupees(row.amount_paise)}
              </li>
            ))}
          </ul>
        </>
      )}
      <div className="mt-3 max-h-[20rem] overflow-auto" data-testid="lien-table-box">
        <table className="w-full text-sm" data-testid="lien-table">
          <thead>
            <tr className="border-b border-line text-left text-small text-label">
              <th className="py-1 pr-2 font-medium">Complaint</th>
              <th className="py-1 pr-2 text-right font-medium">Held</th>
              <th className="py-1 pr-2 font-medium">Status</th>
              <th className="py-1 font-medium">Expires</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={row.action_id} className="border-b border-line-subtle" data-testid="lien-row">
                <td className="break-all py-2 pr-2 font-mono text-ink">{row.complaint_id}</td>
                <td
                  className="whitespace-nowrap py-2 pr-2 text-right font-mono text-ink"
                  data-testid={index === 0 ? "first-lien-held" : undefined}
                >
                  {formatRupees(row.amount_paise)}
                </td>
                <td className="py-2 pr-2">
                  <ActionStatus status={row.status} />
                </td>
                <td className="py-2 text-small text-muted">{expiryLabel(row)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/** The panel with its decision picker. groups must not be empty. */
export function LienPanel({ bank, groups }: { readonly bank: string; readonly groups: readonly LienGroup<ActionRow>[] }) {
  const names = groups.map(
    (group) => `${group.items[0]?.account_id}, ${group.items.length} held (decision ${group.decision_id})`,
  );
  const [picked, setPicked] = useState(names[0] ?? "");
  const index = Math.max(0, names.indexOf(picked));
  const group = groups[index];
  return (
    <>
      <h2 className="mb-2 font-display text-section text-ink">Liens by complaint</h2>
      <Dropdown label="Account" value={names[index] ?? ""} options={names} onChange={setPicked} />
      {group === undefined ? null : <Liens key={group.decision_id} bank={bank} rows={group.items} />}
    </>
  );
}
