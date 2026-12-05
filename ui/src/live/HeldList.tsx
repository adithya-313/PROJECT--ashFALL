// File: ui/src/live/HeldList.tsx
// Purpose: The table of held decisions waiting for a person, plus the "Show more" button that requests the next
// page using the last row's event time as the cursor.

import { formatAmount, formatRelativeTime } from "./format";
import type { LiveDecision } from "./types";

type HeldListProps = {
  heldDecisions: LiveDecision[];
  newestTime: number;
  selectedPayment: string | null;
  onSelectPayment: (paymentId: string) => void;
  onShowMore: () => void;
};

export function HeldList({ heldDecisions, newestTime, selectedPayment, onSelectPayment, onShowMore }: HeldListProps) {
  if (heldDecisions.length === 0) {
    return (
      <section className="mt-6 rounded-panel border border-line bg-panel p-4">
        <h2 className="font-display text-lg text-ink">Held, waiting for a person</h2>
        <p className="mt-3 text-sm text-muted" data-testid="held-empty">No held payments in this window</p>
      </section>
    );
  }

  return (
    <section className="mt-6 rounded-panel border border-line bg-panel p-4">
      <h2 className="font-display text-lg text-ink">Held, waiting for a person</h2>
      <div className="mt-3 overflow-hidden rounded-control border border-line">
        <table className="w-full text-sm">
          <thead className="bg-raised text-xs text-muted">
            <tr>
              <th className="px-3 py-2 text-left">when</th>
              <th className="px-3 py-2 text-left">amount</th>
              <th className="px-3 py-2 text-left">receiver</th>
              <th className="px-3 py-2 text-left">score</th>
              <th className="px-3 py-2 text-left">time</th>
            </tr>
          </thead>
          <tbody>
            {heldDecisions.map((item) => (
              <tr
                key={item.payment_id}
                data-testid={`held-row-${item.payment_id}`}
                className={`cursor-pointer border-t border-line ${selectedPayment === item.payment_id ? "bg-ember/10" : ""}`}
                onClick={() => onSelectPayment(item.payment_id)}
              >
                <td className="px-3 py-2 text-muted">{formatRelativeTime(item.event_time, newestTime)}</td>
                <td className="px-3 py-2 text-ink">{formatAmount(item.amount_paise)}</td>
                <td className="px-3 py-2 text-muted">{item.receiver_vpa ?? "—"}</td>
                <td className="px-3 py-2 font-mono text-ink">{item.score_raw == null ? "—" : Number(item.score_raw).toFixed(3)}</td>
                <td className="px-3 py-2 text-muted">
                  {item.measured_stage_ms == null ? "not recorded" : `${Number(item.measured_stage_ms).toFixed(1)} ms`}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <button
        type="button"
        className="mt-3 rounded-control border border-line px-3 py-1 text-sm text-muted"
        onClick={onShowMore}
      >
        Show more
      </button>
    </section>
  );
}

