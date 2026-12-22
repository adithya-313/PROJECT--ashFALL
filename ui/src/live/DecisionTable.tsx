// File: ui/src/live/DecisionTable.tsx
// Purpose: The table under the chart: held payments waiting for a person (/decisions?decision=hold) or all newest
// decisions (/decisions). While the pointer is on it, newer rows wait behind "N new, show" so nothing moves under
// the pointer. Receiver names are written by strangers and are always drawn as plain text.

import { useState } from "react";

import { clockIst, holdBack } from "@/lib/liveview";

import { formatAmount, formatRawScore } from "./format";
import { StatusChip, statusWord } from "./StatusShape";
import type { LiveDecision } from "./types";
import { HELD_FIRST, HELD_MORE } from "./useLiveData";

interface DecisionTableProps {
  readonly held: readonly LiveDecision[];
  readonly all: readonly LiveDecision[];
  readonly selectedPayment: string | null;
  readonly onSelectPayment: (paymentId: string) => void;
  /** Reads the next page of older held payments. */
  readonly onMoreHeld: () => void;
  /** True when that read failed. */
  readonly moreError: boolean;
}

/** The Held | All table. */
export function DecisionTable(props: DecisionTableProps) {
  const { held, all, selectedPayment, onSelectPayment, onMoreHeld, moreError } = props;
  const [list, setList] = useState<"held" | "all">("held");
  const [frozen, setFrozen] = useState<ReadonlySet<string> | null>(null);
  const [allShown, setAllShown] = useState(HELD_FIRST);

  const items = list === "held" ? held : all;
  const { shown, waiting } = holdBack(items, frozen);
  const rows = list === "held" ? shown : shown.slice(0, allShown);
  const ids = (source: readonly LiveDecision[]) => new Set(source.map((item) => item.payment_id));

  function choose(next: "held" | "all"): void {
    setList(next);
    setFrozen(frozen === null ? null : ids(next === "held" ? held : all));
  }

  return (
    <section
      className="box mt-4 overflow-hidden"
      onPointerEnter={(event) => {
        if (event.pointerType === "mouse") {
          setFrozen(ids(items));
        }
      }}
      onPointerLeave={() => setFrozen(null)}
    >
      <div className="flex flex-wrap items-center gap-3 px-4 py-2">
        <h2 className="mr-auto font-display text-section text-ink">
          {list === "held" ? "Held, waiting for a person" : "Newest decisions"}
        </h2>
        {waiting > 0 ? (
          <button type="button" className="ctl text-ink" onClick={() => setFrozen(ids(items))}>
            {waiting} new, show
          </button>
        ) : null}
        <div className="seg" role="group" aria-label="List">
          <button type="button" className="seg-item" aria-pressed={list === "held"} onClick={() => choose("held")}>
            Held
          </button>
          <button type="button" className="seg-item" aria-pressed={list === "all"} onClick={() => choose("all")}>
            All
          </button>
        </div>
      </div>

      {items.length === 0 ? (
        <p className="px-4 py-6 text-sm text-muted" data-testid="held-empty">
          {list === "held" ? "No held payments in this window" : "No decisions yet"}
        </p>
      ) : (
        <>
          <table className="w-full text-sm">
            <thead>
              <tr className="border-y border-line text-small text-label">
                <th className="px-4 py-2 text-left font-medium">Time</th>
                <th className="px-2 py-2 text-right font-medium">Amount</th>
                <th className="px-4 py-2 text-left font-medium">Receiver</th>
                <th className="px-2 py-2 text-left font-medium">Decision</th>
                <th className="hidden px-2 py-2 text-right font-medium sm:table-cell">Raw score</th>
                <th className="hidden px-4 py-2 text-right font-medium sm:table-cell">Took</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((item) => (
                <tr
                  key={item.payment_id}
                  data-testid={list === "held" ? `held-row-${item.payment_id}` : `row-${item.payment_id}`}
                  className={`cursor-pointer border-b border-line-subtle hover:bg-ink/5 ${
                    selectedPayment === item.payment_id ? "bg-ink/10 shadow-[inset_3px_0_0_var(--color-ink)]" : ""
                  }`}
                  onClick={() => onSelectPayment(item.payment_id)}
                >
                  <td className="px-4">
                    <button
                      type="button"
                      className="min-h-11 cursor-pointer font-mono text-muted"
                      aria-label={`Show ${statusWord(item.decision)} ${formatAmount(item.amount_paise)} at ${clockIst(item.event_time)}`}
                    >
                      {clockIst(item.event_time)}
                    </button>
                  </td>
                  <td className="px-2 text-right font-mono text-ink">{formatAmount(item.amount_paise)}</td>
                  <td className="max-w-[240px] truncate px-4 text-muted">{item.receiver_vpa ?? "—"}</td>
                  <td className="px-2">
                    <StatusChip decision={item.decision} />
                  </td>
                  <td className="hidden px-2 text-right font-mono text-ink sm:table-cell">
                    {formatRawScore(item.score_raw)}
                  </td>
                  <td className="hidden px-4 text-right font-mono text-muted sm:table-cell">
                    {item.measured_stage_ms == null ? "—" : `${item.measured_stage_ms.toFixed(1)} ms`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {moreError ? <p className="px-4 py-2 text-sm text-muted">Older payments are unavailable.</p> : null}
          {list === "held" || allShown < shown.length ? (
            <button
              type="button"
              className="block min-h-12 w-full cursor-pointer text-sm text-muted hover:text-ink"
              onClick={() => (list === "held" ? onMoreHeld() : setAllShown(allShown + HELD_MORE))}
            >
              Show {HELD_MORE} more
            </button>
          ) : null}
        </>
      )}
    </section>
  );
}
