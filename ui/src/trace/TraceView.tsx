// File: ui/src/trace/TraceView.tsx
// Purpose: One finished trace: the headline amounts, the picture and the panel beside it. The trace page shows all of
// it; the case page shows it with the case's account picked.

import { useMemo, useRef, useState } from "react";

import type { TraceDetailResponse } from "@/api/engine/traces";
import { Readout } from "@/components/Facts";
import { formatRupees } from "@/lib/format";
import { amountOf, drawTrace } from "@/lib/trace";
import type { Rule } from "@/lib/trace";
import { AccountRanking } from "@/trace/AccountRanking";
import { RuleSwitch } from "@/trace/RuleSwitch";
import { TraceGraph } from "@/trace/TraceGraph";
import { TracePanel } from "@/trace/TracePanel";

interface TraceViewProps {
  readonly trace: TraceDetailResponse;
  readonly bank: string;
  /** The box picked at first; the account that still holds the most when null. */
  readonly start: string | null;
}

/** The most columns that fit beside the panel at full size. */
const WIDEST_BESIDE_PANEL = 4;

/** The headline amounts, the picture and the panel. */
export function TraceView({ trace, bank, start }: TraceViewProps) {
  const [rule, setRule] = useState<Rule>(trace.hold_rule ?? "fifo");
  const picture = useMemo(() => drawTrace(trace), [trace]);
  // The account that ranks first; where all the money only passed through, the place it left for.
  const first = trace.accounts.length > 0 ? `account:${trace.accounts[0].account_id}` : (picture.boxes.at(-1)?.id ?? null);
  const [picked, setPicked] = useState<string | null>(start ?? first);
  // The box the picture moves to. Picking in the picture itself never moves it.
  const [centre, setCentre] = useState<string | null>(start);

  const pictureBox = useRef<HTMLElement>(null);

  /** The list stands below the picture, so the picture has to come back into view to show what was picked. */
  function pickInList(id: string): void {
    setPicked(id);
    setCentre(id);
    pictureBox.current?.scrollIntoView({ block: "start", behavior: "smooth" });
  }
  // A long chain needs the whole width to stay readable, so the panel then goes below the picture.
  const beside = picture.columns <= WIDEST_BESIDE_PANEL;
  const { disputed, present, stopped } = trace;
  if (disputed === null || present === null || stopped === null) {
    return null;
  }
  return (
    <>
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <RuleSwitch rule={rule} onChange={setRule} />
        <p className="text-small text-muted">
          {rule === trace.hold_rule
            ? "Liens and hold requests follow this rule."
            : "For comparison only. Liens and hold requests follow the other rule."}
        </p>
      </div>
      <dl className="box mb-5 grid grid-cols-2 gap-px overflow-hidden bg-line-subtle md:grid-cols-5">
        <Readout label="Stolen money" value={formatRupees(amountOf(disputed, rule))} testId="disputed" />
        <Readout label="Still in accounts here" value={formatRupees(amountOf(present, rule))} testId="present" />
        <Readout label="Held here" value={formatRupees(trace.held_here_paise)} testId="held-here" />
        <Readout label="Held at other banks" value={formatRupees(trace.held_elsewhere_paise)} testId="held-elsewhere" />
        <Readout label="Cash, not recoverable" value={formatRupees(amountOf(stopped.cash_out, rule))} testId="cash-out" />
      </dl>
      <div className={`grid items-start gap-5 ${beside ? "min-[1081px]:grid-cols-[minmax(0,1fr)_340px]" : ""}`}>
        <section ref={pictureBox} className="box min-w-0 overflow-hidden">
          <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-line px-5 py-3.5">
            <h2 className="font-display text-section text-ink">Where the money went</h2>
            <p className="text-small text-muted">Click an account or a payment</p>
          </div>
          <TraceGraph picture={picture} bank={bank} rule={rule} picked={picked} onPick={setPicked} centre={centre} />
        </section>
        <section className="box p-5" aria-label="What was picked" data-testid="trace-panel">
          <TracePanel trace={trace} picture={picture} bank={bank} rule={rule} picked={picked} wide={!beside} />
        </section>
      </div>
      {trace.accounts.length === 0 ? null : (
        <AccountRanking accounts={trace.accounts} proposals={trace.proposals} rule={rule} picked={picked} onPick={pickInList} />
      )}
      <p className="mt-3 text-small text-muted">Held money can no longer leave. It has not been given back to the victim.</p>
    </>
  );
}
