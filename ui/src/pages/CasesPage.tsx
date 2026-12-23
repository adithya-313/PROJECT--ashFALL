// File: ui/src/pages/CasesPage.tsx
// Purpose: The case queue from GET /cases: how much waits, how far one day's reviewers get, and every listed case in
// review order. The strip draws each listed case as a bar as tall as the harm it leaves waiting, with a line where the
// day's capacity ends. Order, ranks and totals are the API's; the page never sorts or adds up anything itself.

import { useNavigate } from "react-router";

import { fetchCases } from "@/api/engine/client";
import type { CaseQueueResponse } from "@/api/engine/client";
import { Readout } from "@/components/Facts";
import { PageHeading } from "@/components/PageHeading";
import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { actionLabel } from "@/lib/actions";
import { harmBarHeight } from "@/lib/cases";
import { formatIstDateTime, formatRupees } from "@/lib/format";

/** The most cases one page asks for; the API allows no more. */
const LIMIT = 200;

const DESCRIPTION =
  "Accounts the engine acted on, waiting for a person. The case that leaves the most harm running comes first.";

type Item = CaseQueueResponse["items"][number];

/** The listed cases as bars, with a line after the last case today's reviewers reach. */
function ReachStrip({ queue, onOpen }: { readonly queue: CaseQueueResponse; readonly onOpen: (caseId: number) => void }) {
  const largest = Math.max(...queue.items.map((item) => item.waiting_harm_paise));
  return (
    <section className="box mb-5 p-5" aria-label="Harm waiting per case">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="font-display text-section text-ink">How far today&apos;s reviewers get</h2>
        <p className="text-small text-muted">Taller bar, more harm waiting</p>
      </div>
      <div className="mt-4 flex h-32 items-end md:gap-px" data-testid="reach-strip">
        {queue.items.map((item) => (
          <button
            key={item.case_id}
            type="button"
            tabIndex={-1}
            title={`Number ${item.rank}: ${item.account_id}, ${formatRupees(item.waiting_harm_paise)} waiting`}
            className={`flex h-full min-w-0 flex-1 cursor-pointer items-end hover:bg-ink/10 ${
              item.rank === queue.capacity && queue.overflow_count > 0 ? "mr-1 border-r-2 border-ink" : ""
            }`}
            onClick={() => onOpen(item.case_id)}
          >
            <span
              className={`block w-full rounded-t-sm ${item.over_capacity ? "bg-amber/80" : "bg-ink/70"}`}
              style={{ height: `${harmBarHeight(item.waiting_harm_paise, largest)}%` }}
            />
          </button>
        ))}
      </div>
      <p className="mt-3 flex flex-wrap gap-5 border-t border-line pt-3 text-small text-muted">
        <span className="flex items-center gap-2">
          <span className="h-3 w-3 rounded-sm bg-ink/70" /> Reached today
        </span>
        <span className="flex items-center gap-2">
          <span className="h-3 w-3 rounded-sm bg-amber/80" /> Beyond today&apos;s {queue.capacity} cases
        </span>
      </p>
    </section>
  );
}

/** The line in the table where the day's capacity ends. */
function CapacityRow({ queue }: { readonly queue: CaseQueueResponse }) {
  return (
    <tr data-testid="capacity-row">
      <td colSpan={6} className="border-y border-amber/40 bg-amber/10 px-4 py-2.5 text-sm text-amber">
        Today&apos;s {queue.capacity} cases end here. {queue.overflow_count} more keep{" "}
        {formatRupees(queue.overflow_harm_paise)} of expected harm waiting.
      </td>
    </tr>
  );
}

/** One case. The account is the row's button, so the keyboard and a screen reader get one clear target. */
function CaseRow({ item, onOpen }: { readonly item: Item; readonly onOpen: (caseId: number) => void }) {
  return (
    <tr data-testid="case-row" className="cursor-pointer border-b border-line-subtle hover:bg-ink/5" onClick={() => onOpen(item.case_id)}>
      <td className="px-4 py-2 font-mono text-muted">{item.rank}</td>
      <td className="px-2 py-2">
        <button type="button" className="min-h-11 cursor-pointer break-all text-left text-ink">
          {item.account_id}
          <span className="block text-small text-muted">
            {item.account_type}, {item.complaint_count} {item.complaint_count === 1 ? "complaint" : "complaints"}
          </span>
        </button>
      </td>
      <td className="px-2 py-2 text-ink">{actionLabel(item.chosen_action)}</td>
      <td className="px-2 py-2 text-right font-mono text-ink">{(item.mule_probability * 100).toFixed(1)}%</td>
      <td className="whitespace-nowrap px-2 py-2 text-right font-mono text-ink" data-testid="waiting-harm">
        {formatRupees(item.waiting_harm_paise)}
      </td>
      <td className="whitespace-nowrap px-4 py-2 text-small text-muted">{formatIstDateTime(item.opened_at)}</td>
    </tr>
  );
}

/** The case queue. */
export function CasesPage() {
  const { bank } = useBank();
  const navigate = useNavigate();
  const state = useEndpoint<CaseQueueResponse>({
    key: `cases:${bank}`,
    load: (signal) => fetchCases(bank, LIMIT, signal),
    isEmpty: (data) => data.items.length === 0,
  });

  function open(caseId: number): void {
    void navigate(`/engine/cases/${caseId}?bank=${bank}`);
  }

  if (state.kind !== "ready") {
    return (
      <article>
        <PageHeading title="Cases" description={DESCRIPTION} />
        {state.kind === "loading" ? <Loading label="cases" /> : null}
        {state.kind === "empty" ? (
          <Empty title="No case is waiting" message="Every case of this bank is closed, or none was opened yet." />
        ) : null}
        {state.kind === "unavailable" ? <Unavailable /> : null}
      </article>
    );
  }

  const queue = state.data;
  const firstOver = queue.items.find((item) => item.over_capacity);
  return (
    <article>
      <PageHeading title="Cases" description={DESCRIPTION} detail={`run ${queue.run_id ?? "—"}`} />
      <dl className="box mb-5 grid grid-cols-2 gap-px overflow-hidden bg-line-subtle md:grid-cols-4">
        <Readout label="Waiting" value={String(queue.total_open)} testId="total-open" />
        <Readout label="Reviewed in a day" value={String(queue.capacity)} testId="capacity" />
        <Readout
          label="Not reached today"
          value={String(queue.overflow_count)}
          testId="overflow-count"
          tone={queue.overflow_count > 0 ? "warn" : undefined}
        />
        <Readout
          label="Harm left waiting"
          value={formatRupees(queue.overflow_harm_paise)}
          testId="overflow-harm"
          tone={queue.overflow_count > 0 ? "warn" : undefined}
        />
      </dl>
      <ReachStrip queue={queue} onOpen={open} />
      <section className="box overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[780px] text-sm" data-testid="case-table">
            <thead>
              <tr className="border-b border-line text-left text-small text-label">
                <th className="px-4 py-2 font-medium">Turn</th>
                <th className="px-2 py-2 font-medium">Account</th>
                <th className="px-2 py-2 font-medium">The engine chose</th>
                <th className="px-2 py-2 text-right font-medium">Mule probability</th>
                <th className="px-2 py-2 text-right font-medium">Harm while waiting</th>
                <th className="px-4 py-2 font-medium">Opened</th>
              </tr>
            </thead>
            <tbody>
              {queue.items.flatMap((item) => [
                item.case_id === firstOver?.case_id ? <CapacityRow key="capacity" queue={queue} /> : null,
                <CaseRow key={item.case_id} item={item} onOpen={open} />,
              ])}
            </tbody>
          </table>
        </div>
        {queue.total_open > queue.items.length ? (
          <p className="px-4 py-3 text-small text-label">
            Showing the first {queue.items.length} of {queue.total_open} cases. The totals count all of them.
          </p>
        ) : null}
      </section>
      <div className="hidden" data-testid="ready-count">
        {queue.items.length}
      </div>
    </article>
  );
}
