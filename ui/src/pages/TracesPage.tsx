// File: ui/src/pages/TracesPage.tsx
// Purpose: The bank's money traces from GET /traces, newest first, and the measurement of what tracing is worth. The
// URL may name a complaint: that is how a reader follows the money from one bank to the next.

import { Link, useNavigate, useSearchParams } from "react-router";

import { fetchTraces } from "@/api/engine/traces";
import type { TraceListResponse } from "@/api/engine/traces";
import { PageHeading } from "@/components/PageHeading";
import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { formatIstDateTime, formatRupees } from "@/lib/format";
import { amountOf, shortComplaint } from "@/lib/trace";
import { RecoverySection } from "@/trace/RecoveryChart";
import { TraceStatus } from "@/trace/TraceStatus";

/** The most traces one page asks for; the API allows no more. */
const LIMIT = 200;

type Item = TraceListResponse["items"][number];

/** An amount under the rule the bank holds by, or a dash while the trace is not finished. */
function amount(amounts: Item["present"]): string {
  return amounts === null ? "—" : formatRupees(amountOf(amounts, "fifo"));
}

function TraceRow({ item, onOpen }: { readonly item: Item; readonly onOpen: (traceId: number) => void }) {
  return (
    <tr data-testid="trace-row" className="cursor-pointer border-b border-line-subtle hover:bg-ink/5" onClick={() => onOpen(item.trace_id)}>
      <td className="px-4 py-2">
        <button type="button" className="min-h-11 cursor-pointer break-all text-left font-mono text-ink">
          {shortComplaint(item.complaint_id, item.run_id)}
        </button>
      </td>
      <td className="px-2 py-2 text-muted">{item.from_bank_id === null ? "Our customer" : `Asked by ${item.from_bank_id}`}</td>
      <td className="px-2 py-2">
        <TraceStatus status={item.status} />
      </td>
      <td className="whitespace-nowrap px-2 py-2 text-right font-mono text-ink">{amount(item.disputed)}</td>
      <td className="whitespace-nowrap px-2 py-2 text-right font-mono text-ink">{amount(item.present)}</td>
      <td className="px-2 py-2 text-right font-mono text-ink">{item.account_count}</td>
      <td className="px-2 py-2 text-right font-mono text-ink">{item.hold_count}</td>
      <td className="whitespace-nowrap px-4 py-2 text-small text-muted">{formatIstDateTime(item.as_of)}</td>
    </tr>
  );
}

/** The trace list and the recovery chart. */
export function TracesPage() {
  const { bank } = useBank();
  const [search] = useSearchParams();
  const complaint = search.get("complaint");
  const navigate = useNavigate();
  const state = useEndpoint<TraceListResponse>({
    key: `traces:${bank}:${complaint ?? ""}`,
    load: (signal) => fetchTraces(bank, { complaintId: complaint }, LIMIT, signal),
    isEmpty: (data) => data.items.length === 0,
  });

  return (
    <article>
      <PageHeading title="Traces" description="After a complaint, the bank follows the stolen money through its accounts and holds what is still there." />
      {complaint === null ? null : (
        <p className="mb-4 flex flex-wrap items-center gap-3 text-sm text-muted">
          <span>
            Only complaint <span className="break-all font-mono text-ink">{complaint}</span> at {bank}
          </span>
          <Link className="ctl" to={`/engine/traces?bank=${bank}`}>
            Show all traces
          </Link>
        </p>
      )}
      <div className="mb-5">
        {state.kind === "loading" ? <Loading label="traces" /> : null}
        {state.kind === "empty" ? (
          <Empty title="No trace yet" message="A trace starts when a customer complains, or when another bank asks this one for a hold." />
        ) : null}
        {state.kind === "unavailable" ? <Unavailable /> : null}
        {state.kind === "ready" ? (
          <section className="box overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full min-w-[860px] text-sm" data-testid="trace-table">
                <thead>
                  <tr className="border-b border-line text-left text-small text-label">
                    <th className="px-4 py-2 font-medium">Complaint</th>
                    <th className="px-2 py-2 font-medium">Came from</th>
                    <th className="px-2 py-2 font-medium">State</th>
                    <th className="px-2 py-2 text-right font-medium">Stolen money</th>
                    <th className="px-2 py-2 text-right font-medium">Still here</th>
                    <th className="px-2 py-2 text-right font-medium">Accounts</th>
                    <th className="px-2 py-2 text-right font-medium">Holds asked</th>
                    <th className="px-4 py-2 font-medium">As of</th>
                  </tr>
                </thead>
                <tbody>
                  {state.data.items.map((item) => (
                    <TraceRow key={item.trace_id} item={item} onOpen={(id) => void navigate(`/engine/traces/${id}?bank=${bank}`)} />
                  ))}
                </tbody>
              </table>
            </div>
            <p className="px-4 py-3 text-small text-label">
              Amounts follow the rule the bank holds by: the oldest money leaves an account first.
              {state.data.truncated ? ` Showing the first ${state.data.items.length} of ${state.data.total} traces.` : ""}
            </p>
            <div className="hidden" data-testid="ready-count">
              {state.data.items.length}
            </div>
          </section>
        ) : null}
      </div>
      {/* With the API down one notice is enough; the measurement comes from the same API. */}
      {state.kind === "ready" || state.kind === "empty" ? <RecoverySection /> : null}
    </article>
  );
}
