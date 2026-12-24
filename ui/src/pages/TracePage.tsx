// File: ui/src/pages/TracePage.tsx
// Purpose: One money trace from GET /traces/{id}. A finished trace shows its picture. A running, interrupted or failed
// trace shows that state and no amount at all, because the API sends none.

import { useState } from "react";

import { Link, useParams } from "react-router";

import { orMissing } from "@/api/http";
import { fetchTrace } from "@/api/engine/traces";
import type { TraceDetailResponse } from "@/api/engine/traces";
import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { formatIstDateTime } from "@/lib/format";
import { shortComplaint, TRACE_STATUS } from "@/lib/trace";
import { TraceStatus } from "@/trace/TraceStatus";
import { TraceView } from "@/trace/TraceView";

/** The trace page. */
export function TracePage() {
  const { traceId } = useParams<{ traceId: string }>();
  const { bank, banks } = useBank();
  // Until the bank list has loaded, "bank" is only the default. Asking it for another bank's row would answer 404.
  if (banks.kind === "loading") {
    return <Loading label="the trace" />;
  }
  return <Trace key={`${bank}:${traceId ?? ""}`} bank={bank} traceId={traceId ?? ""} />;
}

function Trace({ bank, traceId }: { readonly bank: string; readonly traceId: string }) {
  const [looks, setLooks] = useState(1);
  const state = useEndpoint<TraceDetailResponse | null>({
    key: `trace:${bank}:${traceId}:${looks}`,
    load: (signal) => orMissing(fetchTrace(bank, traceId, signal)),
    isEmpty: (data) => data === null,
  });
  if (state.kind !== "ready" || state.data === null) {
    return (
      <article>
        <h1 className="mb-4 font-display text-2xl font-semibold text-ink">Trace {traceId}</h1>
        {state.kind === "loading" ? <Loading label="the trace" /> : null}
        {state.kind === "empty" ? <Empty title="No such trace" message="This bank has no trace with the number in the URL." /> : null}
        {state.kind === "unavailable" ? <Unavailable /> : null}
      </article>
    );
  }
  const trace = state.data;
  return (
    <article>
      <nav aria-label="Trail" className="mb-3 text-sm text-muted">
        <Link className="hover:text-ink" to={`/engine/traces?bank=${bank}`}>
          Traces
        </Link>
        <span className="mx-2">/</span>
        <span className="text-ink">Trace {trace.trace_id}</span>
      </nav>
      <div className="mb-1 flex flex-wrap items-center gap-x-4 gap-y-2">
        <h1 className="font-display text-title font-semibold text-ink">Complaint {shortComplaint(trace.complaint_id, trace.run_id)}</h1>
        <TraceStatus status={trace.status} />
      </div>
      <p className="mb-5 text-sm text-muted">
        {trace.from_bank_id === null ? "A customer of this bank complained." : `${trace.from_bank_id} asked this bank to hold the money.`} The
        trace shows the accounts as they stood on {formatIstDateTime(trace.as_of)}.
      </p>
      {trace.status === "complete" ? (
        <TraceView trace={trace} bank={bank} start={null} />
      ) : (
        <Unfinished trace={trace} onLook={() => setLooks(looks + 1)} />
      )}
      <div className="hidden" data-testid="ready-count">
        {trace.hops.length}
      </div>
    </article>
  );
}

function Unfinished({ trace, onLook }: { readonly trace: TraceDetailResponse; readonly onLook: () => void }) {
  return (
    <section className="box max-w-[70ch] p-6" data-testid="trace-unfinished">
      <h2 className="font-display text-section text-ink">{trace.status === "failed" ? "No amounts" : "No amounts yet"}</h2>
      <p className="mt-1 text-sm text-muted">{TRACE_STATUS[trace.status].says}</p>
      {trace.failure_reason === null ? null : <p className="mt-3 break-words font-mono text-small text-amber">{trace.failure_reason}</p>}
      <p className="mt-3 text-small text-label">
        {trace.attempts} {trace.attempts === 1 ? "attempt" : "attempts"} so far
      </p>
      <button type="button" className="ctl mt-4" onClick={onLook}>
        Look again
      </button>
    </section>
  );
}
