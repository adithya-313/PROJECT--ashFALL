// File: ui/src/cases/CaseTrace.tsx
// Purpose: On the case page: the money traces that reached this account in this run, with the newest one drawn. Nothing
// is shown when no trace reached it, because most cases do not come from a trace.

import { Link } from "react-router";

import { fetchTrace, fetchTraces } from "@/api/engine/traces";
import type { TraceDetailResponse } from "@/api/engine/traces";
import { Unavailable } from "@/components/states/Unavailable";
import { useEndpoint } from "@/hooks/useEndpoint";
import { shortComplaint } from "@/lib/trace";
import { TraceView } from "@/trace/TraceView";

interface Found {
  readonly total: number;
  readonly newest: TraceDetailResponse | null;
}

/** The traces behind one case. */
export function CaseTrace({ bank, runId, accountId }: { readonly bank: string; readonly runId: string; readonly accountId: string }) {
  const state = useEndpoint<Found>({
    key: `case-trace:${bank}:${runId}:${accountId}`,
    load: async (signal) => {
      const list = await fetchTraces(bank, { runId, accountId }, 1, signal);
      const [first] = list.items;
      return { total: list.total, newest: first === undefined ? null : await fetchTrace(bank, String(first.trace_id), signal) };
    },
    isEmpty: (data) => data.newest === null,
  });
  if (state.kind === "unavailable") {
    return (
      <section className="mb-5" aria-label="Money trace">
        <Unavailable />
      </section>
    );
  }
  if (state.kind !== "ready" || state.data.newest === null) {
    return null;
  }
  const { newest, total } = state.data;
  return (
    <section className="mb-5" aria-label="Money trace" data-testid="case-trace">
      <div className="mb-3 flex flex-wrap items-center gap-3">
        <h2 className="font-display text-section text-ink">Stolen money from complaint {shortComplaint(newest.complaint_id, newest.run_id)} reached this account</h2>
        <Link className="ctl ml-auto" to={`/engine/traces/${newest.trace_id}?bank=${bank}`}>
          Open the trace
        </Link>
      </div>
      {total > 1 ? <p className="mb-3 text-small text-muted">The newest of {total} traces that reached it.</p> : null}
      <TraceView trace={newest} bank={bank} start={`account:${accountId}`} />
    </section>
  );
}
