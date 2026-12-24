// File: ui/src/api/engine/traces.ts
// Purpose: How the trace screens read the console API: the list of traces, one trace, and the recovery curve. The
// types come from the generated schema, so a changed response shows up as a TypeScript error.

import { getJson } from "@/api/http";
import type { paths } from "@/api/engine/schema";

type JsonBody<TResponse> = TResponse extends { content: { "application/json": infer Body } } ? Body : never;

/** A page of traces returned by GET /v1/console/{bank_id}/traces. */
export type TraceListResponse = JsonBody<paths["/v1/console/{bank_id}/traces"]["get"]["responses"][200]>;

/** One trace returned by GET /v1/console/{bank_id}/traces/{trace_id}. */
export type TraceDetailResponse = JsonBody<
  paths["/v1/console/{bank_id}/traces/{trace_id}"]["get"]["responses"][200]
>;

/** The committed SIMULATED measurement returned by GET /v1/console/recovery. */
export type RecoveryResponse = JsonBody<paths["/v1/console/recovery"]["get"]["responses"][200]>;

const BASE = "/api/engine/v1/console";

/** What a list of traces may be narrowed to. */
export interface TraceFilter {
  readonly complaintId?: string | null;
  readonly runId?: string;
  readonly accountId?: string;
}

/** Reads the bank's traces, newest first. */
export function fetchTraces(bank: string, filter: TraceFilter, limit: number, signal?: AbortSignal): Promise<TraceListResponse> {
  const query = new URLSearchParams({ limit: String(limit) });
  if (filter.complaintId) {
    query.set("complaint_id", filter.complaintId);
  }
  if (filter.runId !== undefined) {
    query.set("run_id", filter.runId);
  }
  if (filter.accountId !== undefined) {
    query.set("account_id", filter.accountId);
  }
  return getJson(`${BASE}/${encodeURIComponent(bank)}/traces?${query.toString()}`, signal);
}

/** Reads one trace. A trace of another bank answers 404. */
export function fetchTrace(bank: string, traceId: string, signal?: AbortSignal): Promise<TraceDetailResponse> {
  return getJson(`${BASE}/${encodeURIComponent(bank)}/traces/${encodeURIComponent(traceId)}`, signal);
}

/** Reads the recovery measurement. */
export function fetchRecovery(signal?: AbortSignal): Promise<RecoveryResponse> {
  return getJson(`${BASE}/recovery`, signal);
}
