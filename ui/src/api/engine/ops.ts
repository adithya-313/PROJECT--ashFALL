// File: ui/src/api/engine/ops.ts
// Purpose: How the Ops page reads the console API: the committed load run, and the address of its saved charts.

import { getJson } from "@/api/http";
import type { paths } from "@/api/engine/schema";

type JsonBody<TResponse> = TResponse extends { content: { "application/json": infer Body } } ? Body : never;

/** The answer of GET /v1/console/ops. */
export type OpsResponse = JsonBody<paths["/v1/console/ops"]["get"]["responses"][200]>;

const BASE = "/api/engine/v1/console";

/** Reads the committed load run. Its report is null as long as none was committed. */
export function fetchOps(signal?: AbortSignal): Promise<OpsResponse> {
  return getJson(`${BASE}/ops`, signal);
}

/** Where the saved picture of one configuration's charts can be opened. */
export function savedChartsUrl(configuration: string): string {
  return `${BASE}/ops/charts/${encodeURIComponent(configuration)}`;
}
