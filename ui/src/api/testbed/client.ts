// File: ui/src/api/testbed/client.ts
// Purpose: The only way a Testbed screen reads the read-only Testbed API. The response type comes from the
// generated OpenAPI schema; nothing about the shape is written by hand.

import { getJson } from "@/api/http";
import type { paths } from "@/api/testbed/schema";

/** Extracts the JSON body of one generated response. */
type JsonBody<TResponse> = TResponse extends { content: { "application/json": infer Body } } ? Body : never;

/** The stored showcase rows returned by GET /testbed/showcase. */
export type ShowcaseResponse = JsonBody<paths["/testbed/showcase"]["get"]["responses"][200]>;

const TESTBED_BASE = "/api/testbed";

/** Reads one row per built showcase level. */
export function fetchShowcase(signal?: AbortSignal): Promise<ShowcaseResponse> {
  return getJson<ShowcaseResponse>(`${TESTBED_BASE}/testbed/showcase`, signal);
}
