// File: ui/src/api/engine/copilot.ts
// Purpose: How the case page reads the copilot's stored explanation. The types come from the generated schema, so a
// changed response shows up as a TypeScript error.

import type { paths } from "@/api/engine/schema";
import { getJson } from "@/api/http";

type JsonBody<TResponse> = TResponse extends { content: { "application/json": infer Body } } ? Body : never;

/** The answer of GET /v1/console/{bank_id}/cases/{case_id}/explanation. */
export type CaseExplanation = JsonBody<
  paths["/v1/console/{bank_id}/cases/{case_id}/explanation"]["get"]["responses"][200]
>;

/** Reads the explanation of one case. */
export function fetchCaseExplanation(bank: string, caseId: number, signal?: AbortSignal): Promise<CaseExplanation> {
  return getJson(`/api/engine/v1/console/${encodeURIComponent(bank)}/cases/${caseId}/explanation`, signal);
}
