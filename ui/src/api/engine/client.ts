// File: ui/src/api/engine/client.ts
// Purpose: The only way an engine screen reads the console API. Every type here is taken from the generated
// OpenAPI schema, so a response model change shows up as a TypeScript error rather than a silent mismatch.

import { getJson } from "@/api/http";
import type { paths } from "@/api/engine/schema";

/** Extracts the JSON body of one generated response. */
type JsonBody<TResponse> = TResponse extends { content: { "application/json": infer Body } } ? Body : never;

/** The bank list returned by GET /v1/console/banks. */
export type BanksResponse = JsonBody<paths["/v1/console/banks"]["get"]["responses"][200]>;

/** The saved Level 18 files returned by GET /v1/console/model. */
export type ModelResponse = JsonBody<paths["/v1/console/model"]["get"]["responses"][200]>;

/** A page of decisions returned by GET /v1/console/{bank_id}/decisions. */
export type DecisionListResponse = JsonBody<
  paths["/v1/console/{bank_id}/decisions"]["get"]["responses"][200]
>;

/** One account's page returned by GET /v1/console/{bank_id}/accounts/{account_id}. */
export type AccountResponse = JsonBody<
  paths["/v1/console/{bank_id}/accounts/{account_id}"]["get"]["responses"][200]
>;

const ENGINE_BASE = "/api/engine";

/** Reads the banks the console offers. */
export function fetchBanks(signal?: AbortSignal): Promise<BanksResponse> {
  return getJson<BanksResponse>(`${ENGINE_BASE}/v1/console/banks`, signal);
}

/** Reads the saved model files. */
export function fetchModel(signal?: AbortSignal): Promise<ModelResponse> {
  return getJson<ModelResponse>(`${ENGINE_BASE}/v1/console/model`, signal);
}

/** Reads the newest decisions of one bank. */
export function fetchDecisions(bankId: string, signal?: AbortSignal): Promise<DecisionListResponse> {
  return getJson<DecisionListResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/decisions`,
    signal,
  );
}

/** Reads one account's payment risk page for one bank. */
export function fetchAccount(
  bankId: string,
  accountId: string,
  signal?: AbortSignal,
): Promise<AccountResponse> {
  return getJson<AccountResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/accounts/${encodeURIComponent(accountId)}`,
    signal,
  );
}
