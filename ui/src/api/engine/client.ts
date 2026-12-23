// File: ui/src/api/engine/client.ts
// Purpose: The only way an engine screen reads the console API. Every type here is taken from the generated
// OpenAPI schema, so a response model change shows up as a TypeScript error rather than a silent mismatch.

import { ApiError, getJson, postJson } from "@/api/http";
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

/** One decision's detail. */
export type DecisionDetailResponse = JsonBody<
  paths["/v1/console/{bank_id}/decisions/{payment_id}"]["get"]["responses"][200]
>;

/** Decision counts per time slice returned by GET /v1/console/{bank_id}/decision-counts. */
export type DecisionCountsResponse = JsonBody<
  paths["/v1/console/{bank_id}/decision-counts"]["get"]["responses"][200]
>;

/** One bank's overview. */
export type OverviewResponse = JsonBody<paths["/v1/console/{bank_id}/overview"]["get"]["responses"][200]>;

/** A page of actions returned by GET /v1/console/{bank_id}/actions. */
export type ActionListResponse = JsonBody<
  paths["/v1/console/{bank_id}/actions"]["get"]["responses"][200]
>;

/** One action's detail returned by GET /v1/console/{bank_id}/actions/{action_id}. */
export type ActionDetailResponse = JsonBody<
  paths["/v1/console/{bank_id}/actions/{action_id}"]["get"]["responses"][200]
>;

/** The open approval tasks returned by GET /v1/console/{bank_id}/approvals. */
export type ApprovalListResponse = JsonBody<
  paths["/v1/console/{bank_id}/approvals"]["get"]["responses"][200]
>;

/** The front of the case queue returned by GET /v1/console/{bank_id}/cases. */
export type CaseQueueResponse = JsonBody<paths["/v1/console/{bank_id}/cases"]["get"]["responses"][200]>;

/** One case returned by GET /v1/console/{bank_id}/cases/{case_id}. */
export type CaseDetailResponse = JsonBody<
  paths["/v1/console/{bank_id}/cases/{case_id}"]["get"]["responses"][200]
>;

/** A page of the shadow log returned by GET /v1/console/{bank_id}/shadow-log. */
export type ShadowLogResponse = JsonBody<
  paths["/v1/console/{bank_id}/shadow-log"]["get"]["responses"][200]
>;

/** What an approval task and its action became after an answer. */
export type ApprovalAnswerResponse = JsonBody<
  paths["/v1/console/{bank_id}/approvals/{task_id}/decision"]["post"]["responses"][200]
>;

/** A what-if response. */
export type WhatIfResponse = JsonBody<
  paths["/v1/console/{bank_id}/decisions/{payment_id}/what-if"]["post"]["responses"][200]
>;

/** An explain response. */
export type ExplainResponse = JsonBody<
  paths["/v1/console/{bank_id}/decisions/{payment_id}/explain"]["post"]["responses"][200]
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
export function fetchDecisions(
  bankId: string,
  options?: { limit?: number; before?: string; decision?: string },
  signal?: AbortSignal,
): Promise<DecisionListResponse> {
  const params = new URLSearchParams();
  if (options?.limit !== undefined) {
    params.set("limit", String(options.limit));
  }
  if (options?.before !== undefined) {
    params.set("before", options.before);
  }
  if (options?.decision !== undefined) {
    params.set("decision", options.decision);
  }
  const query = params.toString();
  return getJson<DecisionListResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/decisions${query === "" ? "" : `?${query}`}`,
    signal,
  );
}

/** Reads one bank's overview. */
export function fetchOverview(
  bankId: string,
  windowSeconds?: number,
  signal?: AbortSignal,
): Promise<OverviewResponse> {
  const params = new URLSearchParams();
  if (windowSeconds !== undefined) {
    params.set("window_seconds", String(windowSeconds));
  }
  const query = params.toString();
  return getJson<OverviewResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/overview${query === "" ? "" : `?${query}`}`,
    signal,
  );
}

/** Reads one bank's decision counts per time slice, ending at its newest stored event time. */
export function fetchDecisionCounts(
  bankId: string,
  windowMinutes: number,
  sliceSeconds: number,
  signal?: AbortSignal,
): Promise<DecisionCountsResponse> {
  return getJson<DecisionCountsResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/decision-counts` +
      `?window_minutes=${windowMinutes}&slice_seconds=${sliceSeconds}`,
    signal,
  );
}

/** Reads one decision. */
export function fetchDecision(bankId: string, paymentId: string, signal?: AbortSignal): Promise<DecisionDetailResponse> {
  return getJson<DecisionDetailResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/decisions/${encodeURIComponent(paymentId)}`,
    signal,
  );
}

/** Reads the saved model page. */
export function fetchModelPage(signal?: AbortSignal): Promise<ModelResponse> {
  return getJson<ModelResponse>(`${ENGINE_BASE}/v1/console/model`, signal);
}

/** Replays one decision with changed values. */
export async function postWhatIf(
  bankId: string,
  paymentId: string,
  body: { changes: Record<string, unknown>; model_unavailable: boolean },
  signal?: AbortSignal,
): Promise<WhatIfResponse> {
  const response = await fetch(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/decisions/${encodeURIComponent(paymentId)}/what-if`,
    {
      method: "POST",
      signal,
      headers: { "content-type": "application/json", accept: "application/json" },
      body: JSON.stringify(body),
    },
  );
  if (!response.ok) {
    const retryAfterHeader = response.headers.get("retry-after");
    const parsed = retryAfterHeader === null ? null : Number(retryAfterHeader);
    let message: string | null = null;
    try {
      const text = await response.text();
      const body = JSON.parse(text) as { detail?: unknown; message?: unknown; error?: { message?: unknown } };
      if (typeof body.detail === "string") message = body.detail;
      else if (typeof body.message === "string") message = body.message;
      else if (typeof body.error?.message === "string") message = body.error.message;
    } catch {
      // ignore
    }
    throw new ApiError(response.status, Number.isFinite(parsed) ? parsed : null, message);
  }
  return (await response.json()) as WhatIfResponse;
}

/** Explains one decision. */
export async function postExplain(
  bankId: string,
  paymentId: string,
  signal?: AbortSignal,
): Promise<ExplainResponse> {
  const response = await fetch(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/decisions/${encodeURIComponent(paymentId)}/explain`,
    { method: "POST", signal, headers: { accept: "application/json" } },
  );
  if (!response.ok) {
    let message: string | null = null;
    try {
      const text = await response.text();
      const body = JSON.parse(text) as { detail?: unknown; message?: unknown; error?: { message?: unknown } };
      if (typeof body.detail === "string") message = body.detail;
      else if (typeof body.message === "string") message = body.message;
      else if (typeof body.error?.message === "string") message = body.error.message;
    } catch {
      // ignore
    }
    throw new ApiError(response.status, null, message);
  }
  return (await response.json()) as ExplainResponse;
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

/** Reads one bank's action rows, newest decided first. */
export function fetchActions(
  bankId: string,
  options?: { status?: string; limit?: number },
  signal?: AbortSignal,
): Promise<ActionListResponse> {
  const params = new URLSearchParams();
  if (options?.status !== undefined) {
    params.set("status", options.status);
  }
  if (options?.limit !== undefined) {
    params.set("limit", String(options.limit));
  }
  const query = params.toString();
  return getJson<ActionListResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/actions${query === "" ? "" : `?${query}`}`,
    signal,
  );
}

/** Reads one action row with its stored decision snapshot. */
export function fetchAction(
  bankId: string,
  actionId: number,
  signal?: AbortSignal,
): Promise<ActionDetailResponse> {
  return getJson<ActionDetailResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/actions/${encodeURIComponent(String(actionId))}`,
    signal,
  );
}

/** Reads one bank's open approval tasks, oldest first. */
export function fetchApprovals(bankId: string, signal?: AbortSignal): Promise<ApprovalListResponse> {
  return getJson<ApprovalListResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/approvals`,
    signal,
  );
}

/** Reads the front of one bank's case queue; the totals describe the whole queue. */
export function fetchCases(bankId: string, limit: number, signal?: AbortSignal): Promise<CaseQueueResponse> {
  return getJson<CaseQueueResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/cases?limit=${limit}`,
    signal,
  );
}

/** Reads one case with its decision, actions, approval tasks and labels. */
export function fetchCase(bankId: string, caseId: string, signal?: AbortSignal): Promise<CaseDetailResponse> {
  return getJson<CaseDetailResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/cases/${encodeURIComponent(caseId)}`,
    signal,
  );
}

/** Records a person's verdict on one case and returns the closed case. */
export function postCaseVerdict(
  bankId: string,
  caseId: number,
  body: { verdict: "fraud" | "not_fraud"; reason: string },
): Promise<CaseDetailResponse> {
  return postJson<CaseDetailResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/cases/${caseId}/decision`,
    body,
  );
}

/** Approves or rejects one approval task. */
export function postApprovalAnswer(
  bankId: string,
  taskId: number,
  body: { decision: "approve" | "reject"; reason: string },
): Promise<ApprovalAnswerResponse> {
  return postJson<ApprovalAnswerResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/approvals/${taskId}/decision`,
    body,
  );
}

/** Reads the newest decisions of one bank with the outcomes learned since. */
export function fetchShadowLog(
  bankId: string,
  options: { kind?: string; hasOutcome?: boolean; limit: number },
  signal?: AbortSignal,
): Promise<ShadowLogResponse> {
  const params = new URLSearchParams({ limit: String(options.limit) });
  if (options.kind !== undefined) {
    params.set("kind", options.kind);
  }
  if (options.hasOutcome !== undefined) {
    params.set("has_outcome", String(options.hasOutcome));
  }
  return getJson<ShadowLogResponse>(
    `${ENGINE_BASE}/v1/console/${encodeURIComponent(bankId)}/shadow-log?${params.toString()}`,
    signal,
  );
}
