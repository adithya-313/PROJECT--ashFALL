// File: ui/src/api/engine/insideModel.ts
// Purpose: How "Inside the model" reads one stored decision. Asking never writes; a changed fact is only worked out.

import { ApiError, postJson } from "@/api/http";
import type { paths } from "@/api/engine/schema";

type InsideRoute = paths["/v1/console/{bank_id}/decisions/{payment_id}/inside-model"]["post"];
type JsonBody<TResponse> = TResponse extends { content: { "application/json": infer Body } } ? Body : never;

/** The answer of POST /v1/console/{bank_id}/decisions/{payment_id}/inside-model. */
export type InsideModelResponse = JsonBody<InsideRoute["responses"][200]>;

/** One fact with another value; null stands for "not known". */
export interface FactChange {
  readonly fact: string;
  readonly value: number | string | null;
}

/**
 * Reads the decision from inside the model, and with a change also what the trees would say then.
 *
 * An unknown payment (404) and a decision that no model made (409) are not faults, so they become answers with a reason.
 */
export async function fetchInsideModel(bank: string, paymentId: string, change: FactChange | null): Promise<InsideModelResponse> {
  const address = `/api/engine/v1/console/${encodeURIComponent(bank)}/decisions/${encodeURIComponent(paymentId)}/inside-model`;
  try {
    return await postJson<InsideModelResponse>(address, { change });
  } catch (error) {
    if (error instanceof ApiError && change === null) {
      if (error.status === 409) {
        return { available: false, reason: "the model did not make this decision" };
      }
      if (error.status === 404) {
        return { available: false, reason: "this bank has no decision for the payment in the URL" };
      }
    }
    throw error;
  }
}
