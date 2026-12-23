// File: ui/src/api/http.ts
// Purpose: One small JSON reader shared by both API clients. A non-2xx answer becomes an ApiError, so a page can
// switch to its unavailable state instead of reading an error body as if it were data.

/** A response the console cannot use, carrying the HTTP status for the page's error state. */
export class ApiError extends Error {
  /** The HTTP status the API answered with. */
  readonly status: number;
  /** Seconds to wait when the API answered 429, when it provided one. */
  readonly retryAfter: number | null;
  /** The message text the API returned, if any. */
  readonly apiMessage: string | null;

  constructor(status: number, retryAfter: number | null = null, message: string | null = null) {
    super(message ?? `The API answered with status ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.retryAfter = retryAfter;
    this.apiMessage = message;
  }
}

/** Turns a refused response into an ApiError with the API's own message, when it sent one. */
async function errorFrom(response: Response): Promise<ApiError> {
  const retryAfterHeader = response.headers.get("retry-after");
  const parsed = retryAfterHeader === null ? null : Number(retryAfterHeader);
  let message: string | null = null;
  try {
    const text = await response.text();
    const body = JSON.parse(text) as { detail?: unknown; message?: unknown; error?: { message?: unknown } };
    if (typeof body.detail === "string") {
      message = body.detail;
    } else if (typeof body.message === "string") {
      message = body.message;
    } else if (typeof body.error?.message === "string") {
      message = body.error.message;
    }
  } catch {
    // A body that is not JSON carries no message; the status still says what happened.
  }
  return new ApiError(response.status, Number.isFinite(parsed) ? parsed : null, message);
}

/**
 * Reads JSON from a same-origin path.
 *
 * @param path The path under one of the two proxies, for example "/api/engine/v1/console/model".
 * @param signal Aborts the request when the page unmounts or the route changes.
 * @returns The parsed body, typed by the caller from the generated schema.
 * @throws ApiError when the response status is not 2xx.
 */
export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(path, { signal, headers: { accept: "application/json" } });
  if (!response.ok) {
    throw await errorFrom(response);
  }
  return (await response.json()) as T;
}

/**
 * Sends JSON to a same-origin path. It has no abort signal on purpose: a write that already left must be waited for,
 * so the screen never claims to know less than what was stored.
 *
 * @param path The path under one of the two proxies.
 * @param body The request body.
 * @returns The parsed answer, typed by the caller from the generated schema.
 * @throws ApiError when the response status is not 2xx.
 */
export async function postJson<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "content-type": "application/json", accept: "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    throw await errorFrom(response);
  }
  return (await response.json()) as T;
}

/**
 * Reads something that may honestly not exist.
 *
 * @param request A request started with getJson.
 * @returns The answer, or null when the API said 404. Every other failure stays a failure.
 */
export async function orMissing<T>(request: Promise<T>): Promise<T | null> {
  try {
    return await request;
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) {
      return null;
    }
    throw error;
  }
}
