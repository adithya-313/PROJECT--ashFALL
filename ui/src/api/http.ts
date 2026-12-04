// File: ui/src/api/http.ts
// Purpose: One small JSON reader shared by both API clients. A non-2xx answer becomes an ApiError, so a page can
// switch to its unavailable state instead of reading an error body as if it were data.

/** A response the console cannot use, carrying the HTTP status for the page's error state. */
export class ApiError extends Error {
  /** The HTTP status the API answered with. */
  readonly status: number;

  constructor(status: number) {
    super(`The API answered with status ${status}`);
    this.name = "ApiError";
    this.status = status;
  }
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
  const response = await fetch(path, {
    signal,
    headers: { accept: "application/json" },
  });
  if (!response.ok) {
    throw new ApiError(response.status);
  }
  const body: unknown = await response.json();
  return body as T;
}
