// File: ui/src/components/states/Unavailable.tsx
// Purpose: The shared unavailable state for a network error or a 5xx answer. It states that nothing is shown rather
// than old numbers, so the reader knows the screen is not quietly out of date.

import { CloudOff } from "lucide-react";

/** Shows that the API could not answer. */
export function Unavailable() {
  return (
    <section role="status" aria-live="polite" className="rounded-panel border border-line bg-panel p-8">
      <CloudOff aria-hidden="true" className="h-6 w-6 text-ember" />
      <h2 className="mt-4 font-display text-lg font-medium text-ink">Data unavailable</h2>
      <p className="mt-2 max-w-[60ch] text-sm text-muted">
        The console could not reach the API, so this page shows nothing rather than stale numbers. Try again in a
        moment.
      </p>
    </section>
  );
}
