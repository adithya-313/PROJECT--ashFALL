// File: ui/src/components/Facts.tsx
// Purpose: Two small pieces the case screens share: a strip of headline numbers and a list of labelled facts.

import type { ReactNode } from "react";

/** One headline number. The value is already formatted by the caller. */
export function Readout({ label, value, testId, tone }: {
  readonly label: string;
  readonly value: string;
  readonly testId: string;
  readonly tone?: "warn";
}) {
  return (
    <div className="bg-panel px-4 py-3">
      <dt className="text-small text-muted">{label}</dt>
      <dd className={`font-mono text-xl ${tone === "warn" ? "text-amber" : "text-ink"}`} data-testid={testId}>
        {value}
      </dd>
    </div>
  );
}

/** One labelled fact on its own line, label left and value right. */
export function FactLine({ label, children }: { readonly label: string; readonly children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-4 py-1.5 text-sm">
      <dt className="shrink-0 text-muted">{label}</dt>
      <dd className="min-w-0 break-words text-right font-mono text-ink">{children}</dd>
    </div>
  );
}
