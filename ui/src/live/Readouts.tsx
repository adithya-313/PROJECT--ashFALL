// File: ui/src/live/Readouts.tsx
// Purpose: The row of totals at the top of the Live screen: decided, allowed, warned, held, unscored, typical (p50)
// and 95% (p95) stage time. Every number is one field of GET /overview for the chosen window; nothing is computed.

import { StatusIcon, statusColour } from "./StatusShape";
import type { LiveOverview } from "./types";

/** A stage time with one decimal, or words when the API has none. */
function milliseconds(value: number | null | undefined): string {
  return value == null ? "not recorded" : `${value.toFixed(1)} ms`;
}

/** The totals strip. */
export function Readouts({ overview }: { readonly overview: LiveOverview }) {
  const cells = [
    { id: "total", label: "Decided", value: overview.total, status: null },
    { id: "allow", label: "Allowed", value: overview.allow, status: "allow" },
    { id: "warn", label: "Warned", value: overview.warn, status: "warn" },
    { id: "held", label: "Held", value: overview.hold, status: "hold" },
    { id: "unscored", label: "Unscored", value: overview.unscored, status: "unscored" },
    { id: "p50", label: "Typical decision", value: milliseconds(overview.p50_measured_stage_ms), status: null },
    { id: "p95", label: "95% within", value: milliseconds(overview.p95_measured_stage_ms), status: null },
  ];
  return (
    <dl className="box mb-4 grid grid-cols-2 gap-px overflow-hidden bg-line-subtle sm:grid-cols-4 xl:grid-cols-7">
      {cells.map((cell) => (
        <div key={cell.id} className="bg-panel px-4 py-3">
          <dt className="flex items-center gap-1.5 text-small text-muted">
            {cell.status === null ? null : (
              <span className={statusColour(cell.status)}>
                <StatusIcon decision={cell.status} />
              </span>
            )}
            {cell.label}
          </dt>
          <dd className="whitespace-nowrap font-mono text-xl text-ink" data-testid={`readout-${cell.id}`}>
            {cell.value ?? "—"}
          </dd>
        </div>
      ))}
    </dl>
  );
}
