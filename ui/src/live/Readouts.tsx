// File: ui/src/live/Readouts.tsx
// Purpose: The four summary readout cards at the top of the live screen. Each card shows one number from the
// overview, with its data-testid on the element that displays the value.

import type { LiveOverview } from "./types";
import { formatPercent } from "./format";

type ReadoutsProps = {
  overview: LiveOverview | null;
  windowSeconds: number;
};

type ReadoutCardProps = {
  label: string;
  value: string | number;
  note: string;
  colour: string;
  testId: string;
};

function ReadoutCard({ label, value, note, colour, testId }: ReadoutCardProps) {
  return (
    <div className={`rounded-panel border border-line border-l-4 ${colour} bg-panel p-4`}>
      <p className="text-xs text-muted">{label}</p>
      <p className="mt-1 font-mono text-2xl text-ink" data-testid={testId}>
        {value}
      </p>
      <p className="mt-1 text-xs text-label">{note}</p>
    </div>
  );
}

function heldPercent(overview: LiveOverview | null): string {
  if (overview === null || overview.total == null || overview.total <= 0) {
    return "0.0";
  }
  return formatPercent(overview.hold ?? 0, overview.total);
}

function warnedPercent(overview: LiveOverview | null): string {
  if (overview === null || overview.total == null || overview.total <= 0) {
    return "0.0";
  }
  return formatPercent(overview.warn ?? 0, overview.total);
}

function p95Text(overview: LiveOverview | null): string {
  if (overview === null || overview.p95_measured_stage_ms == null) {
    return "not recorded";
  }
  return `${overview.p95_measured_stage_ms.toFixed(1)} ms`;
}

export function Readouts({ overview, windowSeconds }: ReadoutsProps) {
  const total = overview?.total ?? 0;
  const held = overview?.hold ?? 0;
  const warned = overview?.warn ?? 0;

  return (
    <div className="mb-6 grid grid-cols-4 gap-3">
      <ReadoutCard
        label="Payments decided"
        value={total}
        note={`in the last ${windowSeconds} s`}
        colour="border-blue"
        testId="readout-total"
      />
      <ReadoutCard
        label="Held"
        value={held}
        note={`${heldPercent(overview)}% of total`}
        colour="border-ember"
        testId="readout-held"
      />
      <ReadoutCard
        label="Warned"
        value={warned}
        note={`${warnedPercent(overview)}% of total`}
        colour="border-amber"
        testId="readout-warn"
      />
      <ReadoutCard
        label="95% decided within"
        value={p95Text(overview)}
        note="limit 100 ms"
        colour="border-blue"
        testId="readout-p95"
      />
    </div>
  );
}
