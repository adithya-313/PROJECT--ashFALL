// File: ui/src/live/TimeSection.tsx
// Purpose: Section 04 of the X-ray panel: the stage-time bar and per-stage millisecond list, or a "not
// recorded" message when no measured time exists.

import type { DecisionDetailResponse } from "@/api/engine/client";

type TimeSectionProps = {
  detail: DecisionDetailResponse;
};

export function TimeSection({ detail }: TimeSectionProps) {
  if (detail.measured_stage_ms == null) {
    return (
      <section className="rounded-panel border border-line bg-panel p-4">
        <p className="text-xs font-semibold text-label">04 WHERE THE TIME WENT</p>
        <p className="mt-2 text-sm text-muted">not recorded</p>
      </section>
    );
  }

  const total = detail.measured_stage_ms as number;
  const stages = detail.stage_times ?? [];

  return (
    <section className="rounded-panel border border-line bg-panel p-4">
      <p className="text-xs font-semibold text-label">04 WHERE THE TIME WENT</p>
      <div className="mt-3 flex h-3 w-full overflow-hidden rounded-full bg-raised" data-testid="time-track">
        {stages.map((stage) => {
          const ms = stage.ms == null ? 0 : Number(stage.ms);
          const className = stage.group === "waiting_on_others" ? "h-3 bg-muted/40" : "h-3 bg-ember";
          return (
            <div
              key={stage.name}
              title={`${stage.name}: ${stage.ms} ms`}
              data-testid={`time-segment-${stage.name}`}
              data-ms={ms}
              className={className}
              style={{ width: `${ms}%`, minWidth: "2px" }}
            />
          );
        })}
      </div>
      <ul className="mt-3 space-y-1 text-xs text-muted">
        {stages.map((stage) => (
          <li key={stage.name} className="flex justify-between">
            <span>{stage.name}</span>
            <span className="font-mono" data-testid={`stage-${stage.name}-ms`}>
              {stage.ms == null ? "not recorded" : `${Number(stage.ms).toFixed(1)} ms`}
            </span>
          </li>
        ))}
      </ul>
      <p className="mt-2 text-sm text-ink" data-testid="stage-total">
        {total.toFixed(1)} / 100 ms
      </p>
    </section>
  );
}
