// File: ui/src/live/TimeSection.tsx
// Purpose: The Timing tab: the decision's stage_times from GET /decisions/{payment} as a bar against the 100 ms
// limit and as a list, with measured_stage_ms as the total; "not recorded" when there is no measured time.

import type { DecisionDetailResponse } from "@/api/engine/client";

/** Where the time of one decision went. */
export function TimeSection({ detail }: { readonly detail: DecisionDetailResponse }) {
  if (detail.measured_stage_ms == null) {
    return <p className="text-sm text-muted">not recorded</p>;
  }
  const stages = detail.stage_times ?? [];
  const look = (group: string) =>
    group === "waiting_on_others"
      ? "bg-[repeating-linear-gradient(135deg,#8d96a4_0_3px,#59616d_3px_6px)]"
      : "bg-ink";
  return (
    <>
      <div className="flex h-5 w-full overflow-hidden rounded-md bg-ink/10" data-testid="time-track">
        {stages.map((stage) => {
          const ms = stage.ms ?? 0;
          return (
            <div
              key={stage.name}
              title={`${stage.name}: ${stage.ms} ms`}
              data-testid={`time-segment-${stage.name}`}
              data-ms={ms}
              className={look(stage.group)}
              // The track stands for 100 ms, so a stage's milliseconds are its width in percent.
              style={{ width: `${ms}%`, minWidth: "2px" }}
            />
          );
        })}
      </div>
      <ul className="mt-3 text-sm">
        {stages.map((stage) => (
          <li key={stage.name} className="flex items-center gap-2 border-b border-line-subtle py-1.5">
            <span className={`h-3 w-3 rounded-sm ${look(stage.group)}`} />
            <span className="text-muted">{stage.name}</span>
            <span className="ml-auto font-mono text-ink" data-testid={`stage-${stage.name}-ms`}>
              {stage.ms == null ? "not recorded" : `${stage.ms.toFixed(1)} ms`}
            </span>
          </li>
        ))}
      </ul>
      <p className="mt-2 text-small text-label">Solid: own code. Striped: waiting on others.</p>
      <p className="mt-2 font-mono text-sm text-ink" data-testid="stage-total">
        {detail.measured_stage_ms.toFixed(1)} / 100 ms
      </p>
    </>
  );
}
