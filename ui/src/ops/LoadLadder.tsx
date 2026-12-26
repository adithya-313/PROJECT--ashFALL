// File: ui/src/ops/LoadLadder.tsx
// Purpose: The load run at one glance: a row per configuration, a column per pace. Each cell shows the time that 99 of
// 100 decisions stayed under, against the budget, and whether the pace was held.

import { formatMilliseconds } from "@/lib/format";
import { configurationLabel, share, timeBar } from "@/lib/ops";
import type { LoadReport, LoadStep } from "@/lib/ops";

/** One pace of one configuration. */
function Step({ step, budget }: { readonly step: LoadStep; readonly budget: number }) {
  const held = step.not_reached_because.length === 0;
  return (
    <td className="px-3 py-3 align-top" data-testid="load-step" data-held={held}>
      <p className="whitespace-nowrap font-mono text-ink" data-testid="load-p99">
        {step.p99_ms === null ? "—" : formatMilliseconds(step.p99_ms)}
      </p>
      {/* The line in the middle is the budget; a bar that crosses it is too slow. */}
      <div className="relative mt-1.5 h-1.5 w-full rounded-full bg-raised" aria-hidden="true">
        <div
          className={`h-full rounded-full ${held ? "bg-blue" : "bg-ember"}`}
          style={{ width: `${step.p99_ms === null ? 0 : timeBar(step.p99_ms, budget)}%` }}
        />
        <div className="absolute inset-y-[-3px] left-1/2 w-px bg-muted" />
      </div>
      <p className="mt-1.5 whitespace-nowrap text-small text-label" data-testid="load-p50">
        half under {step.p50_ms === null ? "—" : formatMilliseconds(step.p50_ms)}
      </p>
      <p className={`mt-0.5 text-small ${held ? "text-muted" : "text-ember-text"}`}>
        {held ? `held, ${share(step.answers.by_model, step.answers.requests)} by the model` : `not held: ${step.not_reached_because.join("; ")}`}
      </p>
    </td>
  );
}

/** The table of configurations and paces. */
export function LoadLadder({ report }: { readonly report: LoadReport }) {
  const paces = report.configurations[0]?.steps.map((step) => step.per_second) ?? [];
  return (
    <section className="box overflow-hidden">
      <div className="flex flex-wrap items-baseline justify-between gap-2 px-4 pt-3">
        <h2 className="font-display text-section text-ink">Time of a decision, by pace</h2>
        <p className="text-small text-muted">99 of 100 decisions were faster than the large number. The mark is the budget, {report.budget_ms} ms.</p>
      </div>
      <div className="mt-2 overflow-x-auto">
        {/* Fixed columns: the bars of all paces get the same length, otherwise they could not be compared. */}
        <table className="w-full min-w-[1080px] table-fixed text-sm" data-testid="load-table">
          <thead>
            <tr className="border-b border-line text-left text-small text-label">
              <th className="w-52 px-4 py-2 font-medium">What was running</th>
              <th className="w-24 px-3 py-2 text-right font-medium">Highest pace held</th>
              {paces.map((pace) => (
                <th key={pace} className="px-3 py-2 font-medium">
                  {pace} per second
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {report.configurations.map((configuration) => (
              <tr key={configuration.name} className="border-b border-line-subtle" data-testid={`load-row-${configuration.name}`}>
                <th scope="row" className="px-4 py-3 text-left align-top font-medium text-ink">
                  {configurationLabel(configuration)}
                </th>
                <td className="px-3 py-3 text-right align-top font-mono text-ink" data-testid="load-peak">
                  {configuration.peak_per_second === null ? "none" : `${configuration.peak_per_second}/s`}
                </td>
                {configuration.steps.map((step) => (
                  <Step key={step.per_second} step={step} budget={report.budget_ms} />
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="px-4 py-3 text-small text-label">
        A pace is held when every request was sent and answered in time, the model made at least {share(report.model_share_min, 1)} of the
        decisions, and the time is within the budget. {paces[0]} per second is the busiest minute of a festival evening in the simulated world.
      </p>
    </section>
  );
}
