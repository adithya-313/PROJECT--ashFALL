// File: ui/src/ops/OverloadTable.tsx
// Purpose: What happened far beyond the capacity, and whether the model took over again: one row per configuration.

import { configurationLabel, share } from "@/lib/ops";
import type { AnswerCounts, LoadReport } from "@/lib/ops";

/** The three ways a request ended, as one bar. The numbers stand beside it, so the bar is only a picture of them. */
function AnswerBar({ answers }: { readonly answers: AnswerCounts }) {
  const parts = [
    { key: "model", count: answers.by_model, colour: "bg-blue" },
    { key: "rules", count: answers.by_rules, colour: "bg-amber" },
    { key: "lost", count: answers.lost, colour: "bg-ember" },
  ];
  return (
    <div className="flex h-2 w-full min-w-32 overflow-hidden rounded-full bg-raised" aria-hidden="true">
      {parts.map((part) => (
        <div key={part.key} className={part.colour} style={{ width: `${answers.requests === 0 ? 0 : (part.count / answers.requests) * 100}%` }} />
      ))}
    </div>
  );
}

/** Overload and recovery of every configuration. */
export function OverloadTable({ report }: { readonly report: LoadReport }) {
  const pace = report.configurations[0]?.overload.per_second;
  return (
    <section className="box overflow-hidden">
      <div className="flex flex-wrap items-baseline justify-between gap-2 px-4 pt-3">
        <h2 className="font-display text-section text-ink">Beyond the capacity</h2>
        <p className="text-small text-muted">{pace} payments per second for a short time, then back to a calm pace</p>
      </div>
      <div className="mt-2 overflow-x-auto">
        <table className="w-full min-w-[760px] text-sm" data-testid="overload-table">
          <thead>
            <tr className="border-b border-line text-left text-small text-label">
              <th className="px-4 py-2 font-medium">What was running</th>
              <th className="px-3 py-2 font-medium">During the overload</th>
              <th className="px-3 py-2 text-right font-medium">By the model</th>
              <th className="px-3 py-2 text-right font-medium">By the rules</th>
              <th className="px-3 py-2 text-right font-medium">No answer</th>
              <th className="px-4 py-2 text-right font-medium">Afterwards by the model</th>
            </tr>
          </thead>
          <tbody>
            {report.configurations.map((configuration) => {
              const { during, afterwards } = configuration.overload;
              return (
                <tr key={configuration.name} className="border-b border-line-subtle" data-testid={`overload-row-${configuration.name}`}>
                  <th scope="row" className="px-4 py-3 text-left font-medium text-ink">
                    {configurationLabel(configuration)}
                  </th>
                  <td className="px-3 py-3">
                    <AnswerBar answers={during} />
                  </td>
                  <td className="px-3 py-3 text-right font-mono text-ink">{during.by_model.toLocaleString("en-IN")}</td>
                  <td className="px-3 py-3 text-right font-mono text-ink">{during.by_rules.toLocaleString("en-IN")}</td>
                  <td className={`px-3 py-3 text-right font-mono ${during.lost > 0 ? "text-ember-text" : "text-ink"}`}>{during.lost.toLocaleString("en-IN")}</td>
                  <td className="px-4 py-3 text-right font-mono text-ink">{share(afterwards.by_model, afterwards.requests)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="px-4 py-3 text-small text-label">
        When the model cannot answer in time, the written rules decide, so a payment is not kept waiting. The model takes over again by itself.
      </p>
    </section>
  );
}
