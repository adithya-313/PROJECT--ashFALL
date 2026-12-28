// File: ui/src/model/EngineUse.tsx
// Purpose: How the engine uses its two models: which part reads which score, and the cuts on each model's raw score.

import type { ModelResponse } from "@/api/engine/client";
import { formatRawScore } from "@/live/format";

type Reader = ModelResponse["score_readers"][number];
type Point = ModelResponse["operating_points"][number];

const MODEL_NAMES = { payment: "Payment model", account: "Account model" } as const;

/** A model's name with its colour: amber for payments and violet for accounts, as in the charts of this page. */
export function ModelName({ model }: { readonly model: keyof typeof MODEL_NAMES }) {
  return (
    <span className="inline-flex items-center gap-2 whitespace-nowrap text-ink">
      <span aria-hidden="true" className={`h-2.5 w-2.5 rounded-full ${model === "payment" ? "bg-amber" : "bg-violet"}`} />
      {MODEL_NAMES[model]}
    </span>
  );
}

/** The table "who reads what". */
export function ScoreReaders({ readers }: { readonly readers: readonly Reader[] }) {
  return (
    <section className="box overflow-hidden" data-testid="score-readers">
      <div className="px-5 pt-4">
        <h2 className="font-display text-section text-ink">Two models, two questions</h2>
        <p className="mt-1 max-w-[80ch] text-sm text-muted">
          The payment model asks whether one payment is part of a fraud. The account model asks whether an account belongs to a money mule. Each
          part of the engine reads only what is listed here.
        </p>
      </div>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full min-w-[720px] text-sm">
          <thead>
            <tr className="border-b border-line text-left text-small text-label">
              <th className="px-5 py-2 font-medium">Part of the engine</th>
              <th className="px-3 py-2 font-medium">Model</th>
              <th className="px-5 py-2 font-medium">What it reads</th>
            </tr>
          </thead>
          <tbody>
            {readers.map((reader) => (
              <tr key={reader.part} className="border-b border-line-subtle align-top last:border-0">
                <th scope="row" className="px-5 py-3 text-left font-medium text-ink">
                  {reader.part}
                </th>
                <td className="px-3 py-3">{reader.model === null ? <span className="text-muted">none</span> : <ModelName model={reader.model} />}</td>
                <td className="px-5 py-3 text-muted">
                  {reader.reads}.<span className="mt-1 block break-all font-mono text-small text-label">{reader.where}</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

/** The cuts of one model. */
export function OperatingPoints({ points }: { readonly points: readonly Point[] }) {
  return (
    <dl className="space-y-5" data-testid="operating-points">
      {points.map((point) => (
        <div key={point.name}>
          <dt className="text-small text-muted">Cut for {point.name}, raw score</dt>
          <dd>
            <span className="font-mono text-xl text-ink">{formatRawScore(point.cut)}</span>
            {point.share === null ? null : <span className="ml-3 text-sm text-muted">{Number((point.share * 100).toFixed(2))}% of payments</span>}
            <p className="mt-1 text-small text-label">{point.meaning}</p>
          </dd>
        </div>
      ))}
    </dl>
  );
}
