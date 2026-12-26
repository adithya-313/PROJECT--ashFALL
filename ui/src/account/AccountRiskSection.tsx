// File: ui/src/account/AccountRiskSection.tsx
// Purpose: "Risk of the account itself": its stored scores over time, each marked with where it came from. It stands
// apart from the payments, because it answers another question: is this a mule's account, not is this payment a fraud.

import type { AccountResponse } from "@/api/engine/client";
import { formatIstDateTime } from "@/lib/format";
import { formatRawScore } from "@/live/format";

type History = AccountResponse["account_risk"];
type Point = History["points"][number];

const SOURCE_NAMES: Record<Point["source"], string> = { day_close: "Day close", live: "Live" };

/** The mark of a source, the same in the picture and in the list: a square for a day close, a dot for a live score. */
function Mark({ source }: { readonly source: Point["source"] }) {
  return <span aria-hidden="true" className={`inline-block h-2.5 w-2.5 shrink-0 ${source === "live" ? "rounded-full bg-violet" : "border-2 border-violet"}`} />;
}

/** The picture: time from left to right, score from bottom (0) to top (1). The list below has the same numbers. */
function Scores({ points }: { readonly points: readonly Point[] }) {
  const times = points.map((point) => Date.parse(point.moment));
  const from = Math.min(...times);
  const span = Math.max(...times) - from;
  // A single score, or several of the same moment, stands in the middle.
  const left = (point: Point) => (span === 0 ? 50 : ((Date.parse(point.moment) - from) / span) * 100);
  return (
    <div className="px-4 pb-2 pl-12 pr-8">
      <div className="relative h-36 border-y border-line-subtle" aria-hidden="true">
        <span className="absolute -left-8 -top-2 font-mono text-small text-label">1</span>
        <span className="absolute -bottom-2 -left-8 font-mono text-small text-label">0</span>
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="absolute inset-0 h-full w-full overflow-visible">
          <polyline
            points={points.map((point) => `${left(point)},${(1 - point.raw_score) * 100}`).join(" ")}
            fill="none"
            className="stroke-violet"
            strokeOpacity={0.45}
            strokeWidth={1.5}
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        {points.map((point) => (
          <span
            key={`${point.source}:${point.moment}`}
            className="absolute flex -translate-x-1/2 -translate-y-1/2"
            style={{ left: `${left(point)}%`, top: `${(1 - point.raw_score) * 100}%` }}
          >
            <Mark source={point.source} />
          </span>
        ))}
      </div>
    </div>
  );
}

const NOTHING: Record<Exclude<History["state"], "scored">, string> = {
  none: "This account has no stored score. An account is scored when a day closes, or some seconds after something happened to it.",
  unavailable: "The store of the scores does not answer, so nothing can be said about this account's risk now.",
};

/** The section on the account page. */
export function AccountRiskSection({ history }: { readonly history: History }) {
  return (
    <section className="box overflow-hidden" data-testid="account-risk" data-state={history.state}>
      <div className="flex flex-wrap items-baseline justify-between gap-2 px-4 pt-3">
        <h2 className="font-display text-section text-ink">Risk of the account itself</h2>
        <p className="flex items-center gap-4 text-small text-muted">
          <span className="flex items-center gap-1.5">
            <Mark source="day_close" /> after a closed day
          </span>
          <span className="flex items-center gap-1.5">
            <Mark source="live" /> live
          </span>
        </p>
      </div>
      <p className="px-4 pb-3 text-small text-label">
        How much the account looks like a money mule's. This is not the risk of a payment, and the number is the model's raw score, not a probability.
      </p>
      {history.state === "scored" ? (
        <>
          <Scores points={history.points} />
          <div className="max-h-72 overflow-auto">
            <table className="w-full text-sm">
              <thead className="sticky top-0 bg-panel">
                <tr className="border-y border-line text-left text-small text-label">
                  <th className="px-4 py-2 font-medium">Looked at</th>
                  <th className="px-2 py-2 font-medium">Source</th>
                  <th className="px-2 py-2 text-right font-medium">Rules fired</th>
                  <th className="px-4 py-2 text-right font-medium">Raw score</th>
                </tr>
              </thead>
              <tbody>
                {[...history.points].reverse().map((point) => (
                  <tr key={`${point.source}:${point.moment}`} className="border-b border-line-subtle" data-testid="account-risk-row">
                    <td className="whitespace-nowrap px-4 py-2 font-mono text-muted">{formatIstDateTime(point.moment)}</td>
                    <td className="px-2 py-2 text-ink">
                      <span className="flex items-center gap-2">
                        <Mark source={point.source} /> {SOURCE_NAMES[point.source]}
                      </span>
                    </td>
                    <td className="px-2 py-2 text-right font-mono text-ink">{point.rules_fired}</td>
                    <td className="px-4 py-2 text-right font-mono text-ink">{formatRawScore(point.raw_score)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <p className="px-4 pb-4 text-sm text-muted">{NOTHING[history.state]}</p>
      )}
    </section>
  );
}
