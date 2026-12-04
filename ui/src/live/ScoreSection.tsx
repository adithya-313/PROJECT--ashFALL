// File: ui/src/live/ScoreSection.tsx
// Purpose: Section 02 of the X-ray panel: the risk score bar with warn and hold threshold lines, the score
// needle, and the raw and calibrated score values.

import { formatCalibratedScore, formatRawScore } from "./format";
import { scorePosition } from "./chart";
import type { DecisionDetailResponse } from "@/api/engine/client";

type ScoreSectionProps = {
  displayDetail: DecisionDetailResponse;
  thresholds: { hold: number; warn: number } | undefined;
};

export function ScoreSection({ displayDetail, thresholds }: ScoreSectionProps) {
  const rawScore = (displayDetail as { score_raw?: number | null }).score_raw ?? null;

  if (rawScore === null) {
    return (
      <section className="rounded-panel border border-line bg-panel p-4">
        <p className="text-xs font-semibold text-label">02 RISK SCORE</p>
        <p className="mt-2 text-sm text-muted">no model score (rules path / unscored)</p>
      </section>
    );
  }

  const warnPosition = thresholds === undefined ? 0 : scorePosition(thresholds.warn, 0.001, 1);
  const holdPosition = thresholds === undefined ? 0 : scorePosition(thresholds.hold, 0.001, 1);
  const rawPosition = scorePosition(rawScore, 0.001, 1);

  return (
    <section className="rounded-panel border border-line bg-panel p-4">
      <p className="text-xs font-semibold text-label">02 RISK SCORE</p>
      <p className="mt-2 text-sm text-ink" data-testid="score-raw">
        raw score {formatRawScore(rawScore)}
      </p>
      <div className="relative mt-3 h-3 rounded-full bg-raised">
        {thresholds !== undefined ? (
          <>
            <span
              className="absolute top-0 h-3 w-0.5 bg-amber"
              style={{ left: `${warnPosition * 100}%` }}
              title={String(thresholds.warn)}
              data-testid="threshold-warn"
            >
              <span className="absolute left-1 top-4 whitespace-nowrap text-xs text-amber">
                warn {thresholds.warn.toFixed(4)}
              </span>
            </span>
            <span
              className="absolute top-0 h-3 w-0.5 bg-ember"
              style={{ left: `${holdPosition * 100}%` }}
              title={String(thresholds.hold)}
              data-testid="threshold-hold"
            >
              <span className="absolute left-1 top-4 whitespace-nowrap text-xs text-ember">
                hold {thresholds.hold.toFixed(4)}
              </span>
            </span>
          </>
        ) : null}
        <span
          className="absolute top-1/2 h-4 w-4 -translate-y-1/2 rounded-full bg-ink"
          style={{ left: `${rawPosition * 100}%` }}
          data-testid="score-needle"
        />
      </div>
      <div className="mt-2 flex justify-between text-xs text-muted">
        <span>0.001</span>
        {thresholds !== undefined ? <span>warn {thresholds.warn} · hold {thresholds.hold}</span> : null}
        <span>1</span>
      </div>
      <p className="mt-2 text-sm text-ink">
        calibrated probability{" "}
        <span data-testid="score-calibrated">{formatCalibratedScore(displayDetail.score_calibrated)}</span>
      </p>
    </section>
  );
}
