// File: ui/src/live/ScoreSection.tsx
// Purpose: The score bar of the side card: allow, warn and hold stretches on a log scale from 0.001 to 1, the warn
// and hold lines from /model thresholds, a needle at the decision's score_raw, and the calibrated probability.

import type { DecisionDetailResponse } from "@/api/engine/client";
import { logScalePosition } from "@/lib/live";

import { formatCalibratedScore, formatRawScore } from "./format";

interface ScoreSectionProps {
  readonly detail: DecisionDetailResponse;
  readonly thresholds: { hold: number; warn: number } | undefined;
}

/** Where a score sits on the bar, in percent. */
function percent(score: number): number {
  return logScalePosition(score, 0.001, 1) * 100;
}

/** The score bar, or words when the decision has no model score. */
export function ScoreSection({ detail, thresholds }: ScoreSectionProps) {
  const rawScore = detail.score_raw ?? null;
  if (rawScore === null) {
    return <p className="text-sm text-muted">no model score (rules path / unscored)</p>;
  }
  return (
    <div>
      <p className="text-right font-mono text-sm text-ink" data-testid="score-raw">
        raw score {formatRawScore(rawScore)}
      </p>
      <div className="relative mb-10 mt-2 h-3 rounded-full bg-raised">
        {thresholds === undefined ? null : (
          <>
            <span
              className="absolute inset-y-0 left-0 rounded-l-full bg-blue/50"
              style={{ width: `${percent(thresholds.warn)}%` }}
            />
            <span
              className="absolute inset-y-0 bg-amber/60"
              style={{ left: `${percent(thresholds.warn)}%`, width: `${percent(thresholds.hold) - percent(thresholds.warn)}%` }}
            />
            <span className="absolute inset-y-0 right-0 rounded-r-full bg-ember" style={{ left: `${percent(thresholds.hold)}%` }} />
            <span
              className="absolute top-0 h-3 w-0.5 bg-amber"
              style={{ left: `${percent(thresholds.warn)}%` }}
              data-testid="threshold-warn"
            >
              <span className="absolute right-0 top-4 whitespace-nowrap text-small text-muted">
                warn {thresholds.warn.toFixed(4)}
              </span>
            </span>
            <span
              className="absolute top-0 h-3 w-0.5 bg-ember"
              style={{ left: `${percent(thresholds.hold)}%` }}
              data-testid="threshold-hold"
            >
              <span className="absolute right-0 top-9 whitespace-nowrap text-small text-muted">
                hold {thresholds.hold.toFixed(4)}
              </span>
            </span>
          </>
        )}
        <span
          className="absolute -top-1 h-5 w-1 -translate-x-1/2 rounded-sm bg-ink shadow-[0_0_0_3px_var(--color-ground)]"
          style={{ left: `${percent(rawScore)}%` }}
          data-testid="score-needle"
        />
      </div>
      <p className="text-small text-muted">
        calibrated probability{" "}
        <span className="font-mono text-ink" data-testid="score-calibrated">
          {formatCalibratedScore(detail.score_calibrated)}
        </span>
      </p>
    </div>
  );
}
