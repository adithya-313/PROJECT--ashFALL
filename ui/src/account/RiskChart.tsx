// File: ui/src/account/RiskChart.tsx
// Purpose: "Risk of each payment": every point of GET /accounts/{id} at its event time and calibrated probability
// (filled = sent, hollow = received), a flag where each report arrived, and a line the reader moves to see what was
// known at that moment. Unscored points sit in their own lane. Everything is placed in percent of the same box.

import type { MouseEvent as ReactMouseEvent } from "react";
import { Flag } from "lucide-react";

import type { AccountResponse } from "@/api/engine/client";
import { formatIstDateTime } from "@/lib/format";

export type AccountPoint = AccountResponse["sent"][number];

/** The steps of the time line's slider. */
const STEPS = 1000;

/** The first and last instant the chart covers: every payment and every report. */
export function timeRange(data: AccountResponse): { from: number; to: number } {
  const times = [
    ...[...data.sent, ...data.received].map((point) => Date.parse(point.event_time)),
    ...data.labels.map((label) => Date.parse(label.arrival_time)),
  ];
  if (times.length === 0) {
    return { from: 0, to: 1 };
  }
  const from = times.reduce((least, time) => Math.min(least, time), Number.POSITIVE_INFINITY);
  const to = times.reduce((most, time) => Math.max(most, time), Number.NEGATIVE_INFINITY);
  return { from, to: to > from ? to : from + 1 };
}

/** The mark's look: the decision's colour and shape, filled for sent and outlined for received. */
function markClass(point: AccountPoint, sent: boolean): string {
  const colour = { allow: "blue", warn: "amber", hold: "ember" }[point.decision as "allow" | "warn" | "hold"] ?? "label";
  const fill: Record<string, string> = {
    blue: sent ? "bg-blue rounded-full" : "border-2 border-blue rounded-full",
    amber: sent ? "bg-amber rotate-45" : "border-2 border-amber rotate-45",
    ember: sent ? "bg-ember" : "border-2 border-ember",
    label: sent ? "bg-label" : "border-2 border-label",
  };
  return `h-2.5 w-2.5 ${fill[colour]}`;
}

interface RiskChartProps {
  readonly data: AccountResponse;
  /** The moment of the time line, in milliseconds. */
  readonly cursor: number;
  readonly onCursorChange: (time: number) => void;
  readonly selectedPaymentId: string | null;
  readonly onSelect: (paymentId: string) => void;
}

/** The chart, its lane of unscored payments and the time line. */
export function RiskChart({ data, cursor, onCursorChange, selectedPaymentId, onSelect }: RiskChartProps) {
  const { from, to } = timeRange(data);
  const left = (time: string | number) => ((typeof time === "number" ? time : Date.parse(time)) - from) / (to - from) * 100;
  const top = (score: number) => (1 - score) * 100;
  const later = (time: string) => (Date.parse(time) > cursor ? "opacity-25" : "");
  const points = [
    ...data.sent.map((point) => ({ point, sent: true })),
    ...data.received.map((point) => ({ point, sent: false })),
  ];
  const scored = points.filter(({ point }) => point.score_calibrated !== null);
  const unscored = points.filter(({ point }) => point.score_calibrated === null);

  function selectNearest(event: ReactMouseEvent<HTMLDivElement>): void {
    const box = event.currentTarget.getBoundingClientRect();
    const near = scored
      .map(({ point }) => ({
        point,
        away: Math.hypot(
          (left(point.event_time) / 100) * box.width - (event.clientX - box.left),
          (top(point.score_calibrated as number) / 100) * box.height - (event.clientY - box.top),
        ),
      }))
      .filter(({ away }) => away <= 16)
      .sort((a, b) => a.away - b.away)[0];
    if (near !== undefined) {
      onSelect(near.point.payment_id);
    }
  }

  return (
    <>
      <div
        data-testid="account-chart"
        data-plotted-count={scored.length}
        className="relative ml-12 mr-3 mt-3 h-64"
        onClick={selectNearest}
      >
        {[0, 25, 50, 75, 100].map((tick) => (
          <div key={tick} className="absolute inset-x-0 border-t border-line-subtle" style={{ top: `${100 - tick}%` }}>
            <span className="absolute -left-11 -top-2 font-mono text-small text-label">{tick}%</span>
          </div>
        ))}
        {data.labels.map((label) => (
          <span
            key={label.label_id}
            className={`absolute inset-y-0 border-l border-dashed border-muted ${later(label.arrival_time)}`}
            style={{ left: `${left(label.arrival_time)}%` }}
            title={`${label.verdict} from ${label.source}, arrived ${formatIstDateTime(label.arrival_time)}`}
          >
            <Flag aria-hidden="true" className="absolute -bottom-4 h-3.5 w-3.5 text-ink" />
          </span>
        ))}
        <span className="absolute inset-y-0 w-0.5 bg-ink" style={{ left: `${left(cursor)}%` }} />
        {scored.map(({ point, sent }) => (
          <span
            key={`${sent}-${point.payment_id}`}
            className={`absolute -translate-x-1/2 -translate-y-1/2 ${later(point.event_time)}`}
            style={{ left: `${left(point.event_time)}%`, top: `${top(point.score_calibrated as number)}%` }}
          >
            <span className={`block ${markClass(point, sent)}`} />
          </span>
        ))}
        {scored
          .filter(({ point }) => point.decision === "hold" || point.payment_id === selectedPaymentId)
          .map(({ point, sent }) => (
            <button
              key={`${sent}-${point.payment_id}`}
              type="button"
              data-testid="account-point"
              data-payment-id={point.payment_id}
              aria-label={`Payment ${point.payment_id}`}
              aria-pressed={point.payment_id === selectedPaymentId}
              className="absolute h-6 w-6 -translate-x-1/2 -translate-y-1/2 cursor-pointer rounded-full aria-pressed:ring-2 aria-pressed:ring-ink"
              style={{ left: `${left(point.event_time)}%`, top: `${top(point.score_calibrated as number)}%` }}
              onClick={(event) => {
                event.stopPropagation();
                onSelect(point.payment_id);
              }}
            />
          ))}
      </div>
      <div className="ml-12 mr-3 mt-5" data-testid="no-score-lane">
        <p className="text-small text-muted">No score (rules path or unscored): {unscored.length}</p>
        <div className="relative mt-1 h-5" data-testid="lane-markers">
          {unscored.map(({ point, sent }) => (
            <span
              key={`${sent}-${point.payment_id}`}
              data-testid="lane-marker"
              className={`absolute top-0.5 h-4 w-1 rounded ${
                { allow: "bg-blue", warn: "bg-amber", hold: "bg-ember" }[point.decision as "allow" | "warn" | "hold"] ??
                "bg-muted"
              } ${later(point.event_time)}`}
              style={{ left: `${left(point.event_time)}%` }}
              title={`${point.decision} ${point.payment_id}`}
            />
          ))}
        </div>
      </div>
      <label className="ml-12 mr-3 block pb-3 text-small text-muted">
        What the bank knew at {formatIstDateTime(new Date(cursor).toISOString())}
        <input
          type="range"
          min={0}
          max={STEPS}
          value={Math.round(((cursor - from) / (to - from)) * STEPS)}
          onChange={(event) => onCursorChange(from + (Number(event.target.value) / STEPS) * (to - from))}
          className="block h-11 w-full accent-ink"
          aria-label="Time line"
        />
      </label>
    </>
  );
}
