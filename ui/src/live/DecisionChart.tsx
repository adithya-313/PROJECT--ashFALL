// File: ui/src/live/DecisionChart.tsx
// Purpose: The time chart: one mark per decision in view (/decisions and the stream) at its event time and measured
// stage time, the 100 ms limit, and the p50 and p95 lines from /overview. Held payments also get a real button on
// their mark. Marks and buttons share one scale (chart.ts) at the measured width.

import { useEffect, useRef, useState } from "react";
import type { MouseEvent as ReactMouseEvent } from "react";

import { countOverLimit } from "@/lib/live";
import { clockIst } from "@/lib/liveview";

import { CHART_HEIGHT, PAD, stageToY, timeToX } from "./chart";
import { formatAmount } from "./format";
import type { LiveDecision, LiveOverview } from "./types";

/** A click this close to a mark selects it. */
const CLICK_REACH_PX = 24;

interface DecisionChartProps {
  readonly decisions: readonly LiveDecision[];
  readonly overview: LiveOverview;
  /** The stretch of event time shown. */
  readonly startMs: number;
  readonly endMs: number;
  readonly selectedPayment: string | null;
  readonly onSelectPayment: (paymentId: string) => void;
}

/** The canvas chart with its overlaid labels and buttons. */
export function DecisionChart(props: DecisionChartProps) {
  const { decisions, overview, startMs, endMs, selectedPayment, onSelectPayment } = props;
  const boxRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const box = boxRef.current;
    if (box === null) {
      return;
    }
    const observer = new ResizeObserver(() => setWidth(box.clientWidth));
    observer.observe(box);
    return () => observer.disconnect();
  }, []);

  const inView = decisions.filter((item) => {
    const time = new Date(item.event_time).getTime();
    // A row without a usable time cannot be placed, but must still be counted as not recorded below.
    return Number.isNaN(time) || (time >= startMs && time <= endMs);
  });
  const points = inView
    .filter((item) => item.measured_stage_ms != null)
    .map((item) => ({
      item,
      x: timeToX(new Date(item.event_time).getTime(), startMs, endMs, width),
      y: stageToY(item.measured_stage_ms as number),
    }));
  const overLimit = countOverLimit(points.map(({ item }) => ({ measured: item.measured_stage_ms })));
  const notRecorded = inView.length - points.length;

  useEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context || width === 0) {
      return;
    }
    const ratio = window.devicePixelRatio;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(CHART_HEIGHT * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    const styles = getComputedStyle(canvas);
    const colour = (name: string) => styles.getPropertyValue(`--color-${name}`).trim();

    function line(y: number, stroke: string, dash: number[]): void {
      context!.strokeStyle = stroke;
      context!.setLineDash(dash);
      context!.beginPath();
      context!.moveTo(PAD.left, y);
      context!.lineTo(width - PAD.right, y);
      context!.stroke();
      context!.setLineDash([]);
    }

    context.font = `11px ${styles.fontFamily}`;
    for (const tick of [1, 3, 10, 30, 100]) {
      context.fillStyle = colour("label");
      context.fillText(String(tick), 8, stageToY(tick) + 4);
      line(stageToY(tick), colour("line-subtle"), []);
    }
    line(stageToY(100), colour("muted"), []);
    context.fillStyle = colour("ink");
    context.fillText("ms, limit 100", PAD.left + 4, stageToY(100) - 5);
    for (const value of [overview.p50_measured_stage_ms, overview.p95_measured_stage_ms]) {
      if (value != null) {
        line(stageToY(value), colour("label"), [4, 4]);
      }
    }
    context.fillStyle = colour("label");
    for (let step = 0; step <= 4; step += 1) {
      const time = startMs + ((endMs - startMs) * step) / 4;
      const x = Math.min(width - PAD.right - 44, timeToX(time, startMs, endMs, width) - (step === 0 ? 0 : 22));
      context.fillText(clockIst(time), x, CHART_HEIGHT - 8);
    }

    for (const { item, x, y } of points) {
      context.beginPath();
      if (item.decision === "hold") {
        context.fillStyle = colour("ember");
        context.shadowColor = colour("ember");
        context.shadowBlur = 12;
        context.rect(x - 6, y - 6, 12, 12);
      } else if (item.decision === "warn") {
        context.fillStyle = colour("amber");
        context.moveTo(x, y - 5);
        context.lineTo(x + 5, y + 4);
        context.lineTo(x - 5, y + 4);
      } else if (item.decision === "allow") {
        context.fillStyle = colour("blue");
        context.arc(x, y, 3.5, 0, Math.PI * 2);
      } else {
        context.fillStyle = colour("label");
        context.rect(x - 4, y - 1.5, 8, 3);
      }
      context.fill();
      context.shadowBlur = 0;
      if (item.payment_id === selectedPayment) {
        context.strokeStyle = colour("ink");
        context.lineWidth = 2;
        context.beginPath();
        context.arc(x, y, 11, 0, Math.PI * 2);
        context.stroke();
        context.lineWidth = 1;
      }
    }
  });

  function selectNearest(event: ReactMouseEvent<HTMLCanvasElement>): void {
    const box = event.currentTarget.getBoundingClientRect();
    const near = points
      .map((point) => ({ point, away: Math.hypot(point.x - (event.clientX - box.left), point.y - (event.clientY - box.top)) }))
      .filter(({ away }) => away <= CLICK_REACH_PX)
      .sort((a, b) => a.away - b.away)[0];
    if (near !== undefined) {
      onSelectPayment(near.point.item.payment_id);
    }
  }

  // The labels sit on the same scale as their lines; when the lines are close, the p95 label stacks above.
  const p50 = overview.p50_measured_stage_ms;
  const p95 = overview.p95_measured_stage_ms;
  const p50Top = p50 == null ? null : stageToY(p50) - 18;
  let p95Top: number | null = null;
  if (p95 != null) {
    const close = p50Top !== null && Math.abs(stageToY(p95) - 18 - p50Top) < 18;
    p95Top = close && p50Top !== null ? p50Top - 18 : stageToY(p95) - 18;
  }

  return (
    <div className="px-2">
      <div ref={boxRef} className="relative" style={{ height: CHART_HEIGHT }} data-testid="decision-chart">
        <canvas ref={canvasRef} onClick={selectNearest} className="h-full w-full cursor-crosshair" />
        {p50Top === null || p50 == null ? null : (
          <span
            data-testid="chart-label-p50"
            className="pointer-events-none absolute right-3 whitespace-nowrap rounded bg-panel/90 px-1 font-mono text-[11px] text-muted"
            style={{ top: p50Top }}
          >
            typical {p50.toFixed(2)} ms
          </span>
        )}
        {p95Top === null || p95 == null ? null : (
          <span
            data-testid="chart-label-p95"
            className="pointer-events-none absolute right-3 whitespace-nowrap rounded bg-panel/90 px-1 font-mono text-[11px] text-muted"
            style={{ top: p95Top }}
          >
            95% faster than {p95.toFixed(2)} ms
          </span>
        )}
        {points
          .filter(({ item }) => item.decision === "hold")
          .map(({ item, x, y }) => (
            <button
              key={item.payment_id}
              type="button"
              aria-label={`Explain held payment of ${formatAmount(item.amount_paise)} at ${clockIst(item.event_time)}`}
              data-testid="held-marker"
              className="absolute h-11 w-11 -translate-x-1/2 -translate-y-1/2 cursor-pointer rounded-full"
              style={{ left: x, top: y }}
              onClick={() => onSelectPayment(item.payment_id)}
            />
          ))}
      </div>
      <p className="flex flex-wrap gap-x-4 px-3 text-small text-label">
        <span data-testid="chart-over-limit">{overLimit} over 100 ms</span>
        {notRecorded > 0 ? <span data-testid="chart-not-recorded">{notRecorded} not recorded</span> : null}
      </p>
    </div>
  );
}
