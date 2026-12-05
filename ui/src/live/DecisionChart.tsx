// File: ui/src/live/DecisionChart.tsx
// Purpose: The measured-stage chart: a canvas with the 100 ms limit, p50 and p95 lines, and one dot per
// recorded decision. Held decisions also get real buttons overlaid on their dots so they are keyboard
// reachable and selectable.

import { useEffect, useRef } from "react";

import { countOverLimit } from "@/lib/live";
import { formatAmount } from "./format";
import { dotRadius, stageToY, timeToX } from "./chart";
import type { LiveDecision, LiveOverview } from "./types";

type DecisionChartProps = {
  decisions: LiveDecision[];
  overview: LiveOverview | null;
  windowSeconds: number;
  newestTime: number;
  onSelectPayment: (paymentId: string) => void;
};

function heldDots(decisions: LiveDecision[], windowSeconds: number, newestTime: number) {
  const minTime = newestTime - windowSeconds * 1000;
  const maxTime = newestTime;
  return decisions
    .filter((item) => item.decision === "hold" && item.measured_stage_ms !== null)
    .map((item) => {
      const x = timeToX(item.event_time, minTime, maxTime, 900);
      const y = stageToY(item.measured_stage_ms as number, 320, 110);
      return { item, x, y };
    });
}

export function DecisionChart({ decisions, overview, windowSeconds, newestTime, onSelectPayment }: DecisionChartProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const plotted = decisions.filter((item) => item.measured_stage_ms != null);
  const overLimit = countOverLimit(plotted.map((item) => ({ measured: item.measured_stage_ms })));
  const notRecorded = decisions.length - plotted.length;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas === null) {
      return;
    }
    const context = canvas.getContext("2d");
    if (context === null) {
      return;
    }
    const width = canvas.width;
    const height = canvas.height;
    context.clearRect(0, 0, width, height);

    const minTime = newestTime - windowSeconds * 1000;
    const maxTime = newestTime;

    const limitY = stageToY(100, height, 110);
    context.strokeStyle = "#ff6b35";
    context.lineWidth = 2;
    context.beginPath();
    context.moveTo(20, limitY);
    context.lineTo(width - 20, limitY);
    context.stroke();
    context.fillStyle = "#ff8a5c";
    context.font = "12px sans-serif";
    context.fillText(`limit 100 ms`, 24, limitY - 6);
    context.fillText(`${overLimit} over`, 110, limitY - 6);

    // y-axis ticks on the log scale: 1, 10, 100 ms.
    context.fillStyle = "#8b95a3";
    context.font = "10px sans-serif";
    context.textAlign = "right";
    for (const tick of [1, 10, 100]) {
      const ty = stageToY(tick, height, 110);
      context.fillText(String(tick), 16, ty + 3);
    }
    context.textAlign = "left";

    if (overview !== null) {
      context.setLineDash([6, 4]);
      const y50 = overview.p50_measured_stage_ms !== null ? stageToY(overview.p50_measured_stage_ms, height, 110) : null;
      const y95 = overview.p95_measured_stage_ms !== null ? stageToY(overview.p95_measured_stage_ms, height, 110) : null;
      if (y50 !== null) {
        context.strokeStyle = "#a3acb9";
        context.beginPath();
        context.moveTo(20, y50);
        context.lineTo(width - 20, y50);
        context.stroke();
      }
      if (y95 !== null) {
        context.strokeStyle = "#5b9bff";
        context.beginPath();
        context.moveTo(20, y95);
        context.lineTo(width - 20, y95);
        context.stroke();
      }
      context.setLineDash([]);

      // Labels, stacked when within 14 px.
      context.font = "12px sans-serif";
      if (y50 !== null) {
        context.fillStyle = "#a3acb9";
        context.fillText("typical", width - 70, y50 - 6);
      }
      if (y95 !== null) {
        context.fillStyle = "#5b9bff";
        let labelY = y95 - 6;
        if (y50 !== null && Math.abs(y50 - y95) < 14) {
          // stack p95 above p50
          labelY = (y50 < y95 ? y50 : y95) - 22;
        }
        context.fillText("95% faster than", width - 110, labelY);
      }
    }

    for (const item of plotted) {
      const x = timeToX(item.event_time, minTime, maxTime, width);
      const y = stageToY(item.measured_stage_ms as number, height, 110);
      const radius = dotRadius(item.amount_paise);
      context.beginPath();
      context.arc(x, y, radius, 0, Math.PI * 2);
      if (item.decision === "hold") {
        context.fillStyle = "#ff6b35";
        context.shadowColor = "#ff6b35";
        context.shadowBlur = 8;
      } else if (item.decision === "warn") {
        context.fillStyle = "#f2b84b";
        context.shadowBlur = 0;
      } else if (item.decision === "allow") {
        context.fillStyle = "#5b9bff";
        context.shadowBlur = 0;
      } else {
        context.fillStyle = "#8b95a3";
        context.shadowBlur = 0;
      }
      context.fill();
      context.shadowBlur = 0;
    }

    context.fillStyle = "#8b95a3";
    context.font = "11px sans-serif";
    context.fillText("event time (IST)", width / 2 - 40, height - 4);
    context.save();
    context.translate(8, height / 2);
    context.rotate(-Math.PI / 2);
    context.fillText("measured stage time (sum of stages), ms", -120, 0);
    context.restore();
  }, [decisions, overview, windowSeconds, newestTime, plotted, overLimit]);

  if (decisions.length === 0) {
    return null;
  }

  return (
    <section className="rounded-panel border border-line bg-panel p-4">
      <div className="mb-2 flex items-center justify-between">
        <h2 className="font-display text-lg text-ink">How long each decision took</h2>
        <div className="flex gap-3 text-xs text-muted">
          <span>
            <span className="inline-block h-2 w-2 rounded-full bg-blue" /> allow
          </span>
          <span>
            <span className="inline-block h-2 w-2 rounded-full bg-amber" /> warn
          </span>
          <span>
            <span className="inline-block h-2 w-2 rounded-full bg-ember" /> hold
          </span>
        </div>
      </div>
      <div className="relative" style={{ width: "100%", height: 320 }}>
        <canvas ref={canvasRef} width={900} height={320} className="h-full w-full" />
        {heldDots(decisions, windowSeconds, newestTime).map(({ item, x, y }) => (
          <button
            key={item.payment_id}
            type="button"
            aria-label={`Explain held payment of ${formatAmount(item.amount_paise)} at ${formatTimeLabelForChart(item.event_time)}`}
            className="absolute h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-ember bg-ember/80"
            style={{ left: x, top: y }}
            onClick={() => onSelectPayment(item.payment_id)}
          />
        ))}
      </div>
      {notRecorded > 0 ? <p className="mt-2 text-xs text-muted" data-testid="chart-not-recorded">{notRecorded} not recorded</p> : null}
      <p className="mt-1 text-xs text-muted">
        axis: event time (IST) · measured stage time (sum of stages), ms · 0–110 ms
        <span className="ml-2" data-testid="chart-over-limit">
          {overLimit} over
        </span>
      </p>
    </section>
  );
}

function formatTimeLabelForChart(eventTime: string): string {
  return new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Kolkata",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).format(new Date(eventTime));
}
