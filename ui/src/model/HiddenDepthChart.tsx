// File: ui/src/model/HiddenDepthChart.tsx
// Purpose: The hidden-depth section of the model page: one bar per stored depth, its height the median recall,
// with the p10–p90 whisker and the accounts the depth covers.
import { formatMetric, type MetricPoint } from "./format";

/** One stored depth: the recall of its hidden mule and how many accounts it held. */
type DepthRow = {
  accounts_median?: unknown;
  accounts_total?: unknown;
  recall?: MetricPoint;
};

const PLOT_HEIGHT = 160;

export function HiddenDepthChart({ hiddenDepth }: { hiddenDepth: Record<string, unknown> }) {
  const data = (hiddenDepth.data as Record<string, unknown> | undefined) ?? hiddenDepth;
  const byDepth = (data.hidden_by_depth as Record<string, DepthRow> | undefined) ?? {};
  const depths = Object.keys(byDepth);

  if (depths.length === 0) {
    return (
      <p className="text-xs text-muted" data-testid="hidden-depth-empty">
        The saved hidden-depth file has no depths.
      </p>
    );
  }

  const medians = depths.map((depth) => (typeof byDepth[depth].recall?.median === "number" ? (byDepth[depth].recall?.median as number) : 0));
  const axisMax = Math.max(...medians, 0.0001);

  return (
    <div className="space-y-2">
      <div className="flex items-end gap-4" data-testid="hidden-depth-bars">
        {depths.map((depth) => {
          const recall = byDepth[depth].recall ?? {};
          const median = typeof recall.median === "number" ? recall.median : null;
          const p10 = typeof recall.p10 === "number" ? recall.p10 : null;
          const p90 = typeof recall.p90 === "number" ? recall.p90 : null;
          return (
            <div key={depth} className="flex flex-1 flex-col items-center gap-1" data-testid={`depth-${depth}`}>
              <span className="font-mono text-[11px] text-ink" data-testid={`depth-median-${depth}`}>
                {formatMetric(median, "fraction")}
              </span>
              <div className="relative w-full" style={{ height: PLOT_HEIGHT }}>
                {p10 !== null && p90 !== null ? (
                  <div
                    className="absolute left-1/2 w-px -translate-x-1/2 bg-muted"
                    data-testid={`depth-range-${depth}`}
                    style={{ bottom: `${(p10 / axisMax) * 100}%`, height: `${((p90 - p10) / axisMax) * 100}%` }}
                  />
                ) : null}
                {median !== null ? (
                  <div
                    className="absolute bottom-0 left-1/2 w-6 -translate-x-1/2 rounded-t bg-blue"
                    data-testid={`depth-fill-${depth}`}
                    style={{ height: `${(median / axisMax) * 100}%` }}
                  />
                ) : null}
              </div>
              <span className="text-xs text-muted">depth {depth}</span>
              <span className="text-[10px] text-muted">{String(byDepth[depth].accounts_total ?? "—")} accounts</span>
            </div>
          );
        })}
      </div>
      <p className="text-xs text-muted" data-testid="hidden-depth-note">
        bar: median recall · whisker: p10–p90 · {String(data.worlds_processed ?? "—")} worlds processed
      </p>
    </div>
  );
}
