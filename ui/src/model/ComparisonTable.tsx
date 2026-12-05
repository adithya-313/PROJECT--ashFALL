// File: ui/src/model/ComparisonTable.tsx
// Purpose: The comparison section of the model page: one row per decider in the saved stress section, one column
// per metric, each cell the median with its p10–p90 beneath. The decision cut is stated above the table.
import { COMPARISON_METRICS, formatMetric, formatRange, type MetricPoint } from "./format";

/** The stored decision cut: the key it came from, the file it came from, and its value. */
type DecisionCut = {
  key?: unknown;
  source?: unknown;
  value?: unknown;
};

export function ComparisonTable({ comparison }: { comparison: Record<string, unknown> }) {
  const data = (comparison.data as Record<string, unknown> | undefined) ?? comparison;
  const stress = data.stress as Record<string, Record<string, MetricPoint>> | undefined;
  const cut = data.decision_cut as DecisionCut | undefined;

  if (stress === undefined || Object.keys(stress).length === 0) {
    return (
      <p className="text-xs text-muted" data-testid="comparison-empty">
        The saved comparison file has no stress section.
      </p>
    );
  }

  const deciders = Object.keys(stress);
  const metrics = COMPARISON_METRICS.filter((metric) => deciders.some((decider) => stress[decider]?.[metric] !== undefined));

  return (
    <div className="space-y-3">
      {cut === undefined ? null : (
        <p className="text-xs text-muted" data-testid="comparison-cut">
          decision cut{" "}
          <span className="font-mono text-ink" title={String(cut.value)} data-testid="comparison-cut-value">
            {typeof cut.value === "number" ? cut.value.toFixed(4) : String(cut.value ?? "—")}
          </span>{" "}
          from{" "}
          <span className="font-mono text-ink" data-testid="comparison-cut-source">
            {String(cut.source ?? "—")}
          </span>
          {typeof cut.key === "string" ? <span className="ml-1">({cut.key})</span> : null}
        </p>
      )}
      <div className="overflow-x-auto">
        <table className="w-full text-xs" data-testid="comparison-table">
          <thead>
            <tr className="text-left text-muted">
              <th className="py-1 pr-3 font-normal">decider</th>
              {metrics.map((metric) => (
                <th key={metric} className="py-1 pr-3 font-mono font-normal" data-testid={`comparison-column-${metric}`}>
                  {metric}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {deciders.map((decider) => (
              <tr key={decider} className="border-t border-line" data-testid={`comparison-row-${decider}`}>
                <td className="py-1 pr-3 font-mono text-ink">{decider}</td>
                {metrics.map((metric) => {
                  const point = stress[decider]?.[metric];
                  if (point === undefined) {
                    return (
                      <td key={metric} className="py-1 pr-3 text-muted">
                        —
                      </td>
                    );
                  }
                  return (
                    <td
                      key={metric}
                      className="py-1 pr-3 align-top"
                      title={`world_count ${String(point.world_count ?? "—")}`}
                      data-testid={`comparison-cell-${decider}-${metric}`}
                    >
                      <span className="block font-mono text-ink" data-testid={`comparison-median-${decider}-${metric}`}>
                        {formatMetric(point.median, point.unit)}
                      </span>
                      <span className="block font-mono text-[11px] text-muted" data-testid={`comparison-range-${decider}-${metric}`}>
                        {formatRange(point)}
                      </span>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
