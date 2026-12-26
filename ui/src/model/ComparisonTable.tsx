// File: ui/src/model/ComparisonTable.tsx
// Purpose: The comparison section of the model page: one table for the ordinary test worlds and one
// for the harder stress worlds, one row per decider, one column per metric, each cell the median with its p10–p90
// beneath. The decision cut is stated above the tables.
import { COMPARISON_METRICS, formatMetric, formatRange, type MetricPoint } from "./format";

/** The stored decision cut: the key it came from, the file it came from, and its value. */
type DecisionCut = {
  key?: unknown;
  source?: unknown;
  value?: unknown;
};

/** Every decider's metrics in one kind of worlds. */
type Deciders = Record<string, Record<string, MetricPoint>>;

const DECIDER_NAMES: Record<string, string> = {
  rules: "Written rules",
  anomaly: "Anomaly score",
  rules_and_anomaly: "Rules and anomaly",
  xgboost: "Account model",
};

const METRIC_NAMES: Record<(typeof COMPARISON_METRICS)[number], string> = {
  recall_at_capacity: "Mules found within one day's reviews",
  genuine_restriction_rate: "Genuine accounts restricted",
  median_time_to_detection_hours: "Hours until found",
  yield_measured: "Alerts that were right",
  yield_reweighted: "The same at real-life fraud rates",
};

/** "The model finds 64.3% of the mules, the rules 36.8%", or null when one of the two numbers is missing. */
function headline(deciders: Deciders | undefined): string | null {
  const model = deciders?.xgboost?.recall_at_capacity;
  const rules = deciders?.rules?.recall_at_capacity;
  if (typeof model?.median !== "number" || typeof rules?.median !== "number") {
    return null;
  }
  return `With the same number of reviews a day, the account model finds ${formatMetric(model.median, model.unit)} of the mule accounts and the written rules ${formatMetric(rules.median, rules.unit)} (median test world).`;
}

export function ComparisonTable({ comparison }: { comparison: Record<string, unknown> }) {
  const data = (comparison.data as Record<string, unknown> | undefined) ?? comparison;
  const stress = data.stress as Deciders | undefined;
  const test = data.test as Deciders | undefined;
  const cut = data.decision_cut as DecisionCut | undefined;

  if (stress === undefined || Object.keys(stress).length === 0) {
    return (
      <p className="text-xs text-muted" data-testid="comparison-empty">
        The saved comparison file has no stress section.
      </p>
    );
  }

  const summary = headline(test);
  return (
    <div className="space-y-4">
      {summary === null ? null : <p className="max-w-[80ch] text-sm text-ink" data-testid="comparison-headline">{summary}</p>}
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
      {test === undefined ? null : <WorldsTable title="Test worlds" deciders={test} idPrefix="test-" />}
      <WorldsTable title="Stress worlds, extreme on purpose" deciders={stress} idPrefix="" />
    </div>
  );
}

/** The deciders side by side in one kind of worlds. `idPrefix` tells the two tables apart in tests. */
function WorldsTable({ title, deciders, idPrefix }: { readonly title: string; readonly deciders: Deciders; readonly idPrefix: string }) {
  const names = Object.keys(deciders);
  const metrics = COMPARISON_METRICS.filter((metric) => names.some((decider) => deciders[decider]?.[metric] !== undefined));
  return (
    <div>
      <h3 className="text-small font-medium text-ink">{title}</h3>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[760px] text-sm" data-testid={`${idPrefix}comparison-table`}>
          <thead>
            <tr className="text-left align-bottom text-small text-label">
              <th className="py-1 pr-3 font-normal">Who decides</th>
              {metrics.map((metric) => (
                <th key={metric} className="py-1 pr-3 max-w-40 font-normal" data-testid={`${idPrefix}comparison-column-${metric}`}>
                  {METRIC_NAMES[metric]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {names.map((decider) => (
              <tr key={decider} className="border-t border-line" data-testid={`${idPrefix}comparison-row-${decider}`}>
                <td className="py-1 pr-3 text-ink">{DECIDER_NAMES[decider] ?? decider}</td>
                {metrics.map((metric) => {
                  const point = deciders[decider]?.[metric];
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
                      data-testid={`${idPrefix}comparison-cell-${decider}-${metric}`}
                    >
                      <span className="block font-mono text-ink" data-testid={`${idPrefix}comparison-median-${decider}-${metric}`}>
                        {formatMetric(point.median, point.unit)}
                      </span>
                      <span className="block font-mono text-small text-muted" data-testid={`${idPrefix}comparison-range-${decider}-${metric}`}>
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
