// File: ui/src/model/CalibrationChart.tsx
// Purpose: The calibration section of the model page: predicted probability against observed rate, one mark per
// stored point, with the diagonal reference and the calibrator files the points came from.
import { isSha256, shortSha } from "./format";

/** One stored calibration bin. */
type CalibrationPoint = {
  bin?: number;
  count?: number;
  mean_probability?: number;
  observed_rate?: number;
  model?: string;
  state?: string;
  split?: string;
};

type PlottedPoint = CalibrationPoint & { mean_probability: number; observed_rate: number };

const WIDTH = 460;
const HEIGHT = 320;
const PAD = 48;

/** Maps a model name to the mark's colour. */
function markColor(model: string | undefined): string {
  return model === "payment" ? "var(--color-amber)" : "var(--color-violet)";
}

/** One model's chart. The two models have charts of their own, because they answer different questions. */
export function CalibrationChart({ calibration, model }: { calibration: Record<string, unknown>; model: "payment" | "account" }) {
  const data = (calibration.data as Record<string, unknown> | undefined) ?? calibration;
  const stored = Array.isArray(data.points) ? (data.points as CalibrationPoint[]) : [];
  const points = stored.filter(
    (point): point is PlottedPoint =>
      point.model === model && typeof point.mean_probability === "number" && typeof point.observed_rate === "number",
  );

  if (points.length === 0) {
    return (
      <p className="text-xs text-muted" data-testid="calibration-empty">
        The saved calibration file has no points for this model.
      </p>
    );
  }

  const axisMax = Math.max(...points.map((point) => Math.max(point.mean_probability, point.observed_rate)), 0.0001);
  const x = (value: number) => PAD + (value / axisMax) * (WIDTH - PAD * 2);
  const y = (value: number) => HEIGHT - PAD - (value / axisMax) * (HEIGHT - PAD * 2);
  const calibrator = (data.calibrator as Record<string, { file?: unknown; sha256?: unknown }> | undefined) ?? {};

  return (
    <div className="space-y-2">
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        className="w-full max-w-[460px]"
        role="img"
        aria-label="predicted probability against observed rate, one mark per stored bin"
        data-testid="calibration-chart"
        data-points={points.length}
      >
        <line x1={PAD} y1={HEIGHT - PAD} x2={WIDTH - PAD} y2={HEIGHT - PAD} stroke="#8b95a3" strokeWidth="1" />
        <line x1={PAD} y1={PAD} x2={PAD} y2={HEIGHT - PAD} stroke="#8b95a3" strokeWidth="1" />
        <line
          x1={x(0)}
          y1={y(0)}
          x2={x(axisMax)}
          y2={y(axisMax)}
          stroke="#8b95a3"
          strokeWidth="1"
          strokeDasharray="6 4"
          data-testid="calibration-diagonal"
        />
        {[0, axisMax / 2, axisMax].map((tick, index) => (
          <text key={index} x={PAD} y={y(tick) + 3} textAnchor="end" dx={-6} fontSize="10" fill="#8b95a3">
            {tick.toFixed(2)}
          </text>
        ))}
        {[0, axisMax / 2, axisMax].map((tick, index) => (
          <text key={index} x={x(tick)} y={HEIGHT - PAD + 14} textAnchor="middle" fontSize="10" fill="#8b95a3">
            {tick.toFixed(2)}
          </text>
        ))}
        {points.map((point, index) => (
          <circle
            key={index}
            data-testid="calibration-point"
            data-model={point.model ?? ""}
            data-state={point.state ?? ""}
            cx={x(point.mean_probability)}
            cy={y(point.observed_rate)}
            r={3}
            fill={markColor(point.model)}
            fillOpacity={point.state === "calibrated" ? 0.55 : 1}
          />
        ))}
        <text x={WIDTH / 2} y={HEIGHT - 8} textAnchor="middle" fontSize="10" fill="#8b95a3">
          predicted probability
        </text>
        <text x={14} y={HEIGHT / 2} textAnchor="middle" fontSize="10" fill="#8b95a3" transform={`rotate(-90 14 ${HEIGHT / 2})`}>
          observed rate
        </text>
      </svg>
      <p className="text-xs text-muted" data-testid="calibration-legend">
        One mark per group of scores: solid before calibration, faded after. On the dashed line a predicted 30% happens 30% of the time.
      </p>
      <dl className="space-y-1 text-xs" data-testid="calibration-files">
        {Object.entries(calibrator).filter(([name]) => name === model).map(([name, entry]) => (
          <div key={name} className="flex flex-wrap gap-2">
            <dt className="text-muted">calibrator</dt>
            <dd className="font-mono text-ink">
              {String(entry.file ?? "—")}
              {isSha256(entry.sha256) ? (
                <span className="ml-2 text-muted" title={entry.sha256}>
                  {shortSha(entry.sha256)}
                </span>
              ) : null}
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
