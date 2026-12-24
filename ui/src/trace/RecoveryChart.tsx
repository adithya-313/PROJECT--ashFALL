// File: ui/src/trace/RecoveryChart.tsx
// Purpose: How much stolen money can still be held when a victim calls sooner or later, for the tracer and for the
// one-hop baseline. The points, the shares and the ranges are the committed SIMULATED measurement; the delays stand
// evenly spaced because on a true scale the first six would share one spot.

import { fetchRecovery } from "@/api/engine/traces";
import type { RecoveryResponse } from "@/api/engine/traces";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { useEndpoint } from "@/hooks/useEndpoint";
import { delayLabel } from "@/lib/trace";

const WIDTH = 1300;
const HEIGHT = 380;
const LEFT = 48;
const RIGHT = 190;
const TOP = 16;
const BOTTOM = 40;
const TICKS = [0, 0.2, 0.4, 0.6, 0.8] as const;

type Point = RecoveryResponse["points"][number];
type Method = "tracer" | "one_hop";

const COLOURS: Record<Method, string> = { tracer: "var(--color-ember)", one_hop: "var(--color-muted)" };

function percent(share: number): string {
  return `${(share * 100).toFixed(1)}%`;
}

function Chart({ points }: { readonly points: readonly Point[] }) {
  const x = (index: number) => LEFT + (index / Math.max(points.length - 1, 1)) * (WIDTH - LEFT - RIGHT);
  const y = (share: number) => HEIGHT - BOTTOM - (share / 0.85) * (HEIGHT - TOP - BOTTOM);
  const line = (value: (point: Point) => number) => points.map((point, index) => `${index === 0 ? "M" : "L"}${x(index)} ${y(value(point))}`).join("");
  const range = (method: Method) =>
    `${line((point) => point[method].held_share_95[1])}${[...points]
      .map((point, index) => `L${x(index)} ${y(point[method].held_share_95[0])}`)
      .reverse()
      .join("")}Z`;
  const last = points[points.length - 1];
  const end = x(points.length - 1) + 12;
  return (
    <div className="overflow-x-auto">
      <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="w-full min-w-[900px]" role="img" aria-label="Share of the stolen money held, by how long the victim waited" data-testid="recovery-chart">
        {TICKS.map((tick) => (
          <g key={tick}>
            <line x1={LEFT} x2={WIDTH - RIGHT} y1={y(tick)} y2={y(tick)} className="stroke-line-subtle" />
            <text x={LEFT - 10} y={y(tick) + 5} textAnchor="end" className="fill-label text-[13px]">
              {tick * 100}%
            </text>
          </g>
        ))}
        {points.map((point, index) => (
          <text key={point.delay_minutes} x={x(index)} y={HEIGHT - 14} textAnchor="middle" className="fill-label text-[13px]">
            {delayLabel(point.delay_minutes)}
          </text>
        ))}
        {(["one_hop", "tracer"] as const).map((method) => (
          <g key={method}>
            <path d={range(method)} fill={COLOURS[method]} opacity={0.12} />
            <path d={line((point) => point[method].returned_share)} fill="none" stroke={COLOURS[method]} strokeWidth={1.5} strokeDasharray="5 5" />
            <path d={line((point) => point[method].held_share)} fill="none" stroke={COLOURS[method]} strokeWidth={2.5} />
            {points.map((point, index) => (
              <circle key={point.delay_minutes} cx={x(index)} cy={y(point[method].held_share)} r={4} fill={COLOURS[method]}>
                <title>
                  {`${delayLabel(point.delay_minutes)}: ${percent(point[method].held_share)} held, 95% range ${percent(point[method].held_share_95[0])} to ${percent(point[method].held_share_95[1])}`}
                </title>
              </circle>
            ))}
          </g>
        ))}
        <text x={end} y={y(last.tracer.held_share) + 5} className="fill-ember-text text-[14px]">
          Tracer holds {percent(last.tracer.held_share)}
        </text>
        <text x={end} y={y(last.one_hop.held_share) + (last.one_hop.held_share >= last.tracer.returned_share ? 0 : 14)} className="fill-muted text-[14px]">
          One hop holds {percent(last.one_hop.held_share)}
        </text>
        <text x={x(0) + 6} y={y(points[0].tracer.returned_share) - 10} className="fill-muted text-[13px]">
          Dashed: given back to victims
        </text>
      </svg>
    </div>
  );
}

/** The chart with its label, its source and its limits. */
export function RecoverySection() {
  const state = useEndpoint<RecoveryResponse>({
    key: "recovery",
    load: (signal) => fetchRecovery(signal),
    isEmpty: (data) => data.points.length === 0,
  });
  return (
    <section className="box p-5" aria-label="What tracing is worth">
      <div className="mb-3 flex flex-wrap items-baseline gap-x-4 gap-y-1">
        <h2 className="font-display text-section text-ink">What tracing is worth</h2>
        <span className="chip chip-warn font-mono">SIMULATED</span>
        {state.kind === "ready" ? (
          <span className="text-small text-muted sm:ml-auto">
            {state.data.worlds} test worlds, {state.data.complaints} complaints, shaded 95% range
          </span>
        ) : null}
      </div>
      {state.kind === "loading" ? <Loading label="the measurement" /> : null}
      {state.kind === "unavailable" || state.kind === "empty" ? <Unavailable /> : null}
      {state.kind === "ready" ? <RecoveryBody data={state.data} /> : null}
    </section>
  );
}

function RecoveryBody({ data }: { readonly data: RecoveryResponse }) {
  const last = data.points[data.points.length - 1];
  return (
    <>
      <p className="mb-3 max-w-[75ch] text-sm text-muted">
        Share of the stolen money that can still be held, by how long the victim waited. One hop is the older method: it holds
        at the first account and once more at the newest receiver. When the victim calls within hours, both hold about the same.
      </p>
      <Chart points={data.points} />
      <p className="mt-3 max-w-[75ch] text-small text-muted">
        Held money can no longer leave; it has not been given back. The simulated world has no crypto exchange, so{" "}
        {(last.tracer.at_collectors_share * 100).toFixed(1)} of the {(last.tracer.held_share * 100).toFixed(1)} points the tracer holds after{" "}
        {delayLabel(last.delay_minutes)} rest at crypto collectors and would be gone in real life.
      </p>
    </>
  );
}
