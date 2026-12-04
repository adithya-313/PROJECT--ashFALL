// File: ui/src/pages/LivePage.tsx
// Purpose: The live decisions screen. It reads the selected bank's overview, decisions and model page, streams
// new decisions, draws the measured stage-time chart, lists held decisions, and shows the selected decision's
// answer, risk score, TreeSHAP explanation, stage breakdown and what-if preview.

import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router";

import { PageHeading } from "@/components/PageHeading";
import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import {
  fetchDecision,
  fetchDecisions,
  fetchModelPage,
  fetchOverview,
  postExplain,
  postWhatIf,
} from "@/api/engine/client";
import type { DecisionDetailResponse, ExplainResponse, WhatIfResponse } from "@/api/engine/client";
import { ApiError } from "@/api/http";
import { formatRupees } from "@/lib/format";
import {
  amountDotRadius,
  countNotRecorded,
  countOverLimit,
  formatTimeLabel,
  logScalePosition,
  mergeStreamedDecisions,
  sortContributionsByMagnitude,
} from "@/lib/live";

type Decision = ReturnType<typeof Object> & {
  payment_id: string;
  event_time: string;
  amount_paise: number;
  receiver_vpa: string | null;
  decision: string;
  score_raw?: number | null;
  score_calibrated: number | null;
  measured_stage_ms: number | null;
};

type Overview = {
  total: number;
  allow: number;
  warn: number;
  hold: number;
  unscored: number;
  recorded: number;
  not_recorded: number;
  p50_measured_stage_ms: number | null;
  p95_measured_stage_ms: number | null;
};

type ModelPage = {
  thresholds: { hold: number; warn: number };
  explanations: { enabled: boolean; reason: string | null };
};

const ENGINE_BASE = "/api/engine";
const VERDICT_COLOUR: Record<string, string> = {
  hold: "text-ember",
  warn: "text-amber",
  allow: "text-blue",
  unscored: "text-label",
};

function verdictSentence(decision: string, path: string | null, fallback: string | null): string {
  if (decision === "hold") {
    return "The decision path held this payment.";
  }
  if (decision === "warn") {
    return "The decision path warned on this payment.";
  }
  if (decision === "allow") {
    return "The decision path allowed this payment.";
  }
  if (path === "rules") {
    return "The rules path answered without a model score.";
  }
  if (fallback !== null) {
    return `The rules path answered because ${fallback}.`;
  }
  return "No model score was produced for this payment.";
}

function formatRelative(eventTime: string, newestTime: number): string {
  const diff = Math.max(0, newestTime - new Date(eventTime).getTime());
  const seconds = Math.round(diff / 1000);
  if (seconds < 60) {
    return `${seconds}s ago`;
  }
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) {
    return `${minutes}m ago`;
  }
  return `${Math.round(minutes / 60)}h ago`;
}

export function LivePage() {
  const { bank, banks } = useBank();
  const [searchParams, setSearchParams] = useSearchParams();
  const paymentFromUrl = searchParams.get("payment");

  const [windowSeconds, setWindowSeconds] = useState(30);
  const [overview, setOverview] = useState<Overview | null>(null);
  const [decisions, setDecisions] = useState<Decision[]>([]);
  const [model, setModel] = useState<ModelPage | null>(null);
  const [selectedPayment, setSelectedPayment] = useState<string | null>(paymentFromUrl);
  const [detail, setDetail] = useState<DecisionDetailResponse | null>(null);
  const [explain, setExplain] = useState<ExplainResponse | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [heldDecisions, setHeldDecisions] = useState<Decision[]>([]);
  const [heldBefore, setHeldBefore] = useState<string | null>(null);
  const [dataLoading, setDataLoading] = useState(true);
  const [dataError, setDataError] = useState(false);
  const [whatIfResult, setWhatIfResult] = useState<WhatIfResponse | null>(null);
  const [activeSwitches, setActiveSwitches] = useState<Set<string>>(new Set());
  const [rateLimitMessage, setRateLimitMessage] = useState<string | null>(null);

  const chartRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  // Keep the URL in step with the selected payment.
  useEffect(() => {
    if (selectedPayment === null) {
      return;
    }
    if (searchParams.get("payment") !== selectedPayment) {
      const next = new URLSearchParams(searchParams);
      next.set("payment", selectedPayment);
      setSearchParams(next, { replace: true });
    }
  }, [selectedPayment, searchParams, setSearchParams]);

  // Load overview, decisions and model whenever the bank or window changes.
  useEffect(() => {
    const controller = new AbortController();
    let cancelled = false;
    setOverview(null);
    setDecisions([]);
    setModel(null);
    setDataLoading(true);
    setDataError(false);

    async function load(): Promise<void> {
      try {
        const [overviewData, decisionsData, modelData] = await Promise.all([
          fetchOverview(bank, windowSeconds, controller.signal),
          fetchDecisions(bank, { limit: 100 }, controller.signal),
          fetchModelPage(controller.signal),
        ]);
        if (cancelled) {
          return;
        }
        setOverview(overviewData as unknown as Overview);
        setDecisions((decisionsData.decisions ?? []) as unknown as Decision[]);
        setModel(modelData as unknown as ModelPage);
      } catch {
        if (cancelled || controller.signal.aborted) {
          return;
        }
        setDataError(true);
        setOverview(null);
        setDecisions([]);
        setModel(null);
      } finally {
        if (!cancelled) {
          setDataLoading(false);
        }
      }
    }

    void load();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [bank, windowSeconds]);

  // Stream new decisions.
  useEffect(() => {
    const source = new EventSource(`${ENGINE_BASE}/v1/console/${encodeURIComponent(bank)}/stream`);
    source.addEventListener("decision", (event) => {
      try {
        const item = JSON.parse((event as MessageEvent).data) as Decision;
        setDecisions((previous) => mergeStreamedDecisions(previous, item) as Decision[]);
        if (item.decision === "hold") {
          setHeldDecisions((previous) => mergeStreamedDecisions(previous, item) as Decision[]);
        }
      } catch {
        // Ignore malformed events.
      }
    });
    return () => source.close();
  }, [bank]);

  // Load held decisions page.
  useEffect(() => {
    const controller = new AbortController();
    fetchDecisions(bank, { decision: "hold", limit: 4, before: heldBefore ?? undefined }, controller.signal)
      .then((data) => {
        const incoming = (data.decisions ?? []) as unknown as Decision[];
        setHeldDecisions((previous) =>
          heldBefore === null ? incoming : [...previous, ...incoming],
        );
      })
      .catch(() => {
        if (heldBefore === null) {
          setHeldDecisions([]);
        }
      });
    return () => controller.abort();
  }, [bank, heldBefore]);

  // Default selection: newest held decision.
  useEffect(() => {
    if (selectedPayment !== null) {
      return;
    }
    const newestHeld = heldDecisions[0]?.payment_id ?? decisions.find((item) => item.decision === "hold")?.payment_id;
    if (newestHeld !== undefined) {
      setSelectedPayment(newestHeld);
    } else if (decisions.length > 0) {
      setSelectedPayment(decisions[0].payment_id);
    }
  }, [decisions, heldDecisions, selectedPayment]);

  // Load the selected decision's detail.
  useEffect(() => {
    if (selectedPayment === null) {
      setDetail(null);
      return;
    }
    const controller = new AbortController();
    fetchDecision(bank, selectedPayment, controller.signal)
      .then((data) => setDetail(data))
      .catch(() => setDetail(null));
    return () => controller.abort();
  }, [bank, selectedPayment]);

  // Explain model decisions.
  useEffect(() => {
    if (detail === null || detail.decision_path !== "model") {
      setExplain(null);
      return;
    }
    setExplainLoading(true);
    const controller = new AbortController();
    postExplain(bank, detail.payment_id, controller.signal)
      .then((data) => setExplain(data))
      .catch(() => setExplain(null))
      .finally(() => setExplainLoading(false));
    return () => controller.abort();
  }, [bank, detail]);

  // Reset what-if when the selected decision changes.
  useEffect(() => {
    setWhatIfResult(null);
    setActiveSwitches(new Set());
    setRateLimitMessage(null);
  }, [selectedPayment]);

  const newestTime = useMemo(() => {
    if (decisions.length === 0) {
      return Date.now();
    }
    return Math.max(...decisions.map((item) => new Date(item.event_time).getTime()));
  }, [decisions]);

  const plotted = useMemo(
    () => decisions.filter((item) => item.measured_stage_ms !== null),
    [decisions],
  );

  const overLimit = useMemo(() => countOverLimit(plotted.map((item) => ({ measured: item.measured_stage_ms }))), [plotted]);
  const notRecorded = useMemo(() => countNotRecorded(decisions), [decisions]);

  // Draw the chart.
  useEffect(() => {
    const canvas = chartRef.current;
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
    const timeSpan = Math.max(1, maxTime - minTime);
    const toX = (eventTime: string) =>
      ((new Date(eventTime).getTime() - minTime) / timeSpan) * (width - 40) + 20;
    const toY = (value: number) => height - 20 - (value / 110) * (height - 40);

    // 100 ms limit line.
    context.strokeStyle = "#ff6b35";
    context.lineWidth = 2;
    context.beginPath();
    context.moveTo(20, toY(100));
    context.lineTo(width - 20, toY(100));
    context.stroke();
    context.fillStyle = "#ff8a5c";
    context.font = "12px sans-serif";
    context.fillText(`limit 100 ms · ${overLimit} over`, 24, toY(100) - 6);

    // p50 and p95 dashed lines.
    if (overview !== null) {
      context.setLineDash([6, 4]);
      if (overview.p50_measured_stage_ms !== null) {
        context.strokeStyle = "#a3acb9";
        context.beginPath();
        context.moveTo(20, toY(overview.p50_measured_stage_ms));
        context.lineTo(width - 20, toY(overview.p50_measured_stage_ms));
        context.stroke();
        context.fillStyle = "#a3acb9";
        context.fillText("typical", width - 70, toY(overview.p50_measured_stage_ms) - 6);
      }
      if (overview.p95_measured_stage_ms !== null) {
        context.strokeStyle = "#5b9bff";
        context.beginPath();
        context.moveTo(20, toY(overview.p95_measured_stage_ms));
        context.lineTo(width - 20, toY(overview.p95_measured_stage_ms));
        context.stroke();
        context.fillStyle = "#5b9bff";
        context.fillText("95% faster than", width - 110, toY(overview.p95_measured_stage_ms) - 6);
      }
      context.setLineDash([]);
    }

    // Dots.
    for (const item of plotted) {
      const x = toX(item.event_time);
      const y = toY(item.measured_stage_ms as number);
      const radius = amountDotRadius(item.amount_paise);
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

    // Axis labels.
    context.fillStyle = "#8b95a3";
    context.font = "11px sans-serif";
    context.fillText("event time (IST)", width / 2 - 40, height - 4);
    context.save();
    context.translate(8, height / 2);
    context.rotate(-Math.PI / 2);
    context.fillText("measured stage time (sum of stages), ms", -120, 0);
    context.restore();
  }, [decisions, overview, windowSeconds, newestTime, overLimit, plotted]);

  async function toggleSwitch(feature: string) {
    const next = new Set(activeSwitches);
    const turningOn = !next.has(feature);
    if (turningOn) {
      next.add(feature);
    } else {
      next.delete(feature);
    }
    setActiveSwitches(next);
    setRateLimitMessage(null);

    if (!turningOn) {
      setWhatIfResult(null);
      return;
    }

    const changes: Record<string, unknown> = {};
    if (feature === "current_balance_paise") {
      changes[feature] = 0;
    } else if (feature !== "model_server_down") {
      changes[feature] = false;
    }

    try {
      const result = await postWhatIf(bank, selectedPayment as string, {
        changes,
        model_unavailable: feature === "model_server_down",
      });
      setWhatIfResult(result);
    } catch (error) {
      if (error instanceof ApiError && error.status === 429) {
        setRateLimitMessage(`Rate limited. Try again in ${error.retryAfter ?? 60} seconds.`);
      } else {
        setRateLimitMessage("What-if replay is unavailable right now.");
      }
    }
  }

  const thresholds = model?.thresholds;
  const displayDetail =
    detail === null
      ? null
      : whatIfResult === null
        ? detail
        : ({ ...detail, ...whatIfResult.replayed } as DecisionDetailResponse);
  const isWhatIf = whatIfResult !== null;

  if (banks.kind === "loading" || dataLoading) {
    return (
      <article>
        <PageHeading title="Live decisions" description="The bank's newest decisions as they arrive." />
        <Loading label="decisions" />
      </article>
    );
  }

  if (banks.kind === "unavailable" || dataError) {
    return (
      <article>
        <PageHeading title="Live decisions" description="The bank's newest decisions as they arrive." />
        <Unavailable />
      </article>
    );
  }

  if (decisions.length === 0) {
    return (
      <article>
        <PageHeading title="Live decisions" description="The bank's newest decisions as they arrive." />
        <Empty title="No decisions yet" message="This bank has no stored decisions in the window." />
      </article>
    );
  }

  return (
    <article>
      <PageHeading title="Live decisions" description="The bank's newest decisions as they arrive, read from the console API." />

      <div className="mb-4 flex items-center gap-2">
        <span className="text-sm text-muted">Window:</span>
        {[30, 300, 1800].map((value) => (
          <button
            key={value}
            type="button"
            className={`rounded-control border px-3 py-1 text-sm ${
              windowSeconds === value ? "border-ember bg-ember/10 text-ink" : "border-line text-muted"
            }`}
            onClick={() => setWindowSeconds(value)}
          >
            {value === 30 ? "30 s" : value === 300 ? "5 min" : "30 min"}
          </button>
        ))}
      </div>

      {/* Readouts */}
      <div className="mb-6 grid grid-cols-4 gap-3">
        {[
          {
            label: "Payments decided",
            value: overview?.total ?? 0,
            note: `in the last ${windowSeconds} s`,
            colour: "border-blue",
          },
          {
            label: "Held",
            value: overview?.hold ?? 0,
            note: `${overview !== null && overview.total > 0 ? ((overview.hold / overview.total) * 100).toFixed(1) : "0.0"}% of total`,
            colour: "border-ember",
          },
          {
            label: "Warned",
            value: overview?.warn ?? 0,
            note: `${overview !== null && overview.total > 0 ? ((overview.warn / overview.total) * 100).toFixed(1) : "0.0"}% of total`,
            colour: "border-amber",
          },
          {
            label: "95% decided within",
            value: overview?.p95_measured_stage_ms === null ? "not recorded" : `${overview?.p95_measured_stage_ms?.toFixed(1)} ms`,
            note: "limit 100 ms",
            colour: "border-blue",
          },
        ].map((item) => (
          <div key={item.label} className={`rounded-panel border border-line border-l-4 ${item.colour} bg-panel p-4`}>
            <p className="text-xs text-muted">{item.label}</p>
            <p className="mt-1 font-mono text-2xl text-ink">{item.value}</p>
            <p className="mt-1 text-xs text-label">{item.note}</p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-[minmax(0,1fr)_360px] gap-6">
        <div>
          {/* Chart */}
          <section className="rounded-panel border border-line bg-panel p-4">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="font-display text-lg text-ink">How long each decision took</h2>
              <div className="flex gap-3 text-xs text-muted">
                <span><span className="inline-block h-2 w-2 rounded-full bg-blue" /> allow</span>
                <span><span className="inline-block h-2 w-2 rounded-full bg-amber" /> warn</span>
                <span><span className="inline-block h-2 w-2 rounded-full bg-ember" /> hold</span>
              </div>
            </div>
            {decisions.length === 0 ? (
              <Empty title="No decisions yet" message="This bank has no stored decisions in the window." />
            ) : (
              <div ref={containerRef} className="relative" style={{ width: "100%", height: 320 }}>
                <canvas ref={chartRef} width={900} height={320} className="h-full w-full" />
                {plotted
                  .filter((item) => item.decision === "hold")
                  .map((item) => {
                    const minTime = newestTime - windowSeconds * 1000;
                    const maxTime = newestTime;
                    const timeSpan = Math.max(1, maxTime - minTime);
                    const x = ((new Date(item.event_time).getTime() - minTime) / timeSpan) * (900 - 40) + 20;
                    const y = 320 - 20 - ((item.measured_stage_ms as number) / 110) * (320 - 40);
                    return (
                      <button
                        key={item.payment_id}
                        type="button"
                        aria-label={`Explain held payment of ${formatRupees(item.amount_paise)} at ${formatTimeLabel(item.event_time)}`}
                        className="absolute h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-ember bg-ember/80"
                        style={{ left: x, top: y }}
                        onClick={() => setSelectedPayment(item.payment_id)}
                      />
                    );
                  })}
              </div>
            )}
            {notRecorded > 0 ? (
              <p className="mt-2 text-xs text-muted">{notRecorded} not recorded</p>
            ) : null}
            <p className="mt-1 text-xs text-muted">axis: event time (IST) · measured stage time (sum of stages), ms · 0–110 ms</p>
          </section>

          {/* Held list */}
          <section className="mt-6 rounded-panel border border-line bg-panel p-4">
            <h2 className="font-display text-lg text-ink">Held, waiting for a person</h2>
            <div className="mt-3 overflow-hidden rounded-control border border-line">
              <table className="w-full text-sm">
                <thead className="bg-raised text-xs text-muted">
                  <tr>
                    <th className="px-3 py-2 text-left">when</th>
                    <th className="px-3 py-2 text-left">amount</th>
                    <th className="px-3 py-2 text-left">receiver</th>
                    <th className="px-3 py-2 text-left">score</th>
                    <th className="px-3 py-2 text-left">time</th>
                  </tr>
                </thead>
                <tbody>
                  {heldDecisions.map((item) => (
                    <tr
                      key={item.payment_id}
                      className={`cursor-pointer border-t border-line ${selectedPayment === item.payment_id ? "bg-ember/10" : ""}`}
                      onClick={() => setSelectedPayment(item.payment_id)}
                    >
                      <td className="px-3 py-2 text-muted">{formatRelative(item.event_time, newestTime)}</td>
                      <td className="px-3 py-2 text-ink">{formatRupees(item.amount_paise)}</td>
                      <td className="px-3 py-2 text-muted">{item.receiver_vpa ?? "—"}</td>
                      <td className="px-3 py-2 font-mono text-ink">
                        {item.score_raw == null ? "—" : Number(item.score_raw).toFixed(3)}
                      </td>
                      <td className="px-3 py-2 text-muted">
                        {item.measured_stage_ms == null ? "not recorded" : `${Number(item.measured_stage_ms).toFixed(1)} ms`}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <button
              type="button"
              className="mt-3 rounded-control border border-line px-3 py-1 text-sm text-muted"
              onClick={() => {
                const last = heldDecisions[heldDecisions.length - 1];
                if (last !== undefined) {
                  setHeldBefore(last.event_time);
                }
              }}
            >
              Show more
            </button>
          </section>
        </div>

        {/* Right panel */}
        <aside className="space-y-4">
          {detail === null ? (
            <div className="rounded-panel border border-line bg-panel p-4 text-sm text-muted">Select a decision to inspect it.</div>
          ) : (
            <>
              {/* 01 */}
              <section className="rounded-panel border border-line bg-panel p-4">
                <p className="text-xs font-semibold text-label">01 THE ANSWER</p>
                <p className={`mt-2 font-display text-2xl ${VERDICT_COLOUR[displayDetail!.decision ?? ""] ?? "text-ink"}`}>
                  {displayDetail!.decision?.toUpperCase() ?? "—"}
                </p>
                <p className="mt-1 font-mono text-sm text-ink">{formatRupees(displayDetail!.amount_paise ?? 0)}</p>
                <p className="mt-1 font-mono text-xs text-muted">{displayDetail!.payment_id ?? "—"}</p>
                <p className="mt-2 text-sm text-muted">
                  {verdictSentence(displayDetail!.decision ?? "unscored", displayDetail!.decision_path, displayDetail!.fallback_reason)}
                </p>
                {isWhatIf ? (
                  <div className="mt-3 rounded-control border border-amber bg-amber/10 p-2 text-xs text-amber">
                    WHAT-IF PREVIEW · the real decision is unchanged, nothing was saved
                    <button
                      type="button"
                      className="ml-2 underline"
                      onClick={() => {
                        setWhatIfResult(null);
                        setActiveSwitches(new Set());
                      }}
                    >
                      Back to the real decision
                    </button>
                  </div>
                ) : null}
              </section>

              {/* 02 */}
              <section className="rounded-panel border border-line bg-panel p-4">
                <p className="text-xs font-semibold text-label">02 RISK SCORE</p>
                {(() => {
                  const rawScore = (displayDetail as { score_raw?: number | null }).score_raw ?? null;
                  return rawScore === null ? (
                    <p className="mt-2 text-sm text-muted">no model score (rules path / unscored)</p>
                  ) : (
                    <>
                      <div className="relative mt-3 h-3 rounded-full bg-raised">
                        {thresholds !== undefined ? (
                          <>
                            <span
                              className="absolute top-0 h-3 w-0.5 bg-amber"
                              style={{ left: `${logScalePosition(thresholds.warn, 0.001, 1) * 100}%` }}
                              title={String(thresholds.warn)}
                            />
                            <span
                              className="absolute top-0 h-3 w-0.5 bg-ember"
                              style={{ left: `${logScalePosition(thresholds.hold, 0.001, 1) * 100}%` }}
                              title={String(thresholds.hold)}
                            />
                          </>
                        ) : null}
                        <span
                          className="absolute top-1/2 h-4 w-4 -translate-y-1/2 rounded-full bg-ink"
                          style={{ left: `${logScalePosition(rawScore, 0.001, 1) * 100}%` }}
                        />
                      </div>
                    <div className="mt-2 flex justify-between text-xs text-muted">
                      <span>0.001</span>
                      {thresholds !== undefined ? (
                        <span>
                          warn {thresholds.warn} · hold {thresholds.hold}
                        </span>
                      ) : null}
                      <span>1</span>
                    </div>
                    <p className="mt-2 text-sm text-ink">
                      calibrated probability{" "}
                      {displayDetail!.score_calibrated == null
                        ? "—"
                        : `${(displayDetail!.score_calibrated * 100).toFixed(1)}%`}
                    </p>
                  </>
                  );
                })()}
              </section>

              {/* 03 */}
              <section className="rounded-panel border border-line bg-panel p-4">
                <p className="text-xs font-semibold text-label">03 WHAT MOVED THE SCORE</p>
                {detail.decision_path === "model" ? (
                  explainLoading ? (
                    <p className="mt-2 text-sm text-muted">Loading explanation…</p>
                  ) : explain === null ? (
                    <p className="mt-2 text-sm text-muted">explanation unavailable</p>
                  ) : explain.available ? (
                    <>
                      <p className="mt-2 text-xs text-muted">{explain.label}</p>
                      <div className="mt-3 space-y-2">
                        {sortContributionsByMagnitude(explain.contributions ?? []).slice(0, 6).map((contribution) => (
                          <div key={contribution.feature} className="text-xs">
                            <div className="flex justify-between">
                              <span className="text-ink">{contribution.feature}</span>
                              <span className="font-mono text-muted">
                                {String(contribution.value ?? "—")} · {contribution.contribution}
                              </span>
                            </div>
                            <div className="mt-1 h-2 rounded-full bg-raised">
                              <div
                                className={`h-2 rounded-full ${contribution.contribution >= 0 ? "bg-ember" : "bg-blue"}`}
                                style={{
                                  width: `${Math.min(100, Math.abs(contribution.contribution) * 100)}%`,
                                  marginLeft: contribution.contribution >= 0 ? "50%" : undefined,
                                }}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                      <p className="mt-2 text-xs text-muted">
                        check: |recomputed − stored| = {explain.abs_diff?.toFixed(6) ?? "—"}
                      </p>
                    </>
                  ) : (
                    <p className="mt-2 text-sm text-muted">
                      explanation unavailable: {explain.reason}
                      {explain.recomputed !== null && explain.recomputed !== undefined ? ` (recomputed ${explain.recomputed.toFixed(6)}, stored ${explain.stored?.toFixed(6)})` : ""}
                    </p>
                  )
                ) : detail.decision_path === "rules" ? (
                  <div className="mt-2">
                    <p className="text-xs text-muted">reason codes at decision time (rules path)</p>
                    <ul className="mt-1 space-y-1 text-sm text-ink">
                      {(detail.reason_codes ?? []).map((code) => (
                        <li key={code}>{code}</li>
                      ))}
                    </ul>
                  </div>
                ) : (
                  <p className="mt-2 text-sm text-muted">none</p>
                )}
                {model !== null && model.explanations?.enabled === false && detail.decision_path === "model" ? (
                  <p className="mt-2 text-xs text-muted">Explanations disabled: {model.explanations.reason}</p>
                ) : null}
              </section>

              {/* 04 */}
              <section className="rounded-panel border border-line bg-panel p-4">
                <p className="text-xs font-semibold text-label">04 WHERE THE TIME WENT</p>
                {detail.measured_stage_ms === null || detail.measured_stage_ms === undefined ? (
                  <p className="mt-2 text-sm text-muted">not recorded</p>
                ) : (
                  <>
                    <div className="mt-3 flex h-3 w-full overflow-hidden rounded-full bg-raised">
                      {(detail.stage_times ?? []).map((stage) => {
                        const total = detail.measured_stage_ms as number;
                        const width = total > 0 ? (stage.ms / total) * 100 : 0;
                        const isWaiting = stage.group === "waiting_on_others";
                        return (
                          <div
                            key={stage.name}
                            title={`${stage.name}: ${stage.ms} ms`}
                            style={{ width: `${width}%` }}
                            className={isWaiting ? "h-3 bg-muted/40" : "h-3 bg-ember"}
                          />
                        );
                      })}
                    </div>
                    <ul className="mt-3 space-y-1 text-xs text-muted">
                      {(detail.stage_times ?? []).map((stage) => (
                        <li key={stage.name} className="flex justify-between">
                          <span>{stage.name}</span>
                          <span className="font-mono">{Number(stage.ms ?? 0).toFixed(1)} ms</span>
                        </li>
                      ))}
                    </ul>
                    <p className="mt-2 text-sm text-ink">
                      {detail.measured_stage_ms == null ? "not recorded" : `${Number(detail.measured_stage_ms).toFixed(1)} / 100 ms`}
                    </p>
                  </>
                )}
              </section>

              {/* 05 */}
              <section className="rounded-panel border border-line bg-panel p-4">
                <p className="text-xs font-semibold text-label">05 WHAT IF</p>
                {rateLimitMessage !== null ? (
                  <p className="mt-2 text-sm text-muted">{rateLimitMessage}</p>
                ) : null}
                <div className="mt-3 space-y-2">
                  {(detail.switches ?? []).map((item) => (
                    <label key={item.feature} className="flex items-center gap-2 text-sm text-ink">
                      <input
                        type="checkbox"
                        checked={activeSwitches.has(item.feature)}
                        onChange={() => void toggleSwitch(item.feature)}
                      />
                      <span>{item.label}</span>
                      <span className="text-xs text-muted">{item.change}</span>
                    </label>
                  ))}
                  {detail.decision_path === "model" ? (
                    <label className="flex items-center gap-2 text-sm text-ink">
                      <input
                        type="checkbox"
                        checked={activeSwitches.has("model_server_down")}
                        onChange={() => void toggleSwitch("model_server_down")}
                      />
                      <span>Model server is down</span>
                    </label>
                  ) : null}
                </div>
              </section>
            </>
          )}
        </aside>
      </div>

      <div data-testid="ready-count" className="hidden">{decisions.length}</div>
    </article>
  );
}