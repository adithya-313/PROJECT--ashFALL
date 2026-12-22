// File: ui/src/pages/LivePage.tsx
// Purpose: The live decisions screen: readouts (/overview), the time chart or money map (/decisions and the stream),
// the 30-minute strip (/decision-counts), the held table and the side card of the selected payment. The data is
// loaded by live/useLiveData.ts; if a read fails the page shows "unavailable" and no old numbers.

import { useState } from "react";

import { useSearchParams } from "react-router";

import { PageHeading } from "@/components/PageHeading";
import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { clockIst } from "@/lib/liveview";
import type { View } from "@/lib/liveview";
import { DecisionCard } from "@/live/DecisionCard";
import { DecisionChart } from "@/live/DecisionChart";
import { DecisionTable } from "@/live/DecisionTable";
import { MoneyMap } from "@/live/MoneyMap";
import { Readouts } from "@/live/Readouts";
import { TimeStrip } from "@/live/TimeStrip";
import { useLiveData } from "@/live/useLiveData";

const WINDOWS = [
  { seconds: 30, label: "30 s" },
  { seconds: 300, label: "5 min" },
  { seconds: 1800, label: "30 min" },
];

const STREAM_WORD = { streaming: "Streaming", paused: "Paused", unavailable: "Unavailable" };

const DESCRIPTION = "The bank's newest decisions as they arrive.";

/** The Live decisions page. */
export function LivePage() {
  const { bank, banks } = useBank();
  if (banks.kind !== "ready") {
    return (
      <article>
        <PageHeading title="Live decisions" description={DESCRIPTION} />
        {banks.kind === "loading" ? <Loading label="decisions" /> : <Unavailable />}
      </article>
    );
  }
  // Keyed by bank, so nothing read for one bank can stay on screen for another.
  return <LiveScreen key={bank} bank={bank} />;
}

/** The screen for one bank. */
function LiveScreen({ bank }: { readonly bank: string }) {
  const [searchParams, setSearchParams] = useSearchParams();
  const [windowSeconds, setWindowSeconds] = useState(30);
  const [view, setView] = useState<View>({ spanMs: 30_000, endMs: null });
  const [chart, setChart] = useState<"time" | "map">("time");
  const [paused, setPaused] = useState(false);
  const [picked, setPicked] = useState<string | null>(searchParams.get("payment"));
  const [closed, setClosed] = useState(false);
  const data = useLiveData(bank, windowSeconds, paused);

  function select(paymentId: string | null): void {
    setPicked(paymentId);
    setClosed(paymentId === null);
    const next = new URLSearchParams(searchParams);
    if (paymentId === null) {
      next.delete("payment");
    } else {
      next.set("payment", paymentId);
    }
    setSearchParams(next, { replace: true });
  }

  // Until the reader picks or closes, the newest held payment is open, or else the newest one. Once chosen it is
  // remembered, so a newer arrival does not swap the card under the reader.
  const fallback = data.held[0]?.payment_id ?? data.decisions.find((item) => item.decision === "hold")?.payment_id;
  const automatic = fallback ?? data.decisions[0]?.payment_id;
  if (!closed && picked === null && automatic !== undefined && !data.loading) {
    setPicked(automatic);
  }

  const heading = <PageHeading title="Live decisions" description={DESCRIPTION} />;
  if (data.failed) {
    return (
      <article>
        {heading}
        <Unavailable />
      </article>
    );
  }
  if (data.loading || data.numbers === null) {
    return (
      <article>
        {heading}
        <Loading label="decisions" />
      </article>
    );
  }
  if (data.decisions.length === 0) {
    return (
      <article>
        {heading}
        <Empty title="No decisions yet" message="This bank has no stored decisions in the window." />
      </article>
    );
  }

  const times = data.decisions.map((item) => new Date(item.event_time).getTime()).filter((time) => !Number.isNaN(time));
  const newestMs = times.length === 0 ? 0 : Math.max(...times);
  const endMs = view.endMs ?? newestMs;
  const startMs = endMs - view.spanMs;
  const inView = data.decisions.filter((item) => {
    const time = new Date(item.event_time).getTime();
    return time >= startMs && time <= endMs;
  });
  const oldestMs = times.length === 0 ? 0 : Math.min(...times);

  return (
    <article className={picked === null ? "" : "grid items-start gap-5 min-[1081px]:grid-cols-[minmax(0,1fr)_400px]"}>
      <div className="min-w-0">
        <div className="mb-4 flex flex-wrap items-center gap-4">
          <h1 className="font-display text-title font-semibold tracking-tight">Live decisions</h1>
          <p className="flex items-center gap-2 text-sm text-muted" role="status">
            <span
              aria-hidden="true"
              className={`h-2 w-2 ${data.stream === "streaming" ? "rounded-full bg-ink" : "border border-ink"}`}
            />
            {STREAM_WORD[data.stream]}
          </p>
          <div className="seg ml-auto" role="group" aria-label="Time window">
            {WINDOWS.map((item) => (
              <button
                key={item.seconds}
                type="button"
                className="seg-item"
                aria-pressed={windowSeconds === item.seconds && view.spanMs === item.seconds * 1000}
                onClick={() => {
                  setWindowSeconds(item.seconds);
                  setView({ spanMs: item.seconds * 1000, endMs: null });
                }}
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>

        <Readouts overview={data.numbers.overview} />

        <section className="box overflow-hidden">
          <div className="flex flex-wrap items-center gap-3 px-4 py-2">
            <h2 className="font-display text-section text-ink">
              {chart === "time" ? "How long each decision took" : "Who is paying whom"}
            </h2>
            <p className="text-small text-muted">
              {clockIst(startMs)} to {view.endMs === null ? "now" : clockIst(endMs)} IST
            </p>
            <div className="seg ml-auto" role="group" aria-label="Chart type">
              <button type="button" className="seg-item" aria-pressed={chart === "time"} onClick={() => setChart("time")}>
                Time
              </button>
              <button type="button" className="seg-item" aria-pressed={chart === "map"} onClick={() => setChart("map")}>
                Money map
              </button>
            </div>
            <button
              type="button"
              className="ctl"
              onClick={() => {
                // A paused chart keeps the stretch it was showing.
                setView({ spanMs: view.spanMs, endMs: paused ? null : newestMs });
                setPaused(!paused);
              }}
            >
              {paused ? "Resume" : "Pause"}
            </button>
          </div>
          {chart === "time" ? (
            <DecisionChart
              decisions={data.decisions}
              overview={data.numbers.overview}
              startMs={startMs}
              endMs={endMs}
              selectedPayment={picked}
              onSelectPayment={select}
            />
          ) : (
            <MoneyMap decisions={inView} onSelectPayment={select} />
          )}
          {startMs < oldestMs && data.decisions.length >= 500 ? (
            <p className="px-4 text-small text-label">The chart holds the newest {data.decisions.length} decisions.</p>
          ) : null}
          <TimeStrip counts={data.numbers.counts} view={view} newestMs={newestMs} onViewChange={setView} />
        </section>

        <DecisionTable
          held={data.held}
          all={data.decisions}
          selectedPayment={picked}
          onSelectPayment={select}
          onMoreHeld={data.showMoreHeld}
          moreError={data.moreError}
        />
      </div>

      {picked === null ? null : (
        <DecisionCard
          key={picked}
          bank={bank}
          paymentId={picked}
          model={data.model}
          startModelDown={searchParams.get("whatif") === "model_down"}
          onClose={() => select(null)}
          onMissing={() => setPicked(null)}
        />
      )}

      <div data-testid="ready-count" className="hidden">
        {data.decisions.length}
      </div>
    </article>
  );
}
