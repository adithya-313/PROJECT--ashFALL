// File: ui/src/pages/LivePage.tsx
// Purpose: The live decisions screen. It wires bank/window state, overview, decisions, model, streaming, held
// pagination, selection, detail and explanation data into the focused components under ui/src/live/.

import { useCallback, useEffect, useMemo, useState } from "react";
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
import { mergeStreamedDecisions } from "@/lib/live";
import { DecisionChart } from "@/live/DecisionChart";
import { HeldList } from "@/live/HeldList";
import { Readouts } from "@/live/Readouts";
import { XrayPanel } from "@/live/XrayPanel";
import type { LiveDecision, LiveModel, LiveOverview } from "@/live/types";

type Overview = LiveOverview;

const ENGINE_BASE = "/api/engine";

function windowLabel(value: number): string {
  if (value === 30) {
    return "30 s";
  }
  if (value === 300) {
    return "5 min";
  }
  return "30 min";
}

function selectDisplayedDetail(
  detail: DecisionDetailResponse | null,
  whatIfResult: WhatIfResponse | null,
): DecisionDetailResponse | null {
  if (detail === null) {
    return null;
  }
  if (whatIfResult === null) {
    return detail;
  }
  return { ...detail, ...whatIfResult.replayed } as DecisionDetailResponse;
}

export function LivePage() {
  const { bank, banks } = useBank();
  const [searchParams, setSearchParams] = useSearchParams();
  const paymentFromUrl = searchParams.get("payment");

  const [windowSeconds, setWindowSeconds] = useState(30);
  const [overview, setOverview] = useState<Overview | null>(null);
  const [decisions, setDecisions] = useState<LiveDecision[]>([]);
  const [model, setModel] = useState<LiveModel | null>(null);
  const [selectedPayment, setSelectedPayment] = useState<string | null>(paymentFromUrl);
  const [detail, setDetail] = useState<DecisionDetailResponse | null>(null);
  const [explain, setExplain] = useState<ExplainResponse | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [heldDecisions, setHeldDecisions] = useState<LiveDecision[]>([]);
  const [heldBefore, setHeldBefore] = useState<string | null>(null);
  const [dataLoading, setDataLoading] = useState(true);
  const [dataError, setDataError] = useState(false);
  const [whatIfResult, setWhatIfResult] = useState<WhatIfResponse | null>(null);
  const [activeSwitches, setActiveSwitches] = useState<Set<string>>(new Set());
  const [rateLimitMessage, setRateLimitMessage] = useState<string | null>(null);

  const restoreRealDecision = useCallback(() => {
    setWhatIfResult(null);
    setActiveSwitches(new Set());
    setRateLimitMessage(null);
  }, []);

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
        setDecisions((decisionsData.decisions ?? []) as unknown as LiveDecision[]);
        setModel(modelData as unknown as LiveModel);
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

  useEffect(() => {
    const source = new EventSource(`${ENGINE_BASE}/v1/console/${encodeURIComponent(bank)}/stream`);
    source.addEventListener("decision", (event) => {
      try {
        const item = JSON.parse((event as MessageEvent).data) as LiveDecision;
        setDecisions((previous) => mergeStreamedDecisions(previous, item));
        if (item.decision === "hold") {
          setHeldDecisions((previous) => mergeStreamedDecisions(previous, item));
        }
      } catch {
        // Ignore malformed events.
      }
    });
    return () => source.close();
  }, [bank]);

  useEffect(() => {
    const controller = new AbortController();
    fetchDecisions(bank, { decision: "hold", limit: 4, before: heldBefore ?? undefined }, controller.signal)
      .then((data) => {
        const incoming = (data.decisions ?? []) as unknown as LiveDecision[];
        setHeldDecisions((previous) => (heldBefore === null ? incoming : [...previous, ...incoming]));
      })
      .catch(() => {
        if (heldBefore === null) {
          setHeldDecisions([]);
        }
      });
    return () => controller.abort();
  }, [bank, heldBefore]);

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

  useEffect(() => {
    setWhatIfResult(null);
    setActiveSwitches(new Set());
    setRateLimitMessage(null);
  }, [selectedPayment]);

  useEffect(() => {
    if (!whatIfResult) {
      return;
    }
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        restoreRealDecision();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [whatIfResult, restoreRealDecision]);

  const newestTime = useMemo(() => {
    if (decisions.length === 0) {
      return Date.now();
    }
    return Math.max(...decisions.map((item) => new Date(item.event_time).getTime()));
  }, [decisions]);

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
      if (error instanceof ApiError) {
        if (error.status === 429) {
          setRateLimitMessage(`Rate limited. Try again in ${error.retryAfter ?? 60} seconds.`);
        } else {
          setRateLimitMessage(error.message);
        }
      } else {
        setRateLimitMessage(error instanceof Error ? error.message : "What-if replay is unavailable right now.");
      }
    }
  }

  useEffect(() => {
    if (detail === null || detail.decision_path !== "model") {
      return;
    }
    if (searchParams.get("whatif") !== "model_down") {
      return;
    }
    if (activeSwitches.has("model_server_down")) {
      return;
    }
    void toggleSwitch("model_server_down");
  }, [detail, searchParams, activeSwitches, toggleSwitch]);

  const thresholds = model?.thresholds;
  const displayDetail = selectDisplayedDetail(detail, whatIfResult);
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
            className={`rounded-control border px-3 py-1 text-sm ${windowSeconds === value ? "border-ember bg-ember/10 text-ink" : "border-line text-muted"}`}
            onClick={() => setWindowSeconds(value)}
          >
            {windowLabel(value)}
          </button>
        ))}
      </div>

      <Readouts overview={overview} windowSeconds={windowSeconds} />

      <div className="grid grid-cols-[minmax(0,1fr)_360px] gap-6">
        <div>
          <DecisionChart
            decisions={decisions}
            overview={overview}
            windowSeconds={windowSeconds}
            newestTime={newestTime}
            onSelectPayment={setSelectedPayment}
          />
          <HeldList
            heldDecisions={heldDecisions}
            newestTime={newestTime}
            selectedPayment={selectedPayment}
            onSelectPayment={setSelectedPayment}
            onShowMore={() => {
              const last = heldDecisions[heldDecisions.length - 1];
              if (last !== undefined) {
                setHeldBefore(last.event_time);
              }
            }}
          />
        </div>

        {detail === null ? (
          <div className="rounded-panel border border-line bg-panel p-4 text-sm text-muted">Select a decision to inspect it.</div>
        ) : (
          <XrayPanel
            detail={detail}
            displayDetail={displayDetail as DecisionDetailResponse}
            isWhatIf={isWhatIf}
            model={model}
            explain={explain}
            explainLoading={explainLoading}
            thresholds={thresholds}
            activeSwitches={activeSwitches}
            rateLimitMessage={rateLimitMessage}
            onRestore={restoreRealDecision}
            onToggle={(feature) => void toggleSwitch(feature)}
          />
        )}
      </div>

      <div data-testid="ready-count" className="hidden">
        {decisions.length}
      </div>
    </article>
  );
}
