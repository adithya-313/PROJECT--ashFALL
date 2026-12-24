// File: ui/src/live/DecisionCard.tsx
// Purpose: The side card of one selected payment. It reads GET /decisions/{payment}, POST /explain for a model
// decision and POST /what-if for the switches, and shows the verdict, amount, accounts, score bar, a one-line
// reason, a link to the Investigate screen of the payment and the Why, Timing, What if and Raw tabs.

import { useEffect, useState } from "react";

import { Link } from "react-router";

import { fetchDecision, postExplain } from "@/api/engine/client";
import type { DecisionDetailResponse, ExplainResponse } from "@/api/engine/client";
import { ApiError } from "@/api/http";
import { SideCard } from "@/components/ui/SideCard";
import { clockIst, MODEL_DOWN_SWITCH } from "@/lib/liveview";

import { formatAmount, reasonSentence } from "./format";
import { ReasonsSection } from "./ReasonsSection";
import { ScoreSection } from "./ScoreSection";
import { StatusIcon, statusColour, statusWord } from "./StatusShape";
import { TimeSection } from "./TimeSection";
import type { LiveModel } from "./types";
import { useReplay } from "./useReplay";
import { WhatIfSection } from "./WhatIfSection";

const TABS = [
  { id: "why", label: "Why" },
  { id: "timing", label: "Timing" },
  { id: "whatif", label: "What if" },
  { id: "raw", label: "Raw" },
];

interface DecisionCardProps {
  readonly bank: string;
  readonly paymentId: string;
  readonly model: LiveModel | null;
  /** True when the URL asked for the model-server-down replay. */
  readonly startModelDown: boolean;
  readonly onClose: () => void;
  /** Called when the API says this bank has no such payment. */
  readonly onMissing: () => void;
}

/** The card for one payment. The caller remounts it (by key) for another payment. */
export function DecisionCard({ bank, paymentId, model, startModelDown, onClose, onMissing }: DecisionCardProps) {
  const [detail, setDetail] = useState<DecisionDetailResponse | null>(null);
  const [detailFailed, setDetailFailed] = useState(false);
  const [explain, setExplain] = useState<ExplainResponse | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [tab, setTab] = useState("why");
  const { switches, replay, message, toggle, setSwitches, restore } = useReplay(bank, paymentId);

  useEffect(() => {
    const controller = new AbortController();
    fetchDecision(bank, paymentId, controller.signal)
      .then((data) => {
        setDetail(data);
        if (startModelDown && data.decision_path === "model") {
          setSwitches(new Set([MODEL_DOWN_SWITCH]));
        }
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        if (error instanceof ApiError && error.status === 404) {
          onMissing();
        } else {
          setDetailFailed(true);
        }
      });
    return () => controller.abort();
    // onMissing and startModelDown are read once, when the payment is opened.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bank, paymentId]);

  useEffect(() => {
    if (detail === null || detail.decision_path !== "model") {
      return;
    }
    const controller = new AbortController();
    setExplainLoading(true);
    postExplain(bank, detail.payment_id, controller.signal)
      .then((data) => setExplain(data))
      .catch(() => {
        if (!controller.signal.aborted) {
          setExplain(null);
        }
      })
      .finally(() => setExplainLoading(false));
    return () => controller.abort();
  }, [bank, detail]);

  // While a preview is showing, Escape goes back to the real decision instead of closing the card. Listening in
  // the capture phase marks the key as used before the card sees it.
  useEffect(() => {
    if (replay === null) {
      return;
    }
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape") {
        event.preventDefault();
        restore();
      }
    }
    window.addEventListener("keydown", handleKeyDown, true);
    return () => window.removeEventListener("keydown", handleKeyDown, true);
  }, [replay, restore]);

  if (detail === null) {
    return (
      <aside className="glass h-fit rounded-sheet p-4 text-sm text-muted">
        {detailFailed ? "This decision is unavailable." : "Opening the decision…"}
        <button type="button" className="ctl ml-3" onClick={onClose}>
          Close
        </button>
      </aside>
    );
  }

  const shown = replay === null ? detail : ({ ...detail, ...replay.replayed } as DecisionDetailResponse);
  const decision = shown.decision ?? "unscored";
  const reason = reasonSentence(shown);
  const verdict = (
    <span className={`flex items-center gap-2 ${statusColour(shown.decision)}`}>
      <StatusIcon decision={decision} className="h-5 w-5" />
      <span data-testid="verdict-word">{statusWord(shown.decision)}</span>
    </span>
  );

  return (
    <SideCard
      label="Decision explained"
      header={
        <>
          <div className="font-display text-3xl font-semibold">{verdict}</div>
          <p className="font-mono text-xl text-ink" data-testid="amount">
            {formatAmount(shown.amount_paise)}
          </p>
          <p className="mt-1 break-words text-small text-muted">To {detail.receiver_vpa ?? "—"}</p>
          <p className="text-small text-muted">
            From{" "}
            <Link className="underline" to={`/engine/accounts/${encodeURIComponent(detail.sender_account_id ?? "")}?bank=${bank}`}>
              {detail.sender_account_id ?? "—"}
            </Link>{" "}
            at {clockIst(detail.event_time)} IST
          </p>
          <p className="font-mono text-small text-label" data-testid="payment-id">
            {detail.payment_id ?? "—"}
          </p>
        </>
      }
      compactHeader={
        <span className={statusColour(shown.decision)}>
          {statusWord(shown.decision)} · {formatAmount(shown.amount_paise)}
        </span>
      }
      summary={
        <>
          <ScoreSection detail={shown} thresholds={model?.thresholds} />
          <p className="mt-2 text-sm text-ink">{reason}</p>
          {replay === null ? null : (
            <div className="mt-2 rounded-control border border-dashed border-ink/45 bg-ink/5 p-2 text-small" data-testid="whatif-banner">
              WHAT-IF PREVIEW · the real decision is unchanged, nothing was saved
              <button type="button" className="ctl mt-1" onClick={restore}>
                Back to the real decision
              </button>
            </div>
          )}
          <Link className="btn mt-3 w-full" to={`/engine/payments/${encodeURIComponent(paymentId)}?bank=${bank}`}>
            Investigate
          </Link>
        </>
      }
      tabs={TABS}
      activeTab={tab}
      onTabChange={setTab}
      onClose={onClose}
    >
      {tab === "why" ? (
        <ReasonsSection detail={detail} model={model} explain={explain} explainLoading={explainLoading} />
      ) : null}
      {tab === "timing" ? <TimeSection detail={detail} /> : null}
      {tab === "whatif" ? (
        <WhatIfSection detail={detail} activeSwitches={switches} message={message} onToggle={toggle} />
      ) : null}
      {tab === "raw" ? (
        <pre className="whitespace-pre-wrap break-words font-mono text-small text-muted">
          {JSON.stringify(detail, null, 2)}
        </pre>
      ) : null}
    </SideCard>
  );
}
