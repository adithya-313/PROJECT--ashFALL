// File: ui/src/pages/InvestigatePage.tsx
// Purpose: One payment in full: who paid whom, the decision, every fact behind the score, what would change it and
// where the time went. It reads the payment (GET /decisions/{id}), the sender's account, the newest decisions (for
// others who paid the same receiver) and the model's lines. The API does not say which account a receiver name
// belongs to, so the receiver's other payments are only those among the newest decisions, and the page says so.

import { Link, useLocation, useParams } from "react-router";

import { fetchAccount, fetchDecision, fetchDecisions, fetchModel } from "@/api/engine/client";
import type { AccountResponse, DecisionDetailResponse, DecisionListResponse } from "@/api/engine/client";
import { orMissing } from "@/api/http";
import { FactLine } from "@/components/Facts";
import { MoneyFlow } from "@/components/MoneyFlow";
import type { FlowPayment } from "@/components/MoneyFlow";
import { Empty } from "@/components/states/Empty";
import { Loading } from "@/components/states/Loading";
import { Unavailable } from "@/components/states/Unavailable";
import { useBank } from "@/context/BankContext";
import { useEndpoint } from "@/hooks/useEndpoint";
import { ExplainBox } from "@/investigate/ExplainBox";
import { paymentsToDraw } from "@/lib/cases";
import { formatIstDate, formatIstDateTime } from "@/lib/format";
import { formatAmount, formatCalibratedScore, reasonSentence } from "@/live/format";
import { ScoreSection } from "@/live/ScoreSection";
import { StatusChip, StatusIcon, statusColour, statusWord } from "@/live/StatusShape";
import { TimeSection } from "@/live/TimeSection";
import type { LiveModel } from "@/live/types";
import { useReplay } from "@/live/useReplay";
import { WhatIfSection } from "@/live/WhatIfSection";

/** The most payments drawn on one side of the picture. */
const DRAWN = 5;
/** How many of the bank's newest decisions are searched for the same receiver; the API gives no more. */
const SEARCHED = 500;

type ListedPayment = DecisionListResponse["decisions"][number];

interface Loaded {
  /** Null when the bank has no such payment. */
  readonly detail: DecisionDetailResponse | null;
  readonly account: AccountResponse | null;
  readonly sameReceiver: readonly ListedPayment[];
  readonly model: LiveModel | null;
}

async function load(bank: string, paymentId: string, signal: AbortSignal): Promise<Loaded> {
  const detail = await orMissing(fetchDecision(bank, paymentId, signal));
  if (detail === null) {
    return { detail: null, account: null, sameReceiver: [], model: null };
  }
  const [account, newest, model] = await Promise.all([
    orMissing(fetchAccount(bank, detail.sender_account_id, signal)),
    fetchDecisions(bank, { limit: SEARCHED }, signal),
    // Only the Warn and Hold lines on the score bar need the model endpoint; without it the bar is drawn without them.
    fetchModel(signal).catch(() => null),
  ]);
  const sameReceiver = newest.decisions.filter(
    (item) => detail.receiver_vpa !== null && item.receiver_vpa === detail.receiver_vpa && item.payment_id !== paymentId,
  );
  return { detail, account, sameReceiver, model: model as unknown as LiveModel | null };
}

/** The Investigate screen. */
export function InvestigatePage() {
  const { paymentId } = useParams<{ paymentId: string }>();
  const { bank, banks } = useBank();
  const payment = paymentId ?? "";
  // Until the bank list has loaded, "bank" is only the default. Asking it for another bank's row would answer 404.
  if (banks.kind === "loading") {
    return <Loading label="the payment" />;
  }
  // Keyed, so switches flipped for one payment never carry to another.
  return <Investigate key={`${bank}:${payment}`} bank={bank} paymentId={payment} />;
}

function Investigate({ bank, paymentId }: { readonly bank: string; readonly paymentId: string }) {
  const state = useEndpoint<Loaded>({
    key: `payment:${bank}:${paymentId}`,
    load: (signal) => load(bank, paymentId, signal),
    isEmpty: (data) => data.detail === null,
  });
  if (state.kind === "ready" && state.data.detail !== null) {
    return <Payment bank={bank} detail={state.data.detail} loaded={state.data} />;
  }
  return (
    <article>
      <h1 className="mb-4 font-display text-2xl font-semibold text-ink">Investigate</h1>
      {state.kind === "loading" ? <Loading label="the payment" /> : null}
      {state.kind === "empty" ? (
        <Empty title="No such payment" message="This bank has no decision for the payment in the URL." />
      ) : null}
      {state.kind === "unavailable" ? <Unavailable /> : null}
    </article>
  );
}

function Payment({ bank, detail, loaded }: { readonly bank: string; readonly detail: DecisionDetailResponse; readonly loaded: Loaded }) {
  const location = useLocation();
  const cameFrom = (location.state as { from?: string } | null)?.from ?? null;
  const { switches, replay, message, toggle, restore } = useReplay(bank, detail.payment_id);
  const shown = replay === null ? detail : ({ ...detail, ...replay.replayed } as DecisionDetailResponse);
  const receiver = detail.receiver_vpa ?? "unknown receiver";
  const senderPath = `/engine/accounts/${encodeURIComponent(detail.sender_account_id)}?bank=${bank}`;

  function toFlow(item: ListedPayment): FlowPayment {
    const when = `${statusWord(item.decision)}, ${formatIstDate(item.event_time)}`;
    return {
      id: item.payment_id,
      decision: item.decision,
      title: formatAmount(item.amount_paise),
      note: item.payment_id === cameFrom ? "You came from here" : when,
      to: `/engine/payments/${encodeURIComponent(item.payment_id)}?bank=${bank}`,
    };
  }

  // The account answer lists every payment sent, but amounts only for its newest 20, so those are drawn.
  const alsoSent = (loaded.account?.recent_payments ?? []).filter(
    (item) => item.sender_account_id === detail.sender_account_id && item.payment_id !== detail.payment_id,
  );
  const sentDrawn = paymentsToDraw(alsoSent, DRAWN);
  const sentElsewhere = (loaded.account?.sent ?? []).filter((item) => item.payment_id !== detail.payment_id).length;
  const receiverDrawn = paymentsToDraw(loaded.sameReceiver, DRAWN);

  return (
    <article>
      <nav aria-label="Trail" className="mb-3 text-sm text-muted">
        <Link className="hover:text-ink" to={`/engine/live?bank=${bank}`}>
          Live decisions
        </Link>
        <span className="mx-2">/</span>
        <span className="text-ink">
          {statusWord(detail.decision)} {formatAmount(detail.amount_paise)}
        </span>
      </nav>
      <h1 className="mb-5 flex flex-wrap items-center gap-x-4 font-display text-title font-semibold">
        <span className={`flex items-center gap-3 ${statusColour(detail.decision)}`} data-testid="verdict-word">
          <StatusIcon decision={detail.decision} className="h-7 w-7" />
          {statusWord(detail.decision)}
        </span>
        <span className="font-mono text-[0.88em] text-ink" data-testid="amount">
          {formatAmount(detail.amount_paise)}
        </span>
      </h1>

      <div className="grid items-stretch gap-5 min-[1081px]:grid-cols-[minmax(0,1fr)_400px]">
        <section className="box min-w-0 overflow-hidden">
          <h2 className="break-words border-b border-line px-5 py-3.5 font-display text-section text-ink">
            <span className="font-mono">{detail.sender_account_id}</span> paid {formatAmount(detail.amount_paise)} to {receiver}
          </h2>
          <MoneyFlow
            label={`${detail.sender_account_id} paid ${receiver}`}
            left={{
              heading: "Also sent by this sender",
              direction: "out",
              payments: sentDrawn.map(toFlow),
              folded: sentElsewhere > sentDrawn.length ? { count: sentElsewhere - sentDrawn.length, to: senderPath } : null,
              none: "Nothing else sent",
            }}
            chain={[
              { title: detail.sender_account_id, note: "sender, open account", decision: null, to: senderPath },
              {
                title: formatAmount(detail.amount_paise),
                note: `${statusWord(detail.decision)}, ${formatIstDate(detail.event_time)}`,
                decision: detail.decision,
                to: null,
              },
              { title: receiver, note: "receiver", decision: null, to: null },
            ]}
            right={{
              heading: "Also paid the receiver",
              direction: "in",
              payments: receiverDrawn.map(toFlow),
              folded: null,
              none: "None among the newest",
            }}
          />
          <p className="px-5 pb-4 text-small text-muted">
            Arrows show which way the money went. Open a payment to move to it. The receiver&apos;s side searches the
            bank&apos;s newest {SEARCHED} decisions
            {loaded.sameReceiver.length > receiverDrawn.length
              ? ` and draws ${receiverDrawn.length} of the ${loaded.sameReceiver.length} it found.`
              : "."}
          </p>
        </section>

        <section className="box p-5">
          <h2 className="mb-3 font-display text-section text-ink">The decision</h2>
          <ScoreSection detail={detail} thresholds={loaded.model?.thresholds} />
          <p className="mt-3 text-sm text-ink">{reasonSentence(detail)}</p>
          <dl className="mt-3 border-t border-line pt-2">
            <FactLine label="Payment">{detail.payment_id}</FactLine>
            <FactLine label="Time">{formatIstDateTime(detail.event_time)}</FactLine>
            <FactLine label="Decided by">{detail.decision_path ?? "not recorded"}</FactLine>
            {detail.fallback_reason == null ? null : <FactLine label="Fallback">{detail.fallback_reason}</FactLine>}
            {(detail.reason_codes ?? []).length === 0 ? null : (
              <FactLine label="Reason codes">{(detail.reason_codes ?? []).join(", ")}</FactLine>
            )}
          </dl>
          <Link className="ctl mt-3 w-full" to={senderPath}>
            Open the sender&apos;s account
          </Link>
        </section>
      </div>

      <div className="mt-5">
        <ExplainBox bank={bank} detail={detail} />
      </div>

      <div className="mt-5 grid items-start gap-5 min-[1081px]:grid-cols-2">
        <section className="box p-5" data-testid="what-if">
          <h2 className="font-display text-section text-ink">Change a fact, see the decision move</h2>
          <div className="my-3 flex min-h-11 flex-wrap items-center gap-4" aria-live="polite">
            <span className="text-lg">
              <StatusChip decision={shown.decision} />
            </span>
            <span className="font-mono text-sm text-muted">{formatCalibratedScore(shown.score_calibrated)}</span>
            {replay === null ? (
              <span className="text-small text-muted">This is the real decision. Flip a switch to test it.</span>
            ) : (
              <button type="button" className="ctl" onClick={restore}>
                Back to the real decision
              </button>
            )}
          </div>
          <WhatIfSection detail={detail} activeSwitches={switches} message={message} onToggle={toggle} />
        </section>
        <section className="box p-5">
          <h2 className="mb-3 font-display text-section text-ink">Where the time went</h2>
          <TimeSection detail={detail} />
        </section>
      </div>
      <div className="hidden" data-testid="ready-count">
        {loaded.account?.sent.length ?? 0}
      </div>
    </article>
  );
}
