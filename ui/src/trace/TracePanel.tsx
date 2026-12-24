// File: ui/src/trace/TracePanel.tsx
// Purpose: What the picked box or arrow of the picture means: an account with the options the engine compared, a
// payment with its amount under both rules, or the bank, shop or cash the money left for.

import { Link } from "react-router";

import { CandidateOptions } from "@/actions/CandidateOptions";
import type { TraceDetailResponse } from "@/api/engine/traces";
import { ActionStatus } from "@/components/ActionStatus";
import { FactLine } from "@/components/Facts";
import { actionLabel } from "@/lib/actions";
import { formatIstDateTime, formatRupees } from "@/lib/format";
import { amountOf, HOLD_WORDS, skipWord } from "@/lib/trace";
import type { Rule, TraceAccount, TraceBox, TraceHold, TraceHop, TracePicture, TraceProposal } from "@/lib/trace";

/** The most payments listed for one arrow or box. */
const MOST_LISTED = 20;

function AccountPanel({ bank, account, proposal, rule, wide }: {
  readonly bank: string;
  readonly account: TraceAccount;
  readonly proposal: TraceProposal | null;
  readonly rule: Rule;
  readonly wide: boolean;
}) {
  return (
    <div className={wide ? "grid gap-x-12 md:grid-cols-2" : ""}>
      <div>
      <h2 className="break-all font-mono text-section text-ink">{account.account_id}</h2>
      <dl className="mt-2">
        <FactLine label="Stolen money received">{formatRupees(amountOf(account.received, rule))}</FactLine>
        <FactLine label="Still there">{formatRupees(amountOf(account.present, rule))}</FactLine>
        <FactLine label="Balance">{formatRupees(account.balance_paise)}</FactLine>
        <FactLine label="Last reached">{formatIstDateTime(account.last_traced_at)}</FactLine>
        <FactLine label="Payments from the victim">{account.depth}</FactLine>
      </dl>
      </div>
      {proposal === null ? null : (
        <div className={wide ? "" : "mt-3 border-t border-line pt-3"}>
          {proposal.decision === null ? (
            <p className="text-sm text-amber">{skipWord(proposal.skip_reason ?? "")}</p>
          ) : (
            <>
              <div className="mb-2 flex items-center justify-between gap-3">
                <h3 className="font-display text-section text-ink">What the engine could do</h3>
                {proposal.action_status === null ? null : <ActionStatus status={proposal.action_status} />}
              </div>
              <Options decision={proposal.decision} />
              {proposal.case_id === null ? null : (
                <Link className="ctl mt-3 w-full" to={`/engine/cases/${proposal.case_id}?bank=${bank}`}>
                  Open the case
                </Link>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}

/** The options the law allows here with their stored harm; everything else is one click away. */
function Options({ decision }: { readonly decision: NonNullable<TraceProposal["decision"]> }) {
  const allowed = decision.candidates.filter((candidate) => candidate.precondition_met);
  return (
    <>
      <ul className="text-sm" data-testid="trace-options">
        {allowed.map((candidate) => {
          const chosen = candidate.action === decision.chosen_action;
          return (
            <li key={candidate.action} className="flex justify-between gap-3 border-b border-line-subtle py-2">
              <span className={chosen ? "text-ember-text" : "text-ink"}>
                {actionLabel(candidate.action)}
                {chosen ? <span className="block text-small">Chosen, lowest expected harm</span> : null}
              </span>
              <span className={`whitespace-nowrap font-mono ${chosen ? "text-ember-text" : "text-ink"}`}>{formatRupees(candidate.expected_harm_paise)}</span>
            </li>
          );
        })}
      </ul>
      <details className="mt-2 text-sm">
        <summary className="flex min-h-11 cursor-pointer items-center text-muted hover:text-ink">
          All {decision.candidates.length} options and how they were priced
        </summary>
        <CandidateOptions decision={decision} />
      </details>
    </>
  );
}

function Payments({ hops }: { readonly hops: readonly TraceHop[] }) {
  return (
    <>
      <ul className="mt-2" data-testid="trace-payments">
        {hops.slice(0, MOST_LISTED).map((hop) => (
          <li key={hop.ref} className="border-b border-line-subtle py-2.5 last:border-b-0">
            <p className="break-all font-mono text-small text-ink">{hop.ref}</p>
            <dl>
              <FactLine label="Whole payment">{formatRupees(hop.amount_paise)}</FactLine>
              <FactLine label="Stolen part, oldest first">{formatRupees(hop.traced.fifo_paise)}</FactLine>
              <FactLine label="Stolen part, in proportion">{formatRupees(hop.traced.proportional_paise)}</FactLine>
              <FactLine label="Time">{formatIstDateTime(hop.at)}</FactLine>
            </dl>
            {hop.note === "" ? null : <p className="text-small text-amber">{hop.note}</p>}
          </li>
        ))}
      </ul>
      {hops.length > MOST_LISTED ? (
        <p className="mt-2 text-small text-label">
          Showing {MOST_LISTED} of {hops.length} payments.
        </p>
      ) : null}
    </>
  );
}

function Hold({ hold }: { readonly hold: TraceHold }) {
  return (
    <li className="border-b border-line-subtle py-2.5 last:border-b-0" data-testid="trace-hold">
      <p className={`text-sm ${hold.status === "applied" ? "text-ember-text" : hold.status === "requested" ? "text-muted" : "text-amber"}`}>
        {HOLD_WORDS[hold.status]}
      </p>
      <dl>
        <FactLine label="Asked for">{formatRupees(hold.requested_paise)}</FactLine>
        {hold.held_paise === null ? null : <FactLine label="Held">{formatRupees(hold.held_paise)}</FactLine>}
        <FactLine label="Asked at">{formatIstDateTime(hold.requested_at)}</FactLine>
        {hold.answered_at === null ? null : <FactLine label="Answered at">{formatIstDateTime(hold.answered_at)}</FactLine>}
      </dl>
    </li>
  );
}

const STOP_TEXT = {
  shop: "The money bought something at a genuine shop. The shop earned it, so the trace stops and nothing is held there.",
  cash_out: "The money was withdrawn as cash. No bank can hold it any more.",
  refunded: "The money went back to the victim's own account, so there is nothing left to follow.",
  not_followed: "The trace reached one of its limits here and did not go on.",
} as const;

function StopPanel({ trace, box }: { readonly trace: TraceDetailResponse; readonly box: TraceBox & { readonly kind: "stop" } }) {
  if (box.stop !== "other_bank") {
    const titles = { shop: "Genuine shop", cash_out: "Not recoverable", refunded: "Back with the victim", not_followed: "Not followed further" };
    return (
      <>
        <h2 className="font-display text-section text-ink">{titles[box.stop]}</h2>
        <p className="mt-1 text-sm text-muted">{STOP_TEXT[box.stop]}</p>
        <Payments hops={box.hops} />
      </>
    );
  }
  const next = `/engine/traces?bank=${box.bankId ?? ""}&complaint=${encodeURIComponent(trace.complaint_id)}`;
  return (
    <>
      <h2 className="font-mono text-section text-ink">{box.bankId}</h2>
      <p className="mt-1 text-sm text-muted">
        This bank cannot see accounts there. It asked for a hold, and {box.bankId} goes on with its own trace.
      </p>
      {box.holds.length === 0 ? null : (
        <ul className="mt-2">
          {box.holds.map((hold) => (
            <Hold key={hold.payment_id} hold={hold} />
          ))}
        </ul>
      )}
      <Link className="ctl mt-2 w-full" to={next} data-testid="next-bank">
        Switch to {box.bankId}
      </Link>
      <Payments hops={box.hops} />
    </>
  );
}

/** The panel beside the picture. */
export function TracePanel({ trace, picture, bank, rule, picked, wide }: {
  readonly trace: TraceDetailResponse;
  readonly picture: TracePicture;
  readonly bank: string;
  readonly rule: Rule;
  readonly picked: string | null;
  /** True when the panel has the width of the page, so an account's facts and options stand side by side. */
  readonly wide: boolean;
}) {
  const box = picture.boxes.find((item) => item.id === picked);
  const arrow = picture.arrows.find((item) => item.id === picked);
  if (box?.kind === "account") {
    return <AccountPanel key={box.id} bank={bank} account={box.account} proposal={box.proposal} rule={rule} wide={wide} />;
  }
  if (box?.kind === "stop") {
    return <StopPanel trace={trace} box={box} />;
  }
  const hops = arrow?.hops ?? picture.arrows.filter((item) => item.from === picked).flatMap((item) => item.hops);
  if (hops.length > 0) {
    return (
      <>
        <h2 className="font-display text-section text-ink">{hops.length === 1 ? "One payment" : `${hops.length} payments`}</h2>
        <Payments hops={hops} />
      </>
    );
  }
  return <p className="text-sm text-muted">Pick an account, a payment or a place where the money left.</p>;
}
