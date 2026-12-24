# File: decisions/trace_actions.py
# Purpose: What a finished trace leads to: liens proposed through the action chooser, hold requests to other banks,
#          and the answer to the bank that asked.
"""
What this file does
    TraceDesk.follow_up runs inside the transaction that stores a trace's result (decisions/trace_store.py), so the
    result and everything it leads to are stored together or not at all. It does three things:

    1. For every account that still holds some of the victim's money it asks the action chooser what to do. The
       tracer never places a lien by itself: the chooser may find that doing nothing harms less, and an account
       without a score cannot be judged at all. Each answer, also "nothing", is kept with its reason.
    2. For every payment that left for another bank it sends one hold request.
    3. When the trace answers another bank's hold request, it says how much is held here.

How much a lien may ask for
    The victim's money still in the account under the hold rule, but never more than the account's balance minus the
    liens that are already active on it. Two complaints about one account therefore never hold the same rupee twice.

The three answers to a hold request (Level 13, issue N3)
    applied    some money is held
    too_late   the victim's money had already left this bank's accounts
    missed     the money was here, but nothing was held

Held is not returned
    A lien keeps money from leaving. Giving it back to the victim is a later, legal step this system never claims
    (issue L3).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

import asyncpg

from decisions.action_cases import CaseSkipped, build_account_case
from decisions.action_chooser import ActionCase, ComplaintRef
from decisions.action_config import DecisionCosts
from decisions.action_runner import decide_and_store
from decisions.money_trace import TO_OTHER_BANK, Amounts, TracedAccount, TracePolicy, TraceResult
from decisions.payment_calibration import Calibrator
from decisions.trace_ledger import Disputed
from decisions.trace_store import FROM_HOLD_REQUEST, StoredTrace, bank_session, resume_traces, start_trace
from nationalsim.hold_desk import ANSWER, REQUEST, Latency, carry_messages, stage_message
from nationalsim.hold_flow import classify_hold_outcome

__all__ = ["TraceDesk", "settle_traces", "take_hold_message"]

SKIP_ALREADY_HELD: str = "already_held"
#: Actions that keep money in the account. The others warn or delay a payment and hold nothing.
HOLDING_ACTIONS: tuple[str, ...] = (
    "lien_on_disputed_amount",
    "hold_reported_amount",
    "suspend_digital_services",
    "temporary_debit_hold_rbi_draft",
    "full_account_freeze",
)


@dataclass(frozen=True)
class TraceDesk:
    """
    Purpose:
        The follow-up of a finished trace, with what the action chooser needs to judge an account.

    Fields:
        redis_client: Holds the account risk scores.
        calibrator: Turns a raw score into a probability.
        costs, costs_sha256: The checked cost policy and its file hash.
        hold_rule: The allocation rule that decides how much to hold.
        live_scores: True also judges accounts by their live scores (A-079); False by the day-close scores only.
    """

    redis_client: Any
    calibrator: Calibrator
    costs: DecisionCosts
    costs_sha256: str
    hold_rule: str
    live_scores: bool = False

    async def follow_up(
        self, connection: asyncpg.Connection, trace: StoredTrace, result: TraceResult
    ) -> dict[str, Any]:
        """
        Purpose:
            Proposes the liens, sends the hold requests and answers the asking bank.

        Returns:
            What was done, stored as the trace's "actions": one proposal per account that still holds money, the
            number of hold requests, and the answer when there is one.

        Side effects / errors:
            Writes decisions, actions, cases, trace_holds and national_outbox rows in the caller's transaction.
        """
        proposals = [
            await self._propose(connection, trace, account)
            for account in result.accounts
            if account.present.under(self.hold_rule) > 0
        ]
        requests = await self._request_holds(connection, trace, result)
        actions: dict[str, Any] = {"proposals": proposals, "hold_requests": requests}
        if trace.origin == FROM_HOLD_REQUEST:
            held = sum(proposal["held_paise"] for proposal in proposals)
            actions["answer"] = await self._answer(connection, trace, result, held)
        return actions

    async def _propose(
        self, connection: asyncpg.Connection, trace: StoredTrace, account: TracedAccount
    ) -> dict[str, Any]:
        """Asks the chooser about one account and says what came of it."""
        case = await build_account_case(
            connection, self.redis_client, self.calibrator, self.costs, trace.run_id, trace.bank_id,
            account.account_id, trace.as_of, live_scores=self.live_scores,
        )
        traced = account.present.under(self.hold_rule)
        proposal: dict[str, Any] = {
            "account_id": account.account_id,
            "traced_paise": traced,
            "asked_paise": 0,
            "held_paise": 0,
            "decision_id": None,
            "skip_reason": None,
        }
        if isinstance(case, CaseSkipped):
            return {**proposal, "skip_reason": case.reason}
        free = max(0, account.balance_paise - await _held_paise(connection, trace, account.account_id))
        asked = min(traced, free)
        if asked == 0:
            return {**proposal, "skip_reason": SKIP_ALREADY_HELD}
        decision_id = await decide_and_store(
            connection, self.redis_client, self.calibrator, self.costs, self.costs_sha256, trace.run_id,
            trace.bank_id, _trace_case(case, trace, asked, free),
        )
        held = await connection.fetchval(
            """
            SELECT coalesce(sum(amount_paise), 0)::bigint FROM actions
            WHERE decision_id = $1 AND status = 'active' AND action = ANY($2::text[])
            """,
            decision_id,
            list(HOLDING_ACTIONS),
        )
        return {**proposal, "asked_paise": asked, "held_paise": min(held, asked), "decision_id": decision_id}

    async def _request_holds(
        self, connection: asyncpg.Connection, trace: StoredTrace, result: TraceResult
    ) -> int:
        """
        Sends one request per payment that left for another bank. A payment that carries nothing under the hold rule
        is not requested: there would be no amount to hold.
        """
        sent = 0
        for hop in result.hops:
            asked = hop.traced.under(self.hold_rule)
            if hop.kind != TO_OTHER_BANK or asked == 0:
                continue
            assert hop.to_bank_id is not None
            sent += 1
            await connection.execute(
                """
                INSERT INTO trace_holds (
                    trace_id, run_id, bank_id, complaint_id, payment_id, to_bank_id, requested_paise, requested_at
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                ON CONFLICT (run_id, bank_id, complaint_id, payment_id) DO NOTHING
                """,
                trace.trace_id, trace.run_id, trace.bank_id, trace.complaint_id, hop.ref, hop.to_bank_id, asked,
                trace.as_of,
            )
            message = {
                "from_bank_id": trace.bank_id,
                "to_bank_id": hop.to_bank_id,
                "complaint_id": trace.complaint_id,
                "payment_id": hop.ref,
                "hop": hop.depth,
                "amount_paise": asked,
                "fifo_paise": hop.traced.fifo,
                "proportional_paise": hop.traced.proportional,
            }
            await stage_message(connection, trace.run_id, REQUEST, message, trace.as_of)
        return sent

    async def _answer(
        self, connection: asyncpg.Connection, trace: StoredTrace, result: TraceResult, held: int
    ) -> dict[str, Any]:
        """Tells the asking bank how its request ended, in the words of Level 13."""
        requested = result.disputed.under(self.hold_rule)
        still_here = result.present.under(self.hold_rule) > 0
        outcome = classify_hold_outcome(
            available_balance_paise=held,
            requested_amount_paise=requested,
            account_id=trace.origin_ref,
            landing_minute=0,
            missed=still_here and held == 0,
        )
        message = {
            "from_bank_id": trace.bank_id,
            "to_bank_id": trace.from_bank_id,
            "complaint_id": trace.complaint_id,
            "payment_id": trace.origin_ref,
            "outcome": outcome.status,
            "held_paise": outcome.held_amount_paise,
        }
        await stage_message(connection, trace.run_id, ANSWER, message, trace.as_of)
        return {"outcome": outcome.status, "held_paise": outcome.held_amount_paise, "requested_paise": requested}


def _trace_case(case: ActionCase, trace: StoredTrace, asked: int, free: int) -> ActionCase:
    """
    The account's ordinary case, narrowed to this trace: one complaint with the traced amount, and only the money
    that no other lien holds. The complaint reference names the account too, because one trace can ask for a lien on
    several accounts and every lien needs a name of its own.
    """
    return replace(
        case,
        case_id=f"trace:{trace.trace_id}:{case.account_id}",
        balance_paise=free,
        complaints=(ComplaintRef(f"{trace.complaint_id}:{case.account_id}", asked, False),),
    )


async def _held_paise(connection: asyncpg.Connection, trace: StoredTrace, account_id: str) -> int:
    """How much of the account other liens and holds of this run already keep back at the trace's moment."""
    held: int = await connection.fetchval(
        """
        SELECT coalesce(sum(amount_paise), 0)::bigint FROM actions
        WHERE bank_id = $1 AND run_id = $2 AND account_id = $3 AND status = 'active' AND complaint_id IS NOT NULL
          AND starts_at <= $4 AND expires_at > $4
        """,
        trace.bank_id, trace.run_id, account_id, trace.as_of,
    )
    return held


async def take_hold_message(
    connection: asyncpg.Connection, bank_id: str, run_id: str, message: dict[str, Any], arrives_at: datetime
) -> None:
    """
    Purpose:
        What a bank does with a message of the national system: a request starts a trace, an answer closes a hold.

    Inputs:
        connection: An open connection, scoped to the bank that receives the message.
        message: The message as nationalsim.hold_desk staged it.
        arrives_at: When it reaches the bank. A request is traced at this moment, not when it was sent.

    Side effects / errors:
        A message the bank already has changes nothing.
    """
    if message["message"] == REQUEST:
        disputed = Disputed(
            message["payment_id"], Amounts(message["fifo_paise"], message["proportional_paise"]), message["hop"]
        )
        await start_trace(
            connection, run_id, bank_id, message["complaint_id"], [disputed], arrives_at, message["from_bank_id"]
        )
        return
    await connection.execute(
        """
        UPDATE trace_holds SET status = $5, held_paise = $6, answered_at = $7
        WHERE run_id = $1 AND bank_id = $2 AND complaint_id = $3 AND payment_id = $4 AND status = 'requested'
        """,
        run_id, bank_id, message["complaint_id"], message["payment_id"], message["outcome"], message["held_paise"],
        arrives_at,
    )


async def settle_traces(
    pool: asyncpg.Pool, banks: tuple[str, ...], policy: TracePolicy, desk: TraceDesk, latency: Latency
) -> dict[str, dict[int, str]]:
    """
    Purpose:
        Runs every waiting trace and carries every waiting message until nothing is left to do.

    Key logic:
        A trace may send requests, a request starts a trace at another bank, and that trace sends an answer and may
        send requests of its own. Each hop counts towards max_hops, so this always ends.

    Returns:
        The last state of every trace that was run, by bank. A trace that lost its connection stays unfinished and is
        run by the next call.

    Side effects / errors:
        Every trace and every delivery is its own transaction with its bank's rights only.
    """
    states: dict[str, dict[int, str]] = {bank: {} for bank in banks}

    async def deliver(bank_id: str, run_id: str, message: dict[str, Any], arrives_at: datetime) -> None:
        """Hands a message over with the rights of the receiving bank."""
        async with bank_session(pool, bank_id)() as scoped:
            await take_hold_message(scoped, bank_id, run_id, message, arrives_at)

    while True:
        for bank in banks:
            states[bank] |= await resume_traces(bank_session(pool, bank), bank, policy, desk.follow_up)
        async with pool.acquire() as connection:
            if await carry_messages(connection, deliver, latency) == 0:
                return states
