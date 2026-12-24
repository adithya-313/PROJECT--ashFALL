# File: decisions/action_cases.py
# Purpose: Build one action-chooser case (ActionCase) from the bank's own stored rows, or say why a case
#          cannot be built (CaseSkipped).
"""
What this file does
    The action chooser needs one checked ActionCase: the account, its bank-visible account type, the
    calibrated mule probability, the balance, and (for account cases) the complaints. This module reads
    those facts from the bank's stored tables and returns either an ActionCase or a CaseSkipped with the
    ruling's skip reason.

Where each fact comes from (architect rulings R8-R13, 2026-12-16)
    mule probability   R8: the prior-day raw payee-risk score from Redis (strictly before decided_at),
                       mapped by the account isotonic calibrator. Missing or no prior day skips the case.
                       With live account risk switched on (A-079), the newest score strictly before decided_at
                       counts, live or day-close.
    account type       R9: details.account_type of the latest bank_account_events 'account_opened' row at
                       or before decided_at, mapped through costs.bank_account_type_segments.
    balance            R10: balance_after_paise of the latest transactions row at or before decided_at that
                       has a non-NULL balance.
    complaints         R11 (account cases only): labels rows for this run, bank and account with verdict
                       'fraud', source 'complaint' or 'police_bulk', arriving strictly before decided_at.
                       One ComplaintRef per label; disputed_paise is the sum of this bank's credit
                       transactions to the account for the label's payment_ids (0 when none are found).
    payment case       R12: one scored bank_decision_requests row; sender account, payment amount,
                       probability and decision time come from that row; complaints are empty.
    times and ids      R13: decided_at_minute is whole minutes since the Unix epoch of the aware UTC time;
                       account case_id is "acct:<account_id>:<decided_at ISO>", payment case_id is
                       "pay:<payment_id>".

What it never does
    It never invents a score (a missing score is a skip, never 0), never reads the world or evaluation
    truth, and never writes to the database.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import asyncpg

from decisions.account_calibration import calibrate_account_score
from decisions.action_chooser import ACCOUNT_KIND, PAYMENT_KIND, ActionCase, ComplaintRef
from decisions.action_config import DecisionCosts
from decisions.payment_calibration import Calibrator
from features.live_risk_store import read_newest_risk

__all__ = [
    "CaseSkipped",
    "build_account_case",
    "build_payment_case",
]

# The skip reasons named by rulings R8-R12.
SKIP_NO_PRIOR_DAY_SCORE: str = "no_prior_day_score"
SKIP_NO_ACCOUNT_TYPE: str = "no_account_type"
SKIP_NO_BALANCE: str = "no_balance"
SKIP_UNSCORED_PAYMENT: str = "unscored_payment"

ACCOUNT_CASE_PREFIX: str = "acct:"
PAYMENT_CASE_PREFIX: str = "pay:"
POLICE_BULK_SOURCE: str = "police_bulk"
COMPLAINT_SOURCES: tuple[str, ...] = ("complaint", "police_bulk")


@dataclass(frozen=True)
class CaseSkipped:
    """
    Purpose:
        Says that no ActionCase can be built for one case reference, and which ruling's reason stopped it.

    Fields:
        case_id: The case reference the case would have had (R13).
        reason: One of the skip strings in R8-R12: "no_prior_day_score", "no_account_type", "no_balance"
            or "unscored_payment".

    Constraints:
        Frozen: a skip is a plain answer and never changes.
    """

    case_id: str
    reason: str


def _require_aware(decided_at: datetime) -> None:
    """
    Purpose:
        Checks that a decision time carries a timezone, because its Unix minute and ISO case reference
        depend on an absolute instant.

    Inputs:
        decided_at: The decision time to check.

    Side effects / errors:
        Raises ValueError when decided_at is naive.
    """
    if decided_at.utcoffset() is None:
        raise ValueError(f"decided_at must include a timezone, got {decided_at!r}")


def _decided_at_minute(decided_at: datetime) -> int:
    """
    Purpose:
        Turns an aware decision time into whole minutes since the Unix epoch (R13).

    Inputs:
        decided_at: The aware decision time.

    Returns:
        The whole minute count, rounded down, as an int.

    Side effects / errors:
        Raises ValueError when decided_at is naive.
    """
    _require_aware(decided_at)
    return math.floor(decided_at.timestamp() / 60)


def _account_case_id(account_id: str, decided_at: datetime) -> str:
    """
    Purpose:
        Builds the account case reference from R13: "acct:" + account_id + ":" + decided_at ISO string.

    Inputs:
        account_id: The account under suspicion.
        decided_at: The aware decision time.

    Returns:
        The case reference string.

    Side effects / errors:
        Raises ValueError when decided_at is naive.
    """
    _require_aware(decided_at)
    return f"{ACCOUNT_CASE_PREFIX}{account_id}:{decided_at.isoformat()}"


async def _latest_account_type(
    connection: asyncpg.Connection,
    bank_id: str,
    account_id: str,
    decided_at: datetime,
) -> str | None:
    """
    Purpose:
        Reads the bank-visible product type from the latest account_opened event at or before decided_at.

    Inputs:
        connection: An open connection already scoped to the bank.
        bank_id: The bank that holds the account.
        account_id: The account whose opening event is read.
        decided_at: The decision time; events at exactly this instant are included (R9: at or before).

    Table and time rule:
        Reads bank_account_events rows with kind = 'account_opened' and event_time <= decided_at. The latest
        row wins by event_time, then id.

    Returns:
        details.account_type, or None when there is no such event or the field is missing or not a string.
    """
    row = await connection.fetchrow(
        """
        SELECT details->>'account_type' AS account_type
        FROM bank_account_events
        WHERE bank_id = $1 AND account_id = $2 AND kind = 'account_opened' AND event_time <= $3
        ORDER BY event_time DESC, id DESC
        LIMIT 1
        """,
        bank_id,
        account_id,
        decided_at,
    )
    if row is None:
        return None
    account_type: str | None = row["account_type"]
    return account_type


async def _latest_balance_paise(
    connection: asyncpg.Connection,
    bank_id: str,
    account_id: str,
    decided_at: datetime,
) -> int | None:
    """
    Purpose:
        Reads the account balance from the latest transactions row that carries one.

    Inputs:
        connection: An open connection already scoped to the bank.
        bank_id: The bank that holds the account.
        account_id: The account whose transactions are read.
        decided_at: The decision time; rows at exactly this instant are included (R10: at or before).

    Table and time rule:
        Reads transactions rows with event_time <= decided_at and balance_after_paise IS NOT NULL. The latest
        row wins by event_time, then id.

    Returns:
        balance_after_paise as an int, or None when no such row exists.
    """
    row = await connection.fetchrow(
        """
        SELECT balance_after_paise
        FROM transactions
        WHERE bank_id = $1 AND account_id = $2 AND event_time <= $3 AND balance_after_paise IS NOT NULL
        ORDER BY event_time DESC, id DESC
        LIMIT 1
        """,
        bank_id,
        account_id,
        decided_at,
    )
    if row is None:
        return None
    balance: int | None = row["balance_after_paise"]
    return balance


async def _fraud_complaint_labels(
    connection: asyncpg.Connection,
    run_id: str,
    bank_id: str,
    account_id: str,
    decided_at: datetime,
) -> list[asyncpg.Record]:
    """
    Purpose:
        Reads the fraud complaint labels about one account that the bank knew before the decision.

    Inputs:
        connection: An open connection already scoped to the bank.
        run_id: The simulation run.
        bank_id: The bank that holds the account.
        account_id: The reported account.
        decided_at: The decision time; labels must have arrived strictly before it (R11: strictly before).

    Table and time rule:
        Reads labels rows with the same run_id, bank_id and account_id, verdict = 'fraud', source in
        ('complaint', 'police_bulk') and arrival_time < decided_at, ordered by arrival time then label_id so
        complaint order is stable.

    Returns:
        A list of label rows holding label_id, source and payment_ids.
    """
    return list(
        await connection.fetch(
            """
            SELECT label_id, source, payment_ids
            FROM labels
            WHERE run_id = $1
              AND bank_id = $2
              AND account_id = $3
              AND verdict = 'fraud'
              AND source = ANY($4::text[])
              AND arrival_time < $5
            ORDER BY arrival_time, label_id
            """,
            run_id,
            bank_id,
            account_id,
            list(COMPLAINT_SOURCES),
            decided_at,
        )
    )


async def _disputed_paise_for_payments(
    connection: asyncpg.Connection,
    bank_id: str,
    account_id: str,
    payment_ids: list[str],
) -> int:
    """
    Purpose:
        Sums this bank's credit transactions to the account for the payment ids named by one label (R11).

    Inputs:
        connection: An open connection already scoped to the bank.
        bank_id: The bank that holds the account.
        account_id: The account credited by the payments.
        payment_ids: The payment ids the label names; may be empty.

    Table and time rule:
        Reads transactions rows with bank_id, account_id, side = 'credit' and payment_id in payment_ids.
        No time rule applies: the label's own payment_ids select the rows, and a label with none found sums
        to 0.

    Returns:
        The sum in whole paise, 0 when no matching credit row exists.
    """
    disputed = await connection.fetchval(
        """
        SELECT COALESCE(SUM(amount_paise), 0)::bigint
        FROM transactions
        WHERE bank_id = $1
          AND account_id = $2
          AND side = 'credit'
          AND payment_id = ANY($3::text[])
        """,
        bank_id,
        account_id,
        payment_ids,
    )
    return int(disputed)


async def _payment_request_row(
    connection: asyncpg.Connection,
    bank_id: str,
    payment_id: str,
) -> asyncpg.Record | None:
    """
    Purpose:
        Reads the one stored decision request for a payment (R12).

    Inputs:
        connection: An open connection already scoped to the bank.
        bank_id: The bank that asked for the decision.
        payment_id: The payment the request is about.

    Table and time rule:
        Reads bank_decision_requests rows for this bank and payment_id. No time rule applies: the row is
        fixed by its (bank_id, payment_id) unique key.

    Returns:
        A row with sender_account_id, amount_paise, event_time and score_calibrated, or None when the bank
        stored no request for this payment.
    """
    row = await connection.fetchrow(
        """
        SELECT request->>'sender_account_id' AS sender_account_id,
               (request->>'amount_paise')::bigint AS amount_paise,
               (request->>'event_time')::timestamptz AS event_time,
               score_calibrated
        FROM bank_decision_requests
        WHERE bank_id = $1 AND payment_id = $2
        """,
        bank_id,
        payment_id,
    )
    return row


async def build_account_case(
    connection: asyncpg.Connection,
    redis_client: Any,
    calibrator: Calibrator,
    costs: DecisionCosts,
    run_id: str,
    bank_id: str,
    account_id: str,
    decided_at: datetime,
    *,
    live_scores: bool = False,
) -> ActionCase | CaseSkipped:
    """
    Purpose:
        Builds one account-kind ActionCase from the bank's stored rows, or returns CaseSkipped naming the
        ruling that stops it.

    Inputs:
        connection: An open connection already scoped to the bank.
        redis_client: Redis client holding the payee-risk scores.
        calibrator: The loaded account isotonic calibrator.
        costs: The checked cost policy (holds bank_account_type_segments).
        run_id: The simulation run.
        bank_id: The bank that holds the account.
        account_id: The account under suspicion.
        decided_at: The aware decision time.
        live_scores: True also looks at the live scores (A-079). False reads the day-close scores only.

    Key logic:
        1. Build the R13 case reference.
        2. Read the newest raw score strictly before decided_at (R8). None means the account was never scored, so
           skip "no_prior_day_score"; otherwise calibrate the raw score.
        3. Read the latest account_opened product type at or before decided_at and map it through
           bank_account_type_segments (R9). Missing or unknown type skips "no_account_type".
        4. Read the latest non-NULL balance at or before decided_at (R10). Missing skips "no_balance".
        5. Read the fraud complaint labels arriving strictly before decided_at (R11) and turn each into a
           ComplaintRef with its disputed sum.
        6. Return the ActionCase with the R13 decision minute and with the source and moment of the score.

    Returns:
        An ActionCase, or a CaseSkipped with the matching reason.

    Side effects / errors:
        Reads Postgres and Redis only. Raises ValueError for a naive decided_at or an invalid raw score.
    """
    case_id = _account_case_id(account_id, decided_at)

    risk = read_newest_risk(redis_client, run_id, bank_id, account_id, decided_at, live_scores=live_scores)
    if risk is None:
        return CaseSkipped(case_id=case_id, reason=SKIP_NO_PRIOR_DAY_SCORE)
    mule_probability = calibrate_account_score(calibrator, risk.raw_score)

    raw_account_type = await _latest_account_type(connection, bank_id, account_id, decided_at)
    if raw_account_type is None or raw_account_type not in costs.bank_account_type_segments:
        return CaseSkipped(case_id=case_id, reason=SKIP_NO_ACCOUNT_TYPE)
    account_type = costs.bank_account_type_segments[raw_account_type]

    balance_paise = await _latest_balance_paise(connection, bank_id, account_id, decided_at)
    if balance_paise is None:
        return CaseSkipped(case_id=case_id, reason=SKIP_NO_BALANCE)

    label_rows = await _fraud_complaint_labels(connection, run_id, bank_id, account_id, decided_at)
    complaints: list[ComplaintRef] = []
    for label_row in label_rows:
        payment_ids = list(label_row["payment_ids"])
        disputed_paise = await _disputed_paise_for_payments(connection, bank_id, account_id, payment_ids)
        complaints.append(
            ComplaintRef(
                complaint_id=label_row["label_id"],
                disputed_paise=disputed_paise,
                police_screened=label_row["source"] == POLICE_BULK_SOURCE,
            )
        )

    return ActionCase(
        case_id=case_id,
        bank_id=bank_id,
        account_id=account_id,
        case_kind=ACCOUNT_KIND,
        account_type=account_type,
        mule_probability=mule_probability,
        balance_paise=balance_paise,
        payment_amount_paise=None,
        complaints=tuple(complaints),
        decided_at_minute=_decided_at_minute(decided_at),
        risk_source=risk.source,
        risk_scored_at=risk.moment,
    )


async def build_payment_case(
    connection: asyncpg.Connection,
    costs: DecisionCosts,
    run_id: str,
    bank_id: str,
    payment_id: str,
) -> ActionCase | CaseSkipped:
    """
    Purpose:
        Builds one payment-kind ActionCase from the bank's one scored decision request for the payment, or
        returns CaseSkipped.

    Inputs:
        connection: An open connection already scoped to the bank.
        costs: The checked cost policy (holds bank_account_type_segments).
        run_id: The simulation run (kept in the signature so account and payment cases take the same run).
        bank_id: The bank that asked for the decision.
        payment_id: The payment in question.

    Key logic:
        1. Build the R13 payment case reference "pay:" + payment_id.
        2. Read the bank_decision_requests row (R12). No row raises ValueError; an unscored row skips
           "unscored_payment".
        3. The row gives the sender account, payment amount, calibrated probability and decided_at.
        4. Read the sender's account type and balance with the same R9 and R10 rules; missing type or
           balance returns the matching skip.
        5. Payment cases carry no complaints (R12).

    Returns:
        An ActionCase of kind "payment", or a CaseSkipped.

    Side effects / errors:
        Reads Postgres only. Raises ValueError when no request row exists or the request JSON has no
        sender, amount or event time.
    """
    case_id = f"{PAYMENT_CASE_PREFIX}{payment_id}"

    row = await _payment_request_row(connection, bank_id, payment_id)
    if row is None:
        raise ValueError(f"no decision request is stored for bank {bank_id!r}, payment {payment_id!r}")
    if row["score_calibrated"] is None:
        return CaseSkipped(case_id=case_id, reason=SKIP_UNSCORED_PAYMENT)

    sender_account_id: str | None = row["sender_account_id"]
    amount_paise: int | None = row["amount_paise"]
    decided_at: datetime | None = row["event_time"]
    if sender_account_id is None or amount_paise is None or decided_at is None:
        raise ValueError(
            f"decision request for bank {bank_id!r}, payment {payment_id!r} lacks sender_account_id, "
            "amount_paise or event_time"
        )

    raw_account_type = await _latest_account_type(connection, bank_id, sender_account_id, decided_at)
    if raw_account_type is None or raw_account_type not in costs.bank_account_type_segments:
        return CaseSkipped(case_id=case_id, reason=SKIP_NO_ACCOUNT_TYPE)
    account_type = costs.bank_account_type_segments[raw_account_type]

    balance_paise = await _latest_balance_paise(connection, bank_id, sender_account_id, decided_at)
    if balance_paise is None:
        return CaseSkipped(case_id=case_id, reason=SKIP_NO_BALANCE)

    return ActionCase(
        case_id=case_id,
        bank_id=bank_id,
        account_id=sender_account_id,
        case_kind=PAYMENT_KIND,
        account_type=account_type,
        mule_probability=float(row["score_calibrated"]),
        balance_paise=balance_paise,
        payment_amount_paise=int(amount_paise),
        complaints=(),
        decided_at_minute=_decided_at_minute(decided_at),
    )
