# File: decisions/trace_ledger.py
# Purpose: The bank's stored ledger as the money walk reads it (decisions/money_trace.py): payments and withdrawals of
#          one bank and one run, up to one moment.
"""
What this file does
    The walk asks two questions: which rows did an account have from a moment on, and is an account a shop. StoredLedger
    answers both from Postgres. The connection is already scoped to one bank, so row-level security hides every other
    bank's rows; that is also why the other side of a payment is only found when it is at this same bank.

Two rules every query here keeps
    One run     Account ids repeat across simulated worlds, so rows are limited to payment ids of this run.
    One moment  Rows after the trace's moment are never read. A trace repeated later therefore sees the same ledger.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import asyncpg

from decisions.money_trace import (
    CASH_OUT,
    CREDIT,
    SHOP_TYPE,
    Amounts,
    LedgerGap,
    Movement,
    TraceSeed,
    order_by_balance,
)

__all__ = ["Disputed", "StoredLedger"]

PERSON_TYPE: str = "person"
#: transactions.payee_type of a payment to a shop (config/bank_feed.yaml).
MERCHANT_PAYEE: str = "merchant"


@dataclass(frozen=True)
class Disputed:
    """
    Purpose:
        One payment a trace starts from, as it was named to the bank.

    Fields:
        payment_id: The payment.
        traced: How much of it is the victim's money, or None for all of it (the victim's own payment).
        depth: How many payments away from the victim it is.
    """

    payment_id: str
    traced: Amounts | None = None
    depth: int = 1


class StoredLedger:
    """The ledger of one bank and one run, seen as it stood at one moment."""

    def __init__(self, connection: asyncpg.Connection, bank_id: str, run_id: str, as_of: datetime) -> None:
        """
        Args:
            connection: An open connection, scoped to the bank by the caller.
            bank_id: The bank whose rows are read.
            run_id: The run every payment id must start with.
            as_of: Event time of the last row that may be read. It must carry a timezone.
        """
        if as_of.utcoffset() is None:
            raise ValueError(f"as_of must include a timezone, got {as_of!r}")
        self.connection = connection
        self.bank_id = bank_id
        self.run_prefix = f"{run_id}-"
        self.as_of = as_of

    async def movements(self, account_id: str, since: datetime) -> list[Movement]:
        """
        Purpose:
            Every successful payment and withdrawal of an account from since to the trace's moment, in ledger order.

        Key logic:
            The other side of a payment has the same payment_id in the same bank. transfer_id is not used: the legs
            of a split payment share it. Rows of one minute are ordered by their recorded balances.
        """
        rows = await self.connection.fetch(
            """
            SELECT t.event_time, t.side AS kind, t.payment_id AS ref, t.amount_paise, t.balance_after_paise,
                   other.account_id AS other_account, t.counterparty_bank_id AS other_bank_id, t.payee_type
            FROM transactions t
            LEFT JOIN transactions other
              ON other.bank_id = t.bank_id AND other.payment_id = t.payment_id AND other.side <> t.side
             AND other.status = 'success'
            WHERE t.bank_id = $1 AND t.account_id = $2 AND t.event_time BETWEEN $3 AND $4
              AND t.status = 'success' AND starts_with(t.payment_id, $5)
            UNION ALL
            SELECT w.event_time, $6, w.withdrawal_id, w.amount_paise, w.balance_after_paise, NULL, NULL, NULL
            FROM bank_withdrawals w
            WHERE w.bank_id = $1 AND w.account_id = $2 AND w.event_time BETWEEN $3 AND $4
              AND w.status = 'success' AND starts_with(w.withdrawal_id, $5)
            ORDER BY event_time, ref
            """,
            self.bank_id,
            account_id,
            since,
            self.as_of,
            self.run_prefix,
            CASH_OUT,
        )
        movements = [
            Movement(
                at=row["event_time"],
                kind=row["kind"],
                ref=row["ref"],
                amount_paise=row["amount_paise"],
                balance_after_paise=row["balance_after_paise"],
                other_account=row["other_account"],
                other_bank_id=row["other_bank_id"],
                payee_is_shop=row["payee_type"] == MERCHANT_PAYEE,
            )
            for row in rows
        ]
        return order_by_balance(movements, None)

    async def account_type(self, account_id: str) -> str:
        """Says "shop" when the bank booked a payment to this account as one to a merchant, otherwise "person"."""
        is_shop = await self.connection.fetchval(
            """
            SELECT EXISTS (
              SELECT 1 FROM transactions
              WHERE bank_id = $1 AND account_id = $2 AND side = 'credit' AND payee_type = $3
                AND event_time <= $4 AND starts_with(payment_id, $5)
            )
            """,
            self.bank_id,
            account_id,
            MERCHANT_PAYEE,
            self.as_of,
            self.run_prefix,
        )
        return SHOP_TYPE if is_shop else PERSON_TYPE

    async def victims(self, complaint_id: str) -> frozenset[str]:
        """
        Purpose:
            The accounts of this bank whose owner made the complaint.

        Key logic:
            A hold request does not say who the victim is. When the stolen money comes back to the victim's own bank,
            that bank knows it from its own trace of the same complaint: the victim sent the disputed payments. For
            any other bank the answer is empty.
        """
        disputed = await self.connection.fetch(
            """
            SELECT DISTINCT seed->>'payment_id' AS payment_id
            FROM traces, jsonb_array_elements(seeds) AS seed
            WHERE bank_id = $1 AND complaint_id = $2 AND origin = 'complaint'
            """,
            self.bank_id,
            complaint_id,
        )
        # Asked separately on purpose. In one query Postgres cannot know how few payments a complaint names, and it
        # reads the whole payment table instead of looking them up.
        rows = await self.connection.fetch(
            """
            SELECT DISTINCT account_id FROM transactions
            WHERE bank_id = $1 AND payment_id = ANY($2::text[]) AND side = 'debit' AND starts_with(payment_id, $3)
            """,
            self.bank_id,
            [row["payment_id"] for row in disputed],
            self.run_prefix,
        )
        return frozenset(row["account_id"] for row in rows)

    async def seeds(self, disputed: Sequence[Disputed]) -> list[TraceSeed]:
        """
        Purpose:
            Turns the named payments into starting points of the walk.

        Inputs:
            disputed: The payments a complaint or a hold request named.

        Returns:
            One seed per payment, in the given order.

        Side effects / errors:
            Reads only. Raises LedgerGap when the bank has no successful row for a payment, or when more is claimed
            than the payment moved: a trace of only some of the payments would look complete and be wrong.
        """
        rows = await self.connection.fetch(
            """
            SELECT payment_id, side, account_id, amount_paise, event_time, receiver_bank_id
            FROM (
              SELECT payment_id, side, account_id, amount_paise, event_time,
                     CASE WHEN side = 'debit' THEN counterparty_bank_id ELSE bank_id END AS receiver_bank_id
              FROM transactions
              WHERE bank_id = $1 AND payment_id = ANY($2::text[]) AND status = 'success' AND event_time <= $3
                AND starts_with(payment_id, $4)
            ) sides
            """,
            self.bank_id,
            [payment.payment_id for payment in disputed],
            self.as_of,
            self.run_prefix,
        )
        sides = {(row["payment_id"], row["side"]): row for row in rows}
        seeds: list[TraceSeed] = []
        for payment in disputed:
            payment_id = payment.payment_id
            debit, credit = sides.get((payment_id, "debit")), sides.get((payment_id, CREDIT))
            known = credit or debit
            if known is None:
                raise LedgerGap(f"payment {payment_id} is not among this bank's successful payments")
            amount: int = known["amount_paise"]
            traced = Amounts(amount, amount) if payment.traced is None else payment.traced
            if max(traced.fifo, traced.proportional) > amount:
                raise LedgerGap(f"payment {payment_id} moved {amount} paise, less than the {traced} claimed")
            seeds.append(
                TraceSeed(
                    payment_id=payment_id,
                    at=known["event_time"],
                    amount_paise=amount,
                    traced=traced,
                    from_account=None if debit is None else debit["account_id"],
                    to_account=None if credit is None else credit["account_id"],
                    to_bank_id=known["receiver_bank_id"],
                    depth=payment.depth,
                )
            )
        return seeds
