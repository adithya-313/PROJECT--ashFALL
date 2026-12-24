# File: evaluation/ledger_in_memory.py
# Purpose: One bank's ledger held in memory, for the money tracer: built by hand in tests, or from the bank feed of a
#          finished world when recovery is measured. It holds only what that bank can see.
"""
WHAT: MemoryLedger answers the two questions the money walk asks (an account's rows, an account's type) from plain
lists. ledgers_from_feed builds one per bank from a BankFeed, the same rows a bank would send to ashFALL.

WHY: Measuring recovery at many complaint delays means thousands of traces over the same finished world. Reading the
feed once and tracing in memory gives the same amounts as Postgres, and one integration test proves that.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

from decisions.money_trace import CASH_OUT, CREDIT, DEBIT, SHOP_TYPE, Movement, order_by_balance
from world.bank_feed import BankFeed, BankFeedPaymentSide

__all__ = ["MemoryLedger", "ledgers_from_feed"]

PERSON_TYPE: str = "person"
MERCHANT_PAYEE: str = "merchant"


class MemoryLedger:
    """One bank's rows by account, seen as they stood at one moment."""

    def __init__(
        self, rows: Mapping[str, list[Movement]], account_types: Mapping[str, str], as_of: datetime | None = None
    ) -> None:
        """
        Args:
            rows: Every row of every account, in any order.
            account_types: "person" or "shop" by account; an account that is missing counts as a person.
            as_of: Rows after this moment are hidden. None shows all.
        """
        self.rows = {
            account: order_by_balance(sorted(entries, key=lambda row: row.at), None)
            for account, entries in rows.items()
        }
        self.account_types = account_types
        self.as_of = as_of

    def at(self, as_of: datetime) -> MemoryLedger:
        """The same ledger seen at another moment. The rows are shared, so this costs nothing."""
        view = MemoryLedger.__new__(MemoryLedger)
        view.rows, view.account_types, view.as_of = self.rows, self.account_types, as_of
        return view

    async def movements(self, account_id: str, since: datetime) -> list[Movement]:
        """See LedgerReader."""
        rows = self.rows.get(account_id, [])
        return [row for row in rows if row.at >= since and (self.as_of is None or row.at <= self.as_of)]

    async def account_type(self, account_id: str) -> str:
        """See LedgerReader."""
        return self.account_types.get(account_id, PERSON_TYPE)

    def balance_at(self, account_id: str, moment: datetime) -> int:
        """The recorded balance after the account's last row at or before moment; 0 when it has none."""
        balance = 0
        for row in self.rows.get(account_id, []):
            if row.at > moment:
                break
            balance = row.balance_after_paise or 0
        return balance


def ledgers_from_feed(feed: BankFeed) -> dict[str, MemoryLedger]:
    """One MemoryLedger per bank from the rows that bank sees. Failed payments moved no money and are left out."""
    return {bank_id: _ledger_of_bank(feed, bank_id) for bank_id in feed.payments_by_bank}


def _ledger_of_bank(feed: BankFeed, bank_id: str) -> MemoryLedger:
    """One bank's ledger. The other account of a payment is known only when both of its sides are at this bank."""
    sides = [side for side in feed.payments_by_bank[bank_id] if side.status == "success"]
    account_of = {(side.payment_id, side.side): side.account_id for side in sides}
    rows: dict[str, list[Movement]] = {}
    account_types: dict[str, str] = {}
    for side in sides:
        rows.setdefault(side.account_id, []).append(_movement_of(side, account_of))
        if side.side == CREDIT and side.payee_type == MERCHANT_PAYEE:
            account_types[side.account_id] = SHOP_TYPE
    for withdrawal in feed.withdrawals_by_bank.get(bank_id, ()):
        if withdrawal.status == "success":
            rows.setdefault(withdrawal.account_id, []).append(
                Movement(withdrawal.event_time, CASH_OUT, withdrawal.withdrawal_id, withdrawal.amount_paise,
                         withdrawal.balance_after_paise)
            )
    return MemoryLedger(rows, account_types)


def _movement_of(side: BankFeedPaymentSide, account_of: Mapping[tuple[str, str], str]) -> Movement:
    """One feed row as the walk reads it."""
    other_side = DEBIT if side.side == CREDIT else CREDIT
    return Movement(
        at=side.event_time,
        kind=side.side,
        ref=side.payment_id,
        amount_paise=side.amount_paise,
        balance_after_paise=side.balance_after_paise,
        other_account=account_of.get((side.payment_id, other_side)),
        other_bank_id=side.counterparty_bank_id,
        payee_is_shop=side.payee_type == MERCHANT_PAYEE,
    )

