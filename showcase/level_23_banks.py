# File: showcase/level_23_banks.py
# Purpose: Three small banks for the Level 23 checks and tests: hand-built ledgers stored in Postgres the way the bank
#          feed stores them, a risk score per account, and the real money tracer on top. Everything is SIMULATED.
"""
WHAT: Banks holds one database schema with the three banks in it. load() stores a hand-built ledger, complain() files a
complaint, and settle() lets the real tracer, the real action chooser and the real national hold desk do their work.
sita() builds the story the showcase tells.

WHY: The amounts of a hand-built chain can be worked out on paper, so a check can say exactly what must come out. The
same helper serves the tests and the showcase, so both look at the same system.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import asyncpg

from decisions.action_config import DEFAULT_COSTS_PATH, load_decision_costs
from decisions.action_store import costs_file_sha256
from decisions.money_trace import TracePolicy, load_trace_policy
from decisions.payment_calibration import Calibrator
from decisions.trace_actions import TraceDesk, settle_traces
from decisions.trace_ledger import Disputed
from decisions.trace_store import StoredTrace, bank_session, load_trace, start_trace
from evaluation.ledger_in_memory import LedgerBook
from features.payee_risk_store import write_payee_risk
from nationalsim.hold_desk import Latency
from showcase.isolation import check_schema_name_is_ours

__all__ = [
    "BANKS",
    "COMPLAINT",
    "RUN",
    "START",
    "THEFT",
    "Banks",
    "KilledConnection",
    "add_payment",
    "fragile_session",
    "ref",
    "sita_books",
    "store_book",
]

BANKS: tuple[str, ...] = ("bank_0", "bank_1", "bank_2")
RUN: str = "a1b2c3d4e5f60718"
#: Minute 0 of every hand-built ledger: a Thursday, 10 in the morning in India, so no night or weekend delay applies.
#: Written in UTC because that is how Postgres gives times back.
START: datetime = datetime(2026, 9, 10, 4, 30, tzinfo=UTC)


def ref(name: str) -> str:
    """A payment, withdrawal or complaint id of this run."""
    return f"{RUN}-{name}"


THEFT: str = ref("theft")
COMPLAINT: str = ref("L000001")


async def add_payment(
    connection: asyncpg.Connection,
    bank: str,
    payment_id: str,
    side: str,
    account: str,
    amount: int,
    at: datetime,
    balance: int | None,
    other_bank: str | None = "bank_0",
    payee: str = "person",
    status: str = "success",
) -> None:
    """Stores one side of a payment."""
    await connection.execute(
        """
        INSERT INTO transactions (source, account_id, amount, payment_id, bank_id, side, counterparty_bank_id,
                                  amount_paise, event_time, status, failure_domain, payee_type, balance_after_paise)
        VALUES ('world', $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
        """,
        account, Decimal(amount) / 100, payment_id, bank, side, other_bank, amount, at, status,
        "customer" if status == "failed" else None, payee, balance,
    )


async def store_book(connection: asyncpg.Connection, book: LedgerBook) -> None:
    """Stores a hand-built ledger in its bank's tables."""
    for account, rows in book.rows.items():
        for row in rows:
            if row.kind == "cash_out":
                await connection.execute(
                    "INSERT INTO bank_withdrawals (bank_id, withdrawal_id, account_id, channel, amount_paise, status, "
                    "event_time, balance_after_paise) VALUES ($1, $2, $3, 'atm', $4, 'success', $5, $6)",
                    book.bank, row.ref, account, row.amount_paise, row.at, row.balance_after_paise,
                )
                continue
            await add_payment(
                connection, book.bank, row.ref, row.kind, account, row.amount_paise, row.at, row.balance_after_paise,
                row.other_bank_id, "merchant" if row.payee_is_shop else "person",
            )


def no_delay(message: dict[str, Any]) -> int | None:
    """Every hold request arrives at once."""
    del message
    return 0


class Banks:
    """The three banks of one check: their rows, the scores of their accounts, and the shared trace desk."""

    def __init__(
        self, owner: asyncpg.Connection, pool: asyncpg.Pool, redis_client: Any, policy: TracePolicy | None = None
    ) -> None:
        """
        Args:
            owner: A connection with all rights, for storing rows and counting results.
            pool: The pool the tracer uses. It works with one bank's rights at a time.
            redis_client: An empty Redis for the account scores.
            policy: The tracer's settings; the committed ones when None.
        """
        self.owner, self.pool, self.redis = owner, pool, redis_client
        self.policy = policy or load_trace_policy()
        # A straight line: the probability of an account is exactly the score a check gave it.
        line = Calibrator(x_thresholds=(0.0, 1.0), y_thresholds=(0.0, 1.0))
        costs = load_decision_costs()
        self.desk = TraceDesk(redis_client, line, costs, costs_file_sha256(DEFAULT_COSTS_PATH), self.policy.hold_rule)

    async def clear(self) -> None:
        """
        Empties the tables a check fills, so every check starts with three empty banks. Refused outside a throwaway
        schema of the showcase: this must never reach real rows.
        """
        schema = await self.owner.fetchval("SELECT current_schema()")
        check_schema_name_is_ours(schema)
        await self.owner.execute(
            "TRUNCATE transactions, bank_withdrawals, bank_account_events, traces, trace_holds, national_outbox, "
            "decisions CASCADE"
        )
        self.redis.flushall()

    async def load(self, book: LedgerBook, scores: dict[str, float]) -> None:
        """Stores a bank's rows, opens the scored accounts and gives them their score of the day before."""
        await store_book(self.owner, book)
        for account, score in scores.items():
            kind = "current" if account in book.shops else "savings"
            await self.owner.execute(
                "INSERT INTO bank_account_events (bank_id, event_id, account_id, kind, event_time, details) "
                "VALUES ($1, $2, $3, 'account_opened', $4, jsonb_build_object('account_type', $5::text))",
                book.bank, f"open-{account}", account, START - timedelta(days=30), kind,
            )
            write_payee_risk(self.redis, RUN, book.bank, account, START - timedelta(days=1), score, 0)

    async def complain(self, bank: str = "bank_0", minute: int = 60, complaint: str = COMPLAINT, *refs: str) -> int:
        """The victim complains to their bank; returns the trace that was started."""
        async with bank_session(self.pool, bank)() as connection:
            disputed = [Disputed(name) for name in refs or (THEFT,)]
            return await start_trace(connection, RUN, bank, complaint, disputed, START + timedelta(minutes=minute))

    async def settle(self, latency: Latency = no_delay) -> dict[str, dict[int, str]]:
        """Runs every trace and carries every message until nothing is left to do."""
        return await settle_traces(self.pool, BANKS, self.policy, self.desk, latency)

    async def trace(self, bank: str, trace_id: int) -> StoredTrace:
        """One finished trace, as its bank sees it."""
        async with bank_session(self.pool, bank)() as connection:
            trace = await load_trace(connection, bank, trace_id)
        if trace is None or trace.result is None:
            raise ValueError(f"trace {trace_id} of {bank} is not complete")
        return trace

    async def rows(self, query: str) -> list[dict[str, Any]]:
        """Reads anything, with the owner's rights."""
        return [dict(row) for row in await self.owner.fetch(query)]


def sita_books() -> list[LedgerBook]:
    """
    WHAT: Sita, at bank_0, is tricked into paying Rs 50,000 to a mule at bank_1.

    The mule already had Rs 2,000. It sends Rs 25,000 to a second mule at bank_1 and Rs 15,000 to a third at bank_2,
    who withdraws Rs 5,000 at an ATM. Sita complains an hour after the theft.
    """
    home = LedgerBook(START, {"sita": 9_000_000}, bank="bank_0")
    home.pay_away(0, THEFT, "sita", 5_000_000, "bank_1")
    middle = LedgerBook(START, {"mule-1": 200_000, "mule-2": 0}, bank="bank_1")
    middle.pay_in(0, THEFT, "mule-1", 5_000_000, "bank_0")
    middle.pay(10, ref("onward"), "mule-1", "mule-2", 2_500_000)
    middle.pay_away(20, ref("across"), "mule-1", 1_500_000, "bank_2")
    last = LedgerBook(START, {"mule-3": 0}, bank="bank_2")
    last.pay_in(20, ref("across"), "mule-3", 1_500_000, "bank_1")
    last.withdraw(40, ref("w-1"), "mule-3", 500_000)
    return [home, middle, last]


class KilledConnection:
    """Passes every query on, and has the server kill the connection just before one chosen query."""

    def __init__(self, connection: asyncpg.Connection, owner: asyncpg.Connection, count: list[int]) -> None:
        """count holds how many queries are still allowed; it is shared by all connections of one attempt."""
        self.connection, self.owner, self.count = connection, owner, count

    def __getattr__(self, name: str) -> Callable[..., Any]:
        """Wraps the query methods; everything else, such as transaction(), is passed through."""
        method: Callable[..., Any] = getattr(self.connection, name)
        if name not in ("execute", "fetch", "fetchrow", "fetchval"):
            return method

        async def call(*args: Any) -> Any:
            """Kills the backend for real, so the error is the one asyncpg gives when a database goes away."""
            self.count[0] -= 1
            if self.count[0] == 0:
                await self.owner.execute("SELECT pg_terminate_backend($1)", self.connection.get_server_pid())
            return await method(*args)

        return call


def fragile_session(banks: Banks, bank: str, allowed: int) -> tuple[Any, list[int]]:
    """A bank session whose connection dies before its allowed-th query, and the counter that says whether it did."""
    count = [allowed]

    @asynccontextmanager
    async def session() -> AsyncIterator[Any]:
        """One transaction on a connection that may be killed."""
        async with bank_session(banks.pool, bank)() as connection:
            yield KilledConnection(connection, banks.owner, count)

    return session, count
