# File: tests/integration/test_money_traces.py
# Purpose: Prove on a real Postgres schema that a stored trace equals the walk in memory, that it reads only its own
#          bank, run and moment, and that a connection killed at ANY query of a trace neither loses nor repeats work.

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import asyncpg
import pytest

from api.v1.bank_scope import bank_scoped_transaction
from decisions.money_trace import Amounts, TracePolicy, TraceResult, walk_money
from decisions.trace_ledger import Disputed, StoredLedger
from decisions.trace_store import StoredTrace, load_trace, resume_traces, run_trace, start_trace, trace_document
from evaluation.ledger_in_memory import LedgerBook
from tests.integration.conftest import get_test_database_url

pytestmark = pytest.mark.anyio

RUN = "a1b2c3d4e5f60718"
BANK, OTHER = "bank_0", "bank_1"
START = datetime(2026, 9, 10, 10, 0, tzinfo=timezone.utc)
LATER = START + timedelta(days=1)
POLICY = TracePolicy("fifo", 10, 50, 1)
COMPLAINT = f"{RUN}-L000001"
THEFT = f"{RUN}-theft"


def sample_book() -> LedgerBook:
    """A victim at this bank pays a mule: a circle, a merge, cash, a jeweller and a payment to another bank."""
    opening = {"victim": 90_000, "a": 1_000, "b": 0, "c": 700, "jeweller": 50_000}
    book = LedgerBook(START, opening, shops=("jeweller",))
    book.pay(0, THEFT, "victim", "a", 60_000)
    book.pay(5, f"{RUN}-1", "a", "b", 30_000)
    book.pay(5, f"{RUN}-2", "a", "c", 20_000)
    book.pay(9, f"{RUN}-3", "b", "a", 10_000)
    book.withdraw(12, f"{RUN}-w-1", "c", 5_000)
    book.pay(15, f"{RUN}-4", "b", "jeweller", 8_000)
    book.pay_away(20, f"{RUN}-5", "b", 7_000)
    return book


async def store_book(connection: asyncpg.Connection, book: LedgerBook, bank: str = BANK) -> None:
    """Writes a hand-built book into the bank's tables, the way the bank feed would."""
    for account, rows in book.rows.items():
        for row in rows:
            if row.kind == "cash_out":
                await connection.execute(
                    "INSERT INTO bank_withdrawals (bank_id, withdrawal_id, account_id, channel, amount_paise, status, "
                    "event_time, balance_after_paise) VALUES ($1, $2, $3, 'atm', $4, 'success', $5, $6)",
                    bank, row.ref, account, row.amount_paise, row.at, row.balance_after_paise,
                )
                continue
            await add_payment(
                connection, bank, row.ref, row.kind, account, row.amount_paise, row.at, row.balance_after_paise,
                other_bank=row.other_bank_id, payee="merchant" if row.payee_is_shop else "person",
            )


async def add_payment(
    connection: asyncpg.Connection, bank: str, ref: str, side: str, account: str, amount: int, at: datetime,
    balance: int | None, other_bank: str | None = BANK, payee: str = "person", status: str = "success",
) -> None:
    """Writes one side of a payment."""
    await connection.execute(
        """
        INSERT INTO transactions (source, account_id, amount, payment_id, bank_id, side, counterparty_bank_id,
                                  amount_paise, event_time, status, failure_domain, payee_type, balance_after_paise)
        VALUES ('world', $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
        """,
        account, Decimal(amount) / 100, ref, bank, side, other_bank, amount, at, status,
        "customer" if status == "failed" else None, payee, balance,
    )


@asynccontextmanager
async def bank_session(schema: str, bank: str = BANK) -> AsyncIterator[asyncpg.Connection]:
    """A new connection of its own for every transaction, with the bank's rights only."""
    connection = await asyncpg.connect(get_test_database_url(), server_settings={"search_path": schema})
    try:
        async with bank_scoped_transaction(connection, bank) as scoped:
            yield scoped
    finally:
        await connection.close()


async def begin(schema: str, disputed: Any = (Disputed(THEFT),), as_of: datetime = LATER, bank: str = BANK) -> int:
    """Starts the sample trace and returns its id."""
    async with bank_session(schema, bank) as connection:
        return await start_trace(connection, RUN, bank, COMPLAINT, disputed, as_of)


async def read(schema: str, trace_id: int, bank: str = BANK) -> StoredTrace | None:
    """The stored trace as the bank sees it."""
    async with bank_session(schema, bank) as connection:
        return await load_trace(connection, bank, trace_id)


async def test_a_stored_trace_equals_the_walk_in_memory(isolated_schema) -> None:
    """The same book traced from Postgres and from memory gives the same document, amount for amount."""
    owner, schema = isolated_schema
    book = sample_book()
    await store_book(owner, book)
    trace_id = await begin(schema)
    assert await run_trace(lambda: bank_session(schema), BANK, trace_id, POLICY) == "complete"
    trace = await read(schema, trace_id)
    assert trace is not None and trace.result is not None
    in_memory = await book.trace(THEFT, policy=POLICY)
    assert trace.result == {**trace_document(in_memory, POLICY), "actions": {}}
    # The victim's own account is not suspicious: the walk starts where the money arrived.
    assert {account["account_id"] for account in trace.result["accounts"]} == {"a", "b", "c"}
    assert set(trace.result["stopped"]) == {"other_bank", "shop", "cash_out", "not_followed"}
    assert all(trace.result["stopped"][kind]["fifo_paise"] > 0 for kind in ("other_bank", "shop", "cash_out"))
    assert (trace.origin, trace.attempts, trace.failure_reason) == ("complaint", 1, None)


async def test_only_this_banks_run_moment_and_successful_rows_are_read(isolated_schema) -> None:
    """Every kind of foreign row sits on the mule's account; none of them changes the trace."""
    owner, schema = isolated_schema
    book = sample_book()
    await store_book(owner, book)
    at = START + timedelta(minutes=2)
    await add_payment(owner, BANK, "ffffffffffffffff-9", "credit", "a", 999, at, 5)
    await add_payment(owner, OTHER, f"{RUN}-8", "debit", "a", 777, at, 5)
    await add_payment(owner, BANK, f"{RUN}-7", "debit", "a", 555, at, None, status="failed")
    await add_payment(owner, BANK, f"{RUN}-6", "debit", "a", 333, LATER + timedelta(minutes=1), 5)
    async with bank_session(schema) as connection:
        ledger = StoredLedger(connection, BANK, RUN, LATER)
        result = await walk_money(ledger, BANK, await ledger.seeds([Disputed(THEFT)]), POLICY)
    assert result == await book.trace(THEFT, policy=POLICY)


async def test_the_moment_of_the_trace_decides_what_is_still_there(isolated_schema) -> None:
    """Seen seven minutes after the theft, nothing has come back, been withdrawn or left the bank yet."""
    owner, schema = isolated_schema
    await store_book(owner, sample_book())
    trace_id = await begin(schema, as_of=START + timedelta(minutes=7))
    await run_trace(lambda: bank_session(schema), BANK, trace_id, POLICY)
    trace = await read(schema, trace_id)
    assert trace is not None and trace.result is not None
    # a held 1,000 of its own, so the first 30,000 to leave carries 29,000 of the victim's under fifo.
    present = {a["account_id"]: a["present"]["fifo_paise"] for a in trace.result["accounts"]}
    assert present == {"a": 11_000, "b": 29_000, "c": 20_000}
    assert trace.result["stopped"]["cash_out"] == {"fifo_paise": 0, "proportional_paise": 0}


async def test_a_partly_stolen_payment_starts_with_the_amounts_the_other_bank_sent(isolated_schema) -> None:
    """A hold request names 400 and 300 of a 1,000 payment. More than the payment moved is refused."""
    owner, schema = isolated_schema
    book = LedgerBook(START, {"a": 0})
    book.pay_in(0, THEFT, "a", 1_000)
    book.pay_away(3, f"{RUN}-1", "a", 500)
    await store_book(owner, book)
    trace_id = await begin(schema, (Disputed(THEFT, Amounts(400, 300)),))
    await run_trace(lambda: bank_session(schema), BANK, trace_id, POLICY)
    trace = await read(schema, trace_id)
    assert trace is not None and trace.result is not None
    assert trace.result["stopped"]["other_bank"] == {"fifo_paise": 400, "proportional_paise": 150}
    assert trace.result["present"] == {"fifo_paise": 0, "proportional_paise": 150}

    async with bank_session(schema) as connection:
        too_much = [Disputed(THEFT, Amounts(1_001, 1), 3)]
        greedy = await start_trace(connection, RUN, BANK, COMPLAINT, too_much, LATER, OTHER)
    assert await run_trace(lambda: bank_session(schema), BANK, greedy, POLICY) == "failed"


async def test_starting_twice_gives_one_trace_and_a_finished_one_is_left_alone(isolated_schema) -> None:
    """The second start and the second run change nothing."""
    owner, schema = isolated_schema
    await store_book(owner, sample_book())
    first, second = await begin(schema), await begin(schema, as_of=LATER + timedelta(days=3))
    assert first == second
    session = lambda: bank_session(schema)  # noqa: E731
    await run_trace(session, BANK, first, POLICY)
    before = await read(schema, first)
    await add_payment(owner, BANK, f"{RUN}-99", "debit", "a", 1_000, START + timedelta(minutes=30), 0)
    assert await run_trace(session, BANK, first, POLICY) == "complete"
    assert await resume_traces(session, BANK, POLICY) == {}
    assert await read(schema, first) == before
    assert before is not None and before.as_of == LATER


async def test_missing_rows_fail_the_trace_with_the_reason_until_the_row_arrives(isolated_schema) -> None:
    """The bank has not sent the payment yet. The failed trace shows no amounts, and runs once the row is there."""
    owner, schema = isolated_schema
    trace_id = await begin(schema)
    session = lambda: bank_session(schema)  # noqa: E731
    assert await run_trace(session, BANK, trace_id, POLICY) == "failed"
    trace = await read(schema, trace_id)
    assert trace is not None
    assert trace.result is None and THEFT in (trace.failure_reason or "")
    assert await resume_traces(session, BANK, POLICY) == {}
    await store_book(owner, sample_book())
    assert await run_trace(session, BANK, trace_id, POLICY) == "failed"
    assert await run_trace(session, BANK, trace_id, POLICY, retry_failed=True) == "complete"


async def test_a_bank_never_sees_another_banks_trace(isolated_schema) -> None:
    """Neither reading nor running reaches a trace of another bank."""
    owner, schema = isolated_schema
    await store_book(owner, sample_book())
    trace_id = await begin(schema)
    assert await read(schema, trace_id, OTHER) is None
    async with bank_session(schema, OTHER) as connection:
        assert await connection.fetchval("SELECT count(*) FROM traces") == 0
    with pytest.raises(LookupError):
        await run_trace(lambda: bank_session(schema, OTHER), OTHER, trace_id, POLICY)
    with pytest.raises(asyncpg.InsufficientPrivilegeError):
        async with bank_session(schema) as connection:
            await connection.execute("UPDATE traces SET as_of = now()")


class KilledConnection:
    """Passes every query on, and has the server kill the connection just before one chosen query."""

    def __init__(self, connection: asyncpg.Connection, owner: asyncpg.Connection, count: list[int]) -> None:
        """count holds how many queries are still allowed; it is shared by all connections of one attempt."""
        self.connection, self.owner, self.count = connection, owner, count

    def __getattr__(self, name: str) -> Callable[..., Any]:
        """Wraps the query methods the trace uses."""
        method = getattr(self.connection, name)

        async def call(*args: Any) -> Any:
            """Kills the backend for real, so the error is the one asyncpg gives in production."""
            self.count[0] -= 1
            if self.count[0] == 0:
                await self.owner.execute("SELECT pg_terminate_backend($1)", self.connection.get_server_pid())
            return await method(*args)

        return call


async def count_result(connection: Any, trace: StoredTrace, result: TraceResult) -> dict[str, Any]:
    """A follow-up that leaves one visible row, standing in for a hold request."""
    await connection.execute(
        "INSERT INTO trace_holds (trace_id, run_id, bank_id, complaint_id, payment_id, to_bank_id, requested_paise, "
        "requested_at) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
        trace.trace_id, trace.run_id, trace.bank_id, trace.complaint_id, f"{RUN}-5", OTHER,
        result.stopped["other_bank"].fifo, trace.as_of,
    )
    return {"holds": 1}


async def test_a_connection_killed_at_any_query_neither_loses_nor_repeats_work(isolated_schema) -> None:
    """
    The trace is cut at its first query, then at its second, and so on until it runs through. After every cut nothing
    of the result may exist, and one resume must give exactly the uninterrupted result with exactly one hold.
    """
    owner, schema = isolated_schema
    book = sample_book()
    await store_book(owner, book)
    expected = {**trace_document(await book.trace(THEFT, policy=POLICY), POLICY), "actions": {"holds": 1}}
    cuts = 0
    for allowed in range(1, 100):
        await owner.execute("TRUNCATE traces, trace_holds")
        trace_id = await begin(schema)
        count = [allowed]

        @asynccontextmanager
        async def fragile_session() -> AsyncIterator[Any]:
            """A normal bank session whose connection may be killed."""
            async with bank_session(schema) as connection:
                yield KilledConnection(connection, owner, count)

        state = await run_trace(fragile_session, BANK, trace_id, POLICY, count_result)
        if count[0] > 0:
            assert state == "complete"
            break
        cuts += 1
        assert state == "interrupted"
        cut = await read(schema, trace_id)
        assert cut is not None and (cut.status, cut.result) == ("interrupted", None)
        assert await owner.fetchval("SELECT count(*) FROM trace_holds") == 0
        assert await resume_traces(lambda: bank_session(schema), BANK, POLICY, count_result) == {trace_id: "complete"}
        done = await read(schema, trace_id)
        assert done is not None and done.result == expected
        assert await owner.fetchval("SELECT count(*) FROM trace_holds") == 1
    assert cuts > 8, "the test must cut the ledger reads as well as the writes"


async def test_two_workers_on_one_trace_store_one_result(isolated_schema) -> None:
    """Both walk the ledger, one stores the result, and the other finds it finished."""
    owner, schema = isolated_schema
    await store_book(owner, sample_book())
    trace_id = await begin(schema)
    states = await asyncio.gather(
        *(run_trace(lambda: bank_session(schema), BANK, trace_id, POLICY, count_result) for _ in range(4))
    )
    assert states == ["complete"] * 4
    assert await owner.fetchval("SELECT count(*) FROM trace_holds") == 1
