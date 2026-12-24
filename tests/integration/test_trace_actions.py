# File: tests/integration/test_trace_actions.py
# Purpose: Prove, with the real chooser, the real store and the real national outbox, what a finished trace leads to:
#          liens that never hold the same rupee twice, one hold request per payment, an honest answer, and a trace
#          that goes on at the next bank without either bank seeing the other's rows.

import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from typing import Any

import asyncpg
import fakeredis
import pytest

from decisions.action_config import DEFAULT_COSTS_PATH, load_decision_costs
from decisions.action_store import costs_file_sha256
from decisions.money_trace import TracePolicy
from decisions.payment_calibration import Calibrator
from decisions.trace_actions import TraceDesk, settle_traces
from decisions.trace_ledger import Disputed
from decisions.trace_store import StoredTrace, bank_session, load_trace, start_trace
from decisions.trace_worker import trace_loop
from evaluation.ledger_in_memory import LedgerBook
from features.payee_risk_store import write_payee_risk
from tests.integration.conftest import get_test_database_url
from tests.integration.test_money_traces import store_book

pytestmark = pytest.mark.anyio

RUN = "a1b2c3d4e5f60718"
BANKS = ("bank_0", "bank_1", "bank_2")
START = datetime(2026, 9, 10, 10, 0, tzinfo=timezone.utc)
COMPLAINT = f"{RUN}-L000001"
THEFT = f"{RUN}-theft"
POLICY = TracePolicy("fifo", 10, 50, 1)


def ref(name: str) -> str:
    """A payment id of this run."""
    return f"{RUN}-{name}"


def no_delay(message: dict[str, Any]) -> int | None:
    """Every hold request arrives at once."""
    del message
    return 0


class Banks:
    """The three banks of one test: their rows, the scores of their accounts, and the shared desk."""

    def __init__(self, owner: asyncpg.Connection, pool: asyncpg.Pool) -> None:
        """Starts with empty ledgers and no scores."""
        self.owner, self.pool = owner, pool
        self.redis = fakeredis.FakeRedis()
        line = Calibrator(x_thresholds=(0.0, 1.0), y_thresholds=(0.0, 1.0))
        costs = load_decision_costs()
        self.desk = TraceDesk(self.redis, line, costs, costs_file_sha256(DEFAULT_COSTS_PATH), POLICY.hold_rule)

    async def load(self, book: LedgerBook, scores: dict[str, float]) -> None:
        """Stores a bank's rows, opens its accounts and scores them the day before."""
        await store_book(self.owner, book, book.bank)
        for account, score in scores.items():
            kind = "current" if account in book.shops else "savings"
            await self.owner.execute(
                "INSERT INTO bank_account_events (bank_id, event_id, account_id, kind, event_time, details) "
                "VALUES ($1, $2, $3, 'account_opened', $4, jsonb_build_object('account_type', $5::text))",
                book.bank, f"open-{account}", account, START - timedelta(days=30), kind,
            )
            write_payee_risk(self.redis, RUN, book.bank, account, START - timedelta(days=1), score, 0)

    async def complain(self, bank: str = "bank_0", minute: int = 60, complaint: str = COMPLAINT, *refs: str) -> int:
        """The victim complains to their bank."""
        async with bank_session(self.pool, bank)() as connection:
            disputed = [Disputed(name) for name in refs or (THEFT,)]
            return await start_trace(connection, RUN, bank, complaint, disputed, START + timedelta(minutes=minute))

    async def settle(self, latency: Any = no_delay) -> dict[str, dict[int, str]]:
        """Runs everything until nothing is left to do."""
        return await settle_traces(self.pool, BANKS, POLICY, self.desk, latency)

    async def trace(self, bank: str, trace_id: int) -> StoredTrace:
        """One finished trace as its bank sees it."""
        async with bank_session(self.pool, bank)() as connection:
            trace = await load_trace(connection, bank, trace_id)
        assert trace is not None and trace.result is not None
        return trace

    async def rows(self, query: str) -> list[dict[str, Any]]:
        """Reads anything, as the owner of the test."""
        return [dict(row) for row in await self.owner.fetch(query)]


@pytest.fixture
async def banks(isolated_schema) -> AsyncIterator[Banks]:
    """Three empty banks on a throwaway schema."""
    owner, schema = isolated_schema
    async with asyncpg.create_pool(
        get_test_database_url(), min_size=1, max_size=4, server_settings={"search_path": schema}
    ) as pool:
        yield Banks(owner, pool)


async def sita(banks: Banks) -> int:
    """
    Sita, at bank_0, pays 50,000 rupees to a mule at bank_1. The mule keeps 10,000, sends 25,000 to a second mule at
    bank_1 and 15,000 to an account at bank_2, where it still is.
    """
    home = LedgerBook(START, {"sita": 9_000_000}, bank="bank_0")
    home.pay_away(0, THEFT, "sita", 5_000_000, "bank_1")
    middle = LedgerBook(START, {"mule-1": 0, "mule-2": 0}, bank="bank_1")
    middle.pay_in(0, THEFT, "mule-1", 5_000_000, "bank_0")
    middle.pay(10, ref("a"), "mule-1", "mule-2", 2_500_000)
    middle.pay_away(20, ref("b"), "mule-1", 1_500_000, "bank_2")
    last = LedgerBook(START, {"mule-3": 0}, bank="bank_2")
    last.pay_in(20, ref("b"), "mule-3", 1_500_000, "bank_1")
    await banks.load(home, {"sita": 0.0})
    await banks.load(middle, {"mule-1": 0.9, "mule-2": 0.9})
    await banks.load(last, {"mule-3": 0.9})
    return await banks.complain()


async def test_the_money_is_followed_and_held_across_three_banks(banks: Banks) -> None:
    """One complaint gives one trace per bank, a lien on each mule, and an answer for each hold request."""
    trace_id = await sita(banks)
    states = await banks.settle()
    assert [list(states[bank].values()) for bank in BANKS] == [["complete"]] * 3

    liens = await banks.rows("SELECT bank_id, account_id, action, amount_paise, status, encumbrance_id FROM actions")
    held = {(row["bank_id"], row["account_id"]): row["amount_paise"] for row in liens}
    assert held == {
        ("bank_1", "mule-1"): 1_000_000, ("bank_1", "mule-2"): 2_500_000, ("bank_2", "mule-3"): 1_500_000,
    }
    assert {(row["action"], row["status"]) for row in liens} == {("lien_on_disputed_amount", "active")}
    assert len({row["encumbrance_id"] for row in liens}) == 3, "each lien needs a name of its own"

    holds = await banks.rows("SELECT bank_id, to_bank_id, payment_id, requested_paise, held_paise, status "
                             "FROM trace_holds ORDER BY bank_id")
    assert holds == [
        {"bank_id": "bank_0", "to_bank_id": "bank_1", "payment_id": THEFT, "requested_paise": 5_000_000,
         "held_paise": 3_500_000, "status": "applied"},
        {"bank_id": "bank_1", "to_bank_id": "bank_2", "payment_id": ref("b"), "requested_paise": 1_500_000,
         "held_paise": 1_500_000, "status": "applied"},
    ]
    first = await banks.trace("bank_0", trace_id)
    assert first.result is not None
    assert first.result["accounts"] == [], "bank_0 learns the outcome, not who holds the money"
    last = await banks.trace("bank_2", next(iter(states["bank_2"])))
    assert last.result is not None
    assert (last.origin, last.from_bank_id, last.result["accounts"][0]["depth"]) == ("hold_request", "bank_1", 2)
    assert await banks.rows("SELECT count(*) AS cases FROM analyst_cases") == [{"cases": 3}]


async def test_no_message_between_banks_names_an_account(banks: Banks) -> None:
    """The messages are read as text: none holds an account id, and every request has its own row."""
    await sita(banks)
    await banks.settle()
    messages = await banks.rows("SELECT payload::text AS text FROM national_outbox")
    assert len(messages) == 4
    assert not [m for m in messages for name in ("sita", "mule-1", "mule-2", "mule-3") if name in m["text"]]


async def test_settling_again_changes_nothing(banks: Banks) -> None:
    """No second lien, request or message, even when the messages are delivered a second time."""
    await sita(banks)
    await banks.settle()
    count = (
        "SELECT (SELECT count(*) FROM actions) AS actions, (SELECT count(*) FROM traces) AS traces, "
        "(SELECT count(*) FROM trace_holds) AS holds, (SELECT count(*) FROM national_outbox) AS messages"
    )
    before = await banks.rows(count)
    await banks.owner.execute("UPDATE national_outbox SET processed_at = NULL")
    await banks.settle()
    assert await banks.rows(count) == before == [{"actions": 3, "traces": 3, "holds": 2, "messages": 4}]


async def test_a_split_sends_one_request_per_payment(banks: Banks) -> None:
    """Three payments of one complaint leave for the same bank. None of the three requests is lost."""
    book = LedgerBook(START, {"victim": 900_000, "mule": 0})
    book.pay(0, THEFT, "victim", "mule", 600_000)
    for number in range(3):
        book.pay_away(5, ref(f"leg-{number}"), "mule", 200_000)
    away = LedgerBook(START, {"x": 0}, bank="bank_1")
    for number in range(3):
        away.pay_in(5, ref(f"leg-{number}"), "x", 200_000, "bank_0")
    await banks.load(book, {"mule": 0.9})
    await banks.load(away, {"x": 0.9})
    await banks.complain()
    states = await banks.settle()
    assert len(states["bank_1"]) == 3
    [total] = await banks.rows("SELECT sum(amount_paise)::bigint AS held, count(*) AS liens FROM actions")
    assert total == {"held": 600_000, "liens": 3}


async def test_each_payment_gets_its_own_answer(banks: Banks) -> None:
    """Of two payments of one complaint, one is held and the other was already withdrawn at the other bank."""
    book = LedgerBook(START, {"victim": 900_000, "mule": 0})
    book.pay(0, THEFT, "victim", "mule", 600_000)
    book.pay_away(5, ref("kept"), "mule", 400_000)
    book.pay_away(5, ref("gone"), "mule", 200_000)
    away = LedgerBook(START, {"x": 0, "y": 0}, bank="bank_1")
    away.pay_in(5, ref("kept"), "x", 400_000, "bank_0")
    away.pay_in(5, ref("gone"), "y", 200_000, "bank_0")
    away.withdraw(9, ref("w-1"), "y", 200_000)
    await banks.load(book, {"mule": 0.9})
    await banks.load(away, {"x": 0.9, "y": 0.9})
    await banks.complain()
    await banks.settle()
    holds = await banks.rows("SELECT payment_id, status, held_paise FROM trace_holds ORDER BY payment_id")
    assert holds == [
        {"payment_id": ref("gone"), "status": "too_late", "held_paise": 0},
        {"payment_id": ref("kept"), "status": "applied", "held_paise": 400_000},
    ]


async def test_a_defect_in_one_trace_does_not_stop_the_others(banks: Banks, monkeypatch: pytest.MonkeyPatch) -> None:
    """The error is raised and named on the trace, and the next round finishes the other complaint."""
    await sita(banks)
    real_follow_up = TraceDesk.follow_up

    async def broken_once(desk: TraceDesk, connection: Any, trace: StoredTrace, result: Any) -> dict[str, Any]:
        """Fails for the first complaint only."""
        if trace.complaint_id == COMPLAINT:
            raise ZeroDivisionError("a defect")
        return await real_follow_up(desk, connection, trace, result)

    monkeypatch.setattr(TraceDesk, "follow_up", broken_once)
    await banks.complain("bank_0", 61, ref("L2"))
    with pytest.raises(ZeroDivisionError):
        await banks.settle()
    await banks.settle()
    found = await banks.rows("SELECT status, failure_reason FROM traces WHERE bank_id = 'bank_0' ORDER BY id")
    assert found == [
        {"status": "failed", "failure_reason": "internal error: ZeroDivisionError"},
        {"status": "complete", "failure_reason": None},
    ]


async def test_the_background_loop_picks_up_a_complaint_by_itself(banks: Banks) -> None:
    """The loop is started first, survives a round without a database, and then finishes the complaint."""
    outages = [asyncpg.InterfaceError("pool is closing")]

    class PoolAfterRestart:
        """The real pool, whose first use fails the way it does while Postgres restarts."""

        def acquire(self) -> Any:
            """Raises once, then hands out real connections."""
            if outages:
                raise outages.pop()
            return banks.pool.acquire()

    pool: Any = PoolAfterRestart()
    loop = asyncio.create_task(trace_loop(pool, BANKS, POLICY, banks.desk, pause_seconds=0.01))
    try:
        await sita(banks)
        for _ in range(300):
            [done] = await banks.rows("SELECT count(*) FILTER (WHERE status = 'applied') AS answered FROM trace_holds")
            if done["answered"] == 2:
                break
            await asyncio.sleep(0.02)
        assert (done["answered"], outages) == (2, [])
        assert not loop.done()
    finally:
        loop.cancel()


async def test_a_hold_that_lands_after_the_money_left_is_too_late(banks: Banks) -> None:
    """The mule at bank_1 empties the account by ATM 30 minutes after the theft; the request takes an hour more."""
    home = LedgerBook(START, {"sita": 900_000}, bank="bank_0")
    home.pay_away(0, THEFT, "sita", 500_000, "bank_1")
    away = LedgerBook(START, {"mule": 0}, bank="bank_1")
    away.pay_in(0, THEFT, "mule", 500_000, "bank_0")
    away.withdraw(30, ref("w-1"), "mule", 500_000)
    await banks.load(home, {})
    await banks.load(away, {"mule": 0.9})
    await banks.complain(minute=10)
    states = await banks.settle(lambda message: 60)
    [hold] = await banks.rows("SELECT status, held_paise, answered_at FROM trace_holds")
    assert hold == {"status": "too_late", "held_paise": 0, "answered_at": START + timedelta(minutes=70)}
    trace = await banks.trace("bank_1", next(iter(states["bank_1"])))
    assert trace.result is not None
    assert trace.result["stopped"]["cash_out"]["fifo_paise"] == 500_000
    assert await banks.rows("SELECT * FROM actions") == []


async def test_a_bank_that_never_acts_is_answered_as_missed(banks: Banks) -> None:
    """The request never reaches bank_1, so it has no trace, and bank_0 still learns the end of its hold."""
    await sita(banks)
    states = await banks.settle(lambda message: None)
    assert states["bank_1"] == {}
    [hold] = await banks.rows("SELECT status, held_paise FROM trace_holds")
    assert hold == {"status": "missed", "held_paise": 0}


async def test_money_that_is_there_but_cannot_be_judged_is_missed_with_the_reason(banks: Banks) -> None:
    """The mule has no score, so the chooser cannot weigh a lien. That is said, and nothing is made up."""
    home = LedgerBook(START, {"sita": 900_000}, bank="bank_0")
    home.pay_away(0, THEFT, "sita", 500_000, "bank_1")
    away = LedgerBook(START, {"mule": 0}, bank="bank_1")
    away.pay_in(0, THEFT, "mule", 500_000, "bank_0")
    await banks.load(home, {})
    await banks.load(away, {})
    await banks.complain()
    states = await banks.settle()
    trace = await banks.trace("bank_1", next(iter(states["bank_1"])))
    assert trace.result is not None
    [proposal] = trace.result["actions"]["proposals"]
    assert (proposal["skip_reason"], proposal["held_paise"]) == ("no_prior_day_score", 0)
    [hold] = await banks.rows("SELECT status, held_paise FROM trace_holds")
    assert hold == {"status": "missed", "held_paise": 0}


async def test_two_complaints_never_hold_the_same_rupee(banks: Banks) -> None:
    """Two victims' money passes one mule who spent part of it. The second lien gets only what is left free."""
    book = LedgerBook(START, {"v1": 500_000, "v2": 500_000, "mule": 0})
    book.pay(0, ref("one"), "v1", "mule", 300_000)
    book.pay(1, ref("two"), "v2", "mule", 300_000)
    book.withdraw(5, ref("w-1"), "mule", 200_000)
    await banks.load(book, {"mule": 0.9})
    await banks.complain("bank_0", 60, ref("L1"), ref("one"))
    await banks.complain("bank_0", 61, ref("L2"), ref("two"))
    await banks.settle()
    amounts = [row["amount_paise"] for row in await banks.rows("SELECT amount_paise FROM actions ORDER BY id")]
    # fifo: the withdrawal took the first victim's money, so 100,000 + 300,000 is exactly the balance.
    assert amounts == [100_000, 300_000]
    await banks.complain("bank_0", 62, ref("L3"), ref("two"))
    await banks.settle()
    [third] = await banks.rows("SELECT result->'actions'->'proposals'->0->>'skip_reason' AS why FROM traces "
                               "ORDER BY id DESC LIMIT 1")
    assert third == {"why": "already_held"}


async def test_a_named_shop_gets_at_most_a_lien_on_the_disputed_amount(banks: Banks) -> None:
    """The victim names a shop. Even at a high score the shop's other money stays free (issue A2)."""
    book = LedgerBook(START, {"victim": 900_000, "shop": 4_000_000}, shops=("shop",))
    book.pay(0, THEFT, "victim", "shop", 500_000)
    await banks.load(book, {"shop": 0.95})
    await banks.complain()
    await banks.settle()
    [action] = await banks.rows("SELECT action, amount_paise FROM actions")
    assert action == {"action": "lien_on_disputed_amount", "amount_paise": 500_000}


async def test_money_sent_back_and_forth_between_two_banks_ends(banks: Banks) -> None:
    """Every bank goes on counting the payments since the victim, so the limit ends the exchange."""
    books = [LedgerBook(START, {"victim": 900_000, "a": 0}), LedgerBook(START, {"b": 0}, bank="bank_1")]
    books[0].pay(0, THEFT, "victim", "a", 500_000)
    for minute in range(1, 15):
        sender, receiver = ("a", "b") if minute % 2 else ("b", "a")
        here, there = (books[0], books[1]) if minute % 2 else (books[1], books[0])
        here.pay_away(minute, ref(f"p{minute}"), sender, 500_000, there.bank)
        there.pay_in(minute, ref(f"p{minute}"), receiver, 500_000, here.bank)
    for book in books:
        await banks.load(book, {"a": 0.9} if book.bank == "bank_0" else {"b": 0.9})
    await banks.complain()
    states = await banks.settle()
    assert sum(len(traces) for traces in states.values()) == POLICY.max_hops
    last = max((trace, bank) for bank, traces in states.items() for trace in traces)
    trace = await banks.trace(last[1], last[0])
    assert trace.result is not None
    assert trace.result["stopped"]["not_followed"]["fifo_paise"] == 500_000
