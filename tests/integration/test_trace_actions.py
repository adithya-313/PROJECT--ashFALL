# File: tests/integration/test_trace_actions.py
# Purpose: Prove, with the real chooser, the real store and the real national outbox, what a finished trace leads to:
#          liens that never hold the same rupee twice, one hold request per payment, an honest answer, and a trace
#          that goes on at the next bank without either bank seeing the other's rows.

import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import timedelta
from typing import Any

import asyncpg
import fakeredis
import pytest

from decisions.money_trace import TracePolicy
from decisions.trace_actions import TraceDesk
from decisions.trace_store import StoredTrace, run_trace
from decisions.trace_worker import trace_loop
from evaluation.ledger_in_memory import LedgerBook
from features.live_risk_store import write_live_risk
from features.payee_risk_store import AccountRisk, make_payee_risk_key
from showcase.level_23_banks import BANKS, COMPLAINT, RUN, START, THEFT, Banks, fragile_session, ref
from tests.integration.conftest import get_test_database_url

pytestmark = pytest.mark.anyio

POLICY = TracePolicy("fifo", 10, 50, 1)


@pytest.fixture
async def banks(isolated_schema) -> AsyncIterator[Banks]:
    """Three empty banks on a throwaway schema."""
    owner, schema = isolated_schema
    async with asyncpg.create_pool(
        get_test_database_url(), min_size=1, max_size=4, server_settings={"search_path": schema}
    ) as pool:
        yield Banks(owner, pool, fakeredis.FakeRedis(), POLICY)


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


async def test_the_victim_is_never_held_when_the_money_comes_back_from_another_bank(banks: Banks) -> None:
    """
    The mule at bank_1 pays part of the money back to Sita at bank_0. The hold request for that payment reaches her
    own bank, which must see that the account is hers. A stranger's account at bank_0 that got the rest is held.
    """
    home = LedgerBook(START, {"sita": 900_000, "friend": 0})
    home.pay_away(0, THEFT, "sita", 500_000)
    home.pay_in(5, ref("profit"), "sita", 100_000)
    home.pay_in(6, ref("loot"), "friend", 400_000)
    away = LedgerBook(START, {"mule": 0}, bank="bank_1")
    away.pay_in(0, THEFT, "mule", 500_000, "bank_0")
    away.pay_away(5, ref("profit"), "mule", 100_000, "bank_0")
    away.pay_away(6, ref("loot"), "mule", 400_000, "bank_0")
    # Even a very bad score must not matter for the victim.
    await banks.load(home, {"sita": 0.99, "friend": 0.99})
    await banks.load(away, {"mule": 0.9})
    await banks.complain()
    await banks.settle()
    actions = await banks.rows("SELECT account_id, amount_paise FROM actions")
    assert actions == [{"account_id": "friend", "amount_paise": 400_000}]
    [refund] = await banks.rows("SELECT result->'stopped'->'refunded'->>'fifo_paise' AS paise FROM traces "
                                f"WHERE origin_ref = '{ref('profit')}'")
    assert refund == {"paise": "100000"}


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


@pytest.mark.parametrize("live", [False, True], ids=["switch off", "switch on"])
async def test_an_account_scored_only_today_is_held_when_live_scores_count(banks: Banks, live: bool) -> None:
    """
    The mule has no day-close score yet, only a live one from when the stolen money came in. With the switch off that
    is a skip and no case, as ever. With it on, the money is held and an analyst gets a case, the same day (A-079).
    """
    home = LedgerBook(START, {"sita": 900_000}, bank="bank_0")
    home.pay_away(0, THEFT, "sita", 500_000, "bank_1")
    away = LedgerBook(START, {"mule": 0}, bank="bank_1")
    away.pay_in(0, THEFT, "mule", 500_000, "bank_0")
    await banks.load(home, {})
    await banks.load(away, {"mule": 0.9})
    banks.redis.delete(make_payee_risk_key(RUN, "bank_1", "mule"))
    write_live_risk(banks.redis, RUN, "bank_1", "mule", AccountRisk(START, 0.95, 1), kept_scores=5)
    banks.desk = replace(banks.desk, live_scores=live)

    await banks.complain()
    states = await banks.settle()
    trace = await banks.trace("bank_1", next(iter(states["bank_1"])))
    assert trace.result is not None
    [proposal] = trace.result["actions"]["proposals"]
    cases = await banks.rows("SELECT account_id FROM analyst_cases")
    if live:
        assert (proposal["skip_reason"], proposal["held_paise"]) == (None, 500_000)
        assert cases == [{"account_id": "mule"}]
    else:
        assert (proposal["skip_reason"], proposal["held_paise"]) == ("no_prior_day_score", 0)
        assert cases == []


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


async def test_lost_connections_do_not_use_up_the_pool(isolated_schema) -> None:
    """
    With a single place in the pool, the connection is ended before every query in turn. Each lost connection must
    give its place back, and each loss must leave the trace to be resumed, never failed.
    """
    owner, schema = isolated_schema
    async with asyncpg.create_pool(
        get_test_database_url(), min_size=1, max_size=1, server_settings={"search_path": schema}
    ) as pool:
        banks = Banks(owner, pool, fakeredis.FakeRedis(), POLICY)
        await sita(banks)
        trace_id = await banks.complain("bank_1", 60)
        for allowed in range(1, 100):
            session, left = fragile_session(banks, "bank_1", allowed)
            state = await asyncio.wait_for(run_trace(session, "bank_1", trace_id, POLICY, banks.desk.follow_up), 10)
            if left[0] > 0:
                break
            assert state == "interrupted", allowed
    assert state == "complete"
    assert allowed > 10
    holds = await owner.fetchval("SELECT count(*) FROM trace_holds")
    liens = await owner.fetchval("SELECT count(*) FROM actions")
    assert (holds, liens) == (1, 2)
