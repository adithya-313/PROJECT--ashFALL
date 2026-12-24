# File: tests/unit/evaluation/test_recovery_curve.py
# Purpose: Check the recovery measurement on chains small enough to work out by hand: what each method holds, whose
#          money it is, that no rupee is held twice, and that both methods get the same luck.

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import pytest

from core.event_clock import IST
from decisions.money_trace import Amounts, TraceSeed
from evaluation.ledger_in_memory import NO_LIMITS, LedgerBook, MemoryLedger
from evaluation.recovery_curve import (
    Case,
    HeldBook,
    HoldDraws,
    WorldPoint,
    curve_point,
    follow_with_tracer,
    hold_one_hop,
)

pytestmark = pytest.mark.anyio

#: A Thursday morning, so neither the night nor the weekend factor changes a delay.
START = datetime(2026, 9, 10, 10, 0, tzinfo=IST)
LUCKY = HoldDraws((10.0,) * 5, ((0.9, 0.9),) * 5, missed_share=0.5, unreachable_share=0.5, unreachable_minutes=60.0)
HOLD_CONFIG = {"night_hours": (22, 6), "night_multiplier": 2.0, "weekend_multiplier": 1.5}


def case_of(*books: LedgerBook, account: str = "a", draws: HoldDraws = LUCKY) -> Case:
    """The complaint about payment "theft" to an account of the first book."""
    ledgers = {book.bank: MemoryLedger(book.rows, dict.fromkeys(book.shops, "shop")) for book in books}
    row = next(row for row in books[0].rows[account] if row.ref == "theft" and row.kind == "credit")
    seed = TraceSeed("theft", row.at, row.amount_paise, Amounts(row.amount_paise, row.amount_paise), None, account,
                     books[0].bank)
    return Case(ledgers, {book.bank: 1.0 for book in books}, HOLD_CONFIG, (seed,), account, books[0].bank,
                "victim", "bank_2", draws)


async def both(case: Case, minutes: int = 0) -> tuple[tuple[int, int], int]:
    """((held, own) of the baseline, held of the tracer) for a complaint this long after the theft."""
    moment = START + timedelta(minutes=minutes)
    one_hop = await hold_one_hop(case, moment, NO_LIMITS, HeldBook())
    tracer = await follow_with_tracer(case, moment, NO_LIMITS, HeldBook())
    return (one_hop.held_paise, one_hop.own_paise), tracer.held_paise


async def test_a_split_shows_what_tracing_adds() -> None:
    """a sends 400 to b and 500 to c. The baseline finds a and the newest receiver c, and misses b."""
    book = LedgerBook(START, {"a": 0, "b": 0, "c": 0})
    book.pay_in(0, "theft", "a", 1000, "bank_2")
    book.pay(3, "a-b", "a", "b", 400)
    book.pay(5, "a-c", "a", "c", 500)
    assert await both(case_of(book)) == ((600, 600), 1000)


async def test_the_baseline_may_hold_somebody_elses_money() -> None:
    """The victim's 1,000 became goods. A later salary of 1,000 is all the baseline can hold, and it is not hers."""
    book = LedgerBook(START, {"a": 0, "jeweller": 0}, shops=("jeweller",))
    book.pay_in(0, "theft", "a", 1000, "bank_2")
    book.pay(3, "gold", "a", "jeweller", 1000)
    book.pay_in(4, "salary", "a", 1000, "bank_2")
    assert await both(case_of(book)) == ((1000, 0), 0)


async def test_both_methods_follow_to_the_next_bank_with_a_second_delay() -> None:
    """
    The first hold lands in minute 10, the second in minute 20. x still has the money in minute 20 when it pays in
    minute 25, but not when it pays in minute 15.
    """
    book = LedgerBook(START, {"a": 0})
    book.pay_in(0, "theft", "a", 1000, "bank_2")
    book.pay_away(2, "away", "a", 1000)
    for leaves, expected in ((25, 1000), (15, 0)):
        away = LedgerBook(START, {"x": 0}, bank="bank_1")
        away.pay_in(2, "away", "x", 1000, "bank_0")
        away.withdraw(leaves, "atm", "x", 1000)
        assert await both(case_of(book, away)) == ((expected, expected), expected)


async def test_a_bank_that_never_acts_stops_both_methods_alike() -> None:
    """The same draw decides for both, so luck cannot look like an advantage."""
    book = LedgerBook(START, {"a": 0})
    book.pay_in(0, "theft", "a", 1000, "bank_2")
    unlucky = replace(LUCKY, uniforms=((0.1, 0.9),) * 5)
    assert await both(case_of(book, draws=unlucky)) == ((0, 0), 0)


async def test_the_victims_own_account_is_no_recovery_for_either_method() -> None:
    """All money goes back to the victim at bank_2. Neither method may call that held."""
    book = LedgerBook(START, {"a": 0})
    book.pay_in(0, "theft", "a", 1000, "bank_2")
    book.pay_away(2, "back", "a", 1000, "bank_2")
    home = LedgerBook(START, {"victim": 0}, bank="bank_2")
    home.pay_in(2, "back", "victim", 1000, "bank_0")
    assert await both(case_of(book, home)) == ((0, 0), 0)


def test_no_rupee_is_held_twice() -> None:
    """The second complaint about the same account gets only what the first left free."""
    book = HeldBook()
    assert book.hold("bank_0", "a", 700, 1000) == 700
    assert book.hold("bank_0", "a", 700, 1000) == 300
    assert book.hold("bank_0", "a", 700, 1000) == 0
    assert book.hold("bank_1", "a", 700, 1000) == 700, "account ids of two banks are two accounts"


def test_a_curve_point_pools_the_worlds_and_keeps_held_and_returned_apart() -> None:
    """Two worlds: held 300 + 200 of 1,000 + 1,000, of which 50% and 100% come back to the victims."""
    worlds = [
        (WorldPoint(stolen=1000, one_hop_held=400, one_hop_own=100, tracer_held=300, cash_out=50, shop=20), 0.5),
        (WorldPoint(stolen=1000, one_hop_held=200, one_hop_own=100, tracer_held=200), 1.0),
    ]
    point = curve_point(60, worlds, np.random.default_rng(1))
    assert (point["tracer"]["held_share"], point["tracer"]["returned_share"]) == (0.25, 0.175)
    assert (point["one_hop"]["held_share"], point["one_hop_any_money_share"]) == (0.1, 0.3)
    assert (point["gain"], point["gain_95"]) == (0.15, [0.1, 0.2])
    assert (point["gone_as_cash_share"], point["gone_as_goods_share"]) == (0.025, 0.01)


async def test_money_at_a_crypto_collector_is_counted_on_its_own() -> None:
    """a sends 400 to the collector c and keeps 600: both methods hold all of it, and both say 400 of it rests at c."""
    book = LedgerBook(START, {"a": 0, "c": 0})
    book.pay_in(0, "theft", "a", 1000, "bank_2")
    book.pay(5, "a-c", "a", "c", 400)
    case = replace(case_of(book), collectors=frozenset({"c"}))
    for method in (hold_one_hop, follow_with_tracer):
        result = await method(case, START, NO_LIMITS, HeldBook())
        assert (result.own_paise, result.collector_paise) == (1000, 400), method.__name__
