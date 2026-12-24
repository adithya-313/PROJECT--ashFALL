# File: showcase/level_23_stack.py
# Purpose: What the Level 23 screens show in the showcase: SIMULATED complaints whose traces cover every picture and
#          every state, stored in the showcase's own schema by the real tracer.
"""
WHAT: seed_traces() stores six complaints. Sita's money crosses three banks and meets everything a trace can meet: two
liens, a genuine shop, cash, one hold that worked and one that came too late. The puzzle has a split, a merge and a
cycle. The large one has over a hundred accounts. One trace never ran, one lost its connection, one could not be
finished.

WHY: The screens must be checked against real stored traces. The API that serves them is the one of Level 22's
showcase (showcase/level_22_stack.py, console_api).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import asyncpg
import fakeredis

from decisions.trace_store import run_trace
from evaluation.ledger_in_memory import LedgerBook
from showcase.level_23_banks import START, Banks, fragile_session, ref
from showcase.level_23_checks import load_all, puzzle_book, require

STORY: str = ref("L000001")
PUZZLE: str = ref("L000002")
LARGE: str = ref("L000003")
WAITING: str = ref("L000004")
CUT: str = ref("L000005")
BROKEN: str = ref("L000006")
#: The large trace: one account pays this many, each of them pays this many, and each of those one more.
FIRST_FAN, SECOND_FAN = 10, 5


@dataclass(frozen=True)
class SeededTraces:
    """The trace ids the browser opens. All but the first belong to bank_1."""

    victim_bank: int
    story: int
    puzzle: int
    large: int
    waiting: int
    cut: int
    broken: int


def story_books() -> list[LedgerBook]:
    """
    Sita's Rs 50,000, in rupees. mule-1 has 2,000 of its own and pays 25,000 to mule-2 and 15,000 to mule-4.

        mule-2   buys gold for 4,000 at a jeweller and sends 5,000 to bank_2, where it is withdrawn at once
        mule-4   withdraws 4,000 and sends 11,000 to bank_2, where 4,000 more are withdrawn
    """
    home = LedgerBook(START, {"sita": 9_000_000}, bank="bank_0")
    home.pay_away(0, ref("story-theft"), "sita", 5_000_000, "bank_1")
    middle = LedgerBook(
        START, {"mule-1": 200_000, "mule-2": 0, "mule-4": 0, "jeweller": 900_000}, ("jeweller",), "bank_1"
    )
    middle.pay_in(0, ref("story-theft"), "mule-1", 5_000_000, "bank_0")
    middle.pay(8, ref("story-1"), "mule-1", "mule-2", 2_500_000)
    middle.pay(11, ref("story-2"), "mule-1", "mule-4", 1_500_000)
    middle.pay(15, ref("story-gold"), "mule-2", "jeweller", 400_000)
    middle.pay_away(19, ref("story-late"), "mule-2", 500_000, "bank_2")
    middle.withdraw(24, ref("story-atm"), "mule-4", 400_000)
    middle.pay_away(27, ref("story-across"), "mule-4", 1_100_000, "bank_2")
    last = LedgerBook(START, {"mule-3": 0, "mule-5": 0}, bank="bank_2")
    last.pay_in(19, ref("story-late"), "mule-5", 500_000, "bank_1")
    last.withdraw(22, ref("story-atm-2"), "mule-5", 500_000)
    last.pay_in(27, ref("story-across"), "mule-3", 1_100_000, "bank_1")
    last.withdraw(33, ref("story-atm-3"), "mule-3", 400_000)
    return [home, middle, last]


def large_book() -> LedgerBook:
    """One account pays ten, each pays five, each of those one more, and every tenth end is cash or another bank."""
    hub, first = "fan-hub", [f"fan-{i}" for i in range(FIRST_FAN)]
    second = [f"{name}-{i}" for name in first for i in range(SECOND_FAN)]
    third = [f"{name}-x" for name in second]
    book = LedgerBook(START, dict.fromkeys([hub, *first, *second, *third], 0), bank="bank_1")
    book.pay_in(0, ref("fan-theft"), hub, 100_000_000, "bank_0")
    minute = 1
    for name in first:
        book.pay(minute, ref(f"to-{name}"), hub, name, 10_000_000)
        minute += 1
    for name in second:
        book.pay(minute, ref(f"to-{name}"), name.rsplit("-", 1)[0], name, 1_900_000)
        minute += 1
    for number, name in enumerate(third):
        book.pay(minute, ref(f"to-{name}"), name[:-2], name, 1_500_000)
        minute += 1
        if number % 10 == 0:
            book.withdraw(minute, ref(f"cash-{name}"), name, 700_000)
        if number % 10 == 5:
            book.pay_away(minute, ref(f"away-{name}"), name, 800_000, "bank_2")
        minute += 1
    return book


def receivers_elsewhere(book: LedgerBook, bank: str) -> LedgerBook:
    """The other side of every payment a book sends to a bank: one new account per payment."""
    away = [row for rows in book.rows.values() for row in rows if row.kind == "debit" and row.other_bank_id == bank]
    other = LedgerBook(START, {f"got-{row.ref[-9:]}": 0 for row in away}, bank=bank)
    for row in away:
        minute = int((row.at - START).total_seconds() // 60)
        other.pay_in(minute, row.ref, f"got-{row.ref[-9:]}", row.amount_paise, book.bank)
    return other


async def seed_traces(workspace: Any, pool: asyncpg.Pool) -> SeededTraces:
    """
    Purpose:
        Stores the ledgers, files the complaints and lets the real tracer finish what can be finished.

    Returns:
        The ids of the traces the browser opens.
    """
    banks = Banks(workspace.connection, pool, fakeredis.FakeRedis())
    large = large_book()
    puzzle_ledger = puzzle_book(ref("puzzle-theft"), "puzzle-")
    await load_all(banks, [*story_books(), puzzle_ledger, large, receivers_elsewhere(large, "bank_2")])
    victim_bank = await banks.complain("bank_0", 60, STORY, ref("story-theft"))
    puzzle = await banks.complain("bank_1", 70, PUZZLE, ref("puzzle-theft"))
    large_id = await banks.complain("bank_1", 1_000, LARGE, ref("fan-theft"))
    await banks.settle()
    story = await banks.owner.fetchval(
        "SELECT id FROM traces WHERE bank_id = 'bank_1' AND complaint_id = $1", STORY
    )
    # These three start after the tracer has finished its round, so each keeps the state it is meant to show.
    waiting = await banks.complain("bank_1", 1_010, WAITING, ref("puzzle-theft"))
    cut = await banks.complain("bank_1", 1_020, CUT, ref("puzzle-theft"))
    session, _ = fragile_session(banks, "bank_1", 5)
    state = await run_trace(session, "bank_1", cut, banks.policy, banks.desk.follow_up)
    require(state == "interrupted", f"the cut trace is {state}")
    broken = await banks.complain("bank_1", 1_030, BROKEN, ref("never-sent"))
    session, _ = fragile_session(banks, "bank_1", 10_000)
    state = await run_trace(session, "bank_1", broken, banks.policy, banks.desk.follow_up)
    require(state == "failed", f"the broken trace is {state}")
    return SeededTraces(victim_bank, story, puzzle, large_id, waiting, cut, broken)
