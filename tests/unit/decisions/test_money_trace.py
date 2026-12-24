# File: tests/unit/decisions/test_money_trace.py
# Purpose: Prove that the victim's money is followed exactly. Every chain here is built by hand and its amounts are
#          worked out in the comments, under both allocation rules. The last test compares the walk with a second,
#          deliberately simple model that marks every single paisa.

import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from decisions.money_trace import (
    Amounts,
    LedgerGap,
    Movement,
    TracePolicy,
    TraceResult,
    TraceSeed,
    load_trace_policy,
    order_by_balance,
    walk_money,
)
from evaluation.ledger_in_memory import MemoryLedger

pytestmark = pytest.mark.anyio

BANK = "bank_0"
OTHER = "bank_1"
START = datetime(2026, 9, 10, 10, 0, tzinfo=timezone.utc)
#: No limit gets in the way, and one paisa is still followed.
OPEN_POLICY = TracePolicy(hold_rule="fifo", max_hops=50, max_accounts=50, min_followed_paise=1)


class Book:
    """Books payments at one bank by hand and keeps each account's balance, so tests state only what happened."""

    def __init__(self, opening: dict[str, int], shops: tuple[str, ...] = ()) -> None:
        """opening is each account's balance before the first payment."""
        self.balance = dict(opening)
        self.shops = shops
        self.rows: dict[str, list[Movement]] = {name: [] for name in opening}

    def add(
        self, name: str, minute: int, kind: str, ref: str, amount: int, other: str | None, bank: str | None
    ) -> None:
        """Books one row."""
        self.balance[name] += amount if kind == "credit" else -amount
        payee = name if kind == "credit" else other
        self.rows[name].append(
            Movement(START + timedelta(minutes=minute), kind, ref, amount, self.balance[name], other, bank,
                     payee in self.shops)
        )

    def pay(self, minute: int, ref: str, sender: str, receiver: str, amount: int) -> None:
        """A payment between two accounts of this bank."""
        self.add(sender, minute, "debit", ref, amount, receiver, BANK)
        self.add(receiver, minute, "credit", ref, amount, sender, BANK)

    def pay_in(self, minute: int, ref: str, receiver: str, amount: int) -> None:
        """A payment that arrives from another bank."""
        self.add(receiver, minute, "credit", ref, amount, None, OTHER)

    def pay_away(self, minute: int, ref: str, sender: str, amount: int) -> None:
        """A payment to another bank."""
        self.add(sender, minute, "debit", ref, amount, None, OTHER)

    def withdraw(self, minute: int, ref: str, name: str, amount: int) -> None:
        """Cash at an ATM."""
        self.add(name, minute, "cash_out", ref, amount, None, None)

    async def trace(self, *refs: str, policy: TracePolicy = OPEN_POLICY) -> TraceResult:
        """Traces the named incoming payments, all of whose money is the victim's."""
        seeds = []
        for ref in refs:
            credits = ((name, row) for name, rows in self.rows.items() for row in rows if row.kind == "credit")
            name, row = next((name, row) for name, row in credits if row.ref == ref)
            whole = Amounts(row.amount_paise, row.amount_paise)
            seeds.append(TraceSeed(ref, row.at, row.amount_paise, whole, row.other_account, name, BANK))
        types = {shop: "shop" for shop in self.shops}
        return await walk_money(MemoryLedger(self.rows, types), BANK, seeds, policy)


def carried(result: TraceResult, ref: str) -> tuple[int, int]:
    """The victim's part of one payment: (fifo, proportional)."""
    hop = next(hop for hop in result.hops if hop.ref == ref)
    return hop.traced.fifo, hop.traced.proportional


def still_there(result: TraceResult) -> dict[str, tuple[int, int]]:
    """The victim's money present in each account: (fifo, proportional)."""
    return {a.account_id: (a.present.fifo, a.present.proportional) for a in result.accounts}


async def test_old_money_leaves_first_under_fifo_and_mixes_under_proportional() -> None:
    """The worked example of the module: 1,000 old, 3,000 stolen, 2,000 paid on."""
    book = Book({"a": 1000, "b": 0})
    book.pay_in(0, "theft", "a", 3000)
    book.pay(10, "next", "a", "b", 2000)
    result = await book.trace("theft")
    # fifo: 1,000 old + 1,000 stolen. proportional: 2,000 x 3,000 / 4,000 = 1,500.
    assert carried(result, "next") == (1000, 1500)
    assert still_there(result) == {"a": (2000, 1500), "b": (1000, 1500)}
    assert [a.account_id for a in result.accounts] == ["a", "b"]


async def test_split_then_merge() -> None:
    """a splits the money to b and c, and both pay d, which already had 500."""
    book = Book({"a": 0, "b": 100, "c": 0, "d": 500})
    book.pay_in(0, "theft", "a", 1000)
    book.pay(1, "to-b", "a", "b", 600)
    book.pay(2, "to-c", "a", "c", 400)
    book.pay(3, "b-d", "b", "d", 350)  # b holds 100 old + 600 stolen: fifo 250, proportional 350 x 600 / 700 = 300
    book.pay(4, "c-d", "c", "d", 400)  # all stolen
    book.pay(5, "out", "d", "a", 800)  # d holds 500 old, then (250 of 350), then 400 of 400
    result = await book.trace("theft")
    assert carried(result, "b-d") == (250, 300)
    assert carried(result, "c-d") == (400, 400)
    # fifo: 500 old, then 250 stolen, then 50 of b-d's other money. proportional: 800 x 700 / 1,250 = 448.
    assert carried(result, "out") == (250, 448)
    assert still_there(result) == {"a": (250, 448), "b": (350, 300), "c": (0, 0), "d": (400, 252)}


async def test_a_circle_counts_the_money_once() -> None:
    """a pays b, b pays a back, and a pays on. The money is never counted twice."""
    book = Book({"a": 0, "b": 200, "c": 0})
    book.pay_in(0, "theft", "a", 1000)
    book.pay(1, "there", "a", "b", 1000)
    book.pay(2, "back", "b", "a", 600)  # fifo 200 old + 400 stolen; proportional 600 x 1,000 / 1,200 = 500
    book.pay(3, "on", "a", "c", 300)  # a holds [400 stolen, 200 other]; proportional 300 x 500 / 600 = 250
    result = await book.trace("theft")
    assert carried(result, "back") == (400, 500)
    assert carried(result, "on") == (300, 250)
    assert still_there(result) == {"a": (100, 250), "b": (600, 500), "c": (300, 250)}
    first = next(a for a in result.accounts if a.account_id == "a")
    assert (first.depth, first.received) == (1, Amounts(1400, 1500))


async def test_partial_withdrawal_is_not_recoverable_and_the_rest_stays() -> None:
    """300 old and 700 stolen; 500 is withdrawn at an ATM."""
    book = Book({"a": 300})
    book.pay_in(0, "theft", "a", 700)
    book.withdraw(5, "atm-1", "a", 500)
    result = await book.trace("theft")
    assert carried(result, "atm-1") == (200, 350)
    assert result.stopped["cash_out"] == Amounts(200, 350)
    assert still_there(result) == {"a": (500, 350)}


async def test_the_walk_stops_at_a_shop_but_not_at_the_shop_the_victim_named() -> None:
    """A jeweller who sold goods keeps the money; a fake shop the victim paid is followed like anybody else."""
    book = Book({"fake-shop": 0, "jeweller": 9000, "b": 0}, shops=("fake-shop", "jeweller"))
    book.pay_in(0, "theft", "fake-shop", 1000)
    book.pay(1, "gold", "fake-shop", "jeweller", 700)
    book.pay(2, "rent", "jeweller", "b", 5000)
    result = await book.trace("theft")
    assert result.stopped["shop"] == Amounts(700, 700)
    assert still_there(result) == {"fake-shop": (300, 300)}
    assert result.accounts[0].account_type == "shop"
    assert [hop.ref for hop in result.hops] == ["theft", "gold"]


async def test_money_that_leaves_the_bank_stops_with_the_other_bank_named() -> None:
    """Only the other bank can follow it further."""
    book = Book({"a": 500})
    book.pay_in(0, "theft", "a", 1000)
    book.pay_away(3, "away", "a", 900)
    result = await book.trace("theft")
    hop = result.hops[-1]
    assert (hop.kind, hop.to_bank_id, hop.to_account, hop.depth) == ("other_bank", OTHER, None, 2)
    assert hop.traced == Amounts(400, 600)


async def test_split_legs_are_kept_apart_by_payment_id() -> None:
    """Two legs of one split transfer reach the same account in the same minute with the same amount."""
    book = Book({"a": 0, "b": 0})
    book.pay_in(0, "theft", "a", 1000)
    book.pay(1, "leg-1", "a", "b", 500)
    book.pay(1, "leg-2", "a", "b", 500)
    result = await book.trace("theft")
    assert [hop.ref for hop in result.hops] == ["theft", "leg-1", "leg-2"]
    assert still_there(result) == {"b": (1000, 1000), "a": (0, 0)}


async def test_two_disputed_payments_of_one_complaint() -> None:
    """The victim paid twice; the second payment arrives after the first has partly left."""
    book = Book({"a": 0, "b": 0})
    book.pay_in(0, "first", "a", 1000)
    book.pay(5, "next", "a", "b", 800)
    book.pay_in(9, "second", "a", 400)
    result = await book.trace("first", "second")
    assert result.disputed == Amounts(1400, 1400)
    assert still_there(result) == {"b": (800, 800), "a": (600, 600)}


async def test_equal_minutes_are_put_in_the_order_the_balances_prove() -> None:
    """In one minute a pays b, and b pays c. The rows are handed over in the wrong order."""
    book = Book({"a": 0, "b": 0, "c": 0})
    book.pay_in(0, "theft", "a", 1000)
    book.pay(0, "a-b", "a", "b", 1000)
    book.pay(0, "b-c", "b", "c", 1000)
    for rows in book.rows.values():
        rows.reverse()
    result = await book.trace("theft")
    assert still_there(result) == {"c": (1000, 1000), "a": (0, 0), "b": (0, 0)}


async def test_a_payment_booked_just_before_the_theft_in_the_same_minute_carries_nothing() -> None:
    """a spends its own 500, then the theft arrives. Only the balances show which came first."""
    book = Book({"a": 500})
    book.pay_away(0, "own-money", "a", 500)
    book.pay_in(0, "theft", "a", 1000)
    result = await book.trace("theft")
    assert [hop.ref for hop in result.hops] == ["theft"]
    assert still_there(result) == {"a": (1000, 1000)}


async def test_money_reaching_an_open_account_through_a_new_one_in_the_same_minute() -> None:
    """z is only opened in minute 5, and pays the already open a in that same minute."""
    book = Book({"b": 0, "a": 0, "z": 0})
    book.pay_in(0, "theft", "b", 1000)
    book.pay(1, "b-a", "b", "a", 400)
    book.pay(5, "b-z", "b", "z", 600)
    book.pay(5, "z-a", "z", "a", 600)
    result = await book.trace("theft")
    assert still_there(result)["a"] == (1000, 1000)


async def test_limits_report_the_money_as_not_followed() -> None:
    """Each limit stops the walk with its own reason, and the money still counts."""
    book = Book({"a": 0, "b": 0, "c": 0})
    book.pay_in(0, "theft", "a", 1000)
    book.pay(1, "a-b", "a", "b", 900)
    book.pay(2, "b-c", "b", "c", 500)
    hops = await book.trace("theft", policy=TracePolicy("fifo", 2, 50, 1))
    accounts = await book.trace("theft", policy=TracePolicy("fifo", 50, 2, 1))
    small = await book.trace("theft", policy=TracePolicy("fifo", 50, 50, 501))
    for result, words in ((hops, "2 payments away"), (accounts, "2 accounts"), (small, "smallest amount")):
        assert result.stopped["not_followed"] == Amounts(500, 500)
        assert words in result.hops[-1].note


async def test_the_ranking_follows_the_hold_rule_then_the_latest_arrival() -> None:
    """a keeps more under fifo, b more under proportional; equal amounts are ordered by the later arrival."""
    book = Book({"a": 1000, "b": 0, "c": 0})
    book.pay_in(0, "theft", "a", 1000)
    book.pay(1, "a-b", "a", "b", 1100)  # fifo 100, proportional 550
    fifo = await book.trace("theft")
    proportional = await book.trace("theft", policy=TracePolicy("proportional", 50, 50, 1))
    assert [a.account_id for a in fifo.accounts] == ["a", "b"]
    assert [a.account_id for a in proportional.accounts] == ["b", "a"]
    tie = Book({"a": 0, "b": 0})
    tie.pay_in(0, "theft", "a", 1000)
    tie.pay(1, "half", "a", "b", 500)
    assert [a.account_id for a in (await tie.trace("theft")).accounts] == ["b", "a"]


async def test_rows_that_do_not_add_up_are_refused() -> None:
    """A payment out that the known rows cannot explain means a row is missing, so no amount would be safe."""
    book = Book({"a": 0})
    book.pay_in(0, "theft", "a", 1000)
    book.balance["a"] += 5000  # a credit the bank never sent
    book.pay_away(1, "away", "a", 4000)
    with pytest.raises(LedgerGap, match="only explain 1000"):
        await book.trace("theft")


async def test_an_unrecorded_balance_is_refused_not_guessed() -> None:
    """Without the balance before the theft nobody knows how much old money leaves first."""
    row = Movement(START, "credit", "theft", 1000, None, None, OTHER)
    seed = TraceSeed("theft", START, 1000, Amounts(1000, 1000), None, "a", BANK)
    with pytest.raises(LedgerGap, match="no usable balance"):
        await walk_money(MemoryLedger({"a": [row]}, {}), BANK, [seed], OPEN_POLICY)
    with pytest.raises(LedgerGap, match="no credit row"):
        await walk_money(MemoryLedger({}, {}), BANK, [seed], OPEN_POLICY)
    with pytest.raises(ValueError, match="at least one"):
        await walk_money(MemoryLedger({}, {}), BANK, [], OPEN_POLICY)


def test_order_by_balance_without_recorded_balances_puts_credits_first() -> None:
    """An account never seems to spend money it did not have."""
    out = Movement(START, "debit", "out", 10, None)
    into = Movement(START, "credit", "in", 10, None)
    assert [row.ref for row in order_by_balance([out, into], None)] == ["in", "out"]


def test_the_committed_policy_is_read_and_bad_values_are_refused(tmp_path: Path) -> None:
    """The four settings, and one bad value for each."""
    assert load_trace_policy() == TracePolicy("fifo", 10, 500, 100)
    good = {"hold_rule": "fifo", "max_hops": 10, "max_accounts": 500, "min_followed_paise": 100}
    bad_values = (("hold_rule", "lifo"), ("max_hops", 0), ("max_accounts", "true"), ("min_followed_paise", 1.5))
    for name, bad in bad_values:
        path = tmp_path / f"{name}.yaml"
        path.write_text("".join(f"{k}: {{value: {v}}}\n" for k, v in {**good, name: bad}.items()), encoding="utf-8")
        with pytest.raises(ValueError, match=name):
            load_trace_policy(path)


def paisa_by_paisa(opening: dict[str, int], payments: list[tuple[str, str | None, int]], theft: int) -> dict[str, int]:
    """
    A second model of fifo with nothing in common with the walk: every paisa is one list entry, True when it is the
    victim's. Inside one payment the victim's paise are put first, the rule the module states.
    """
    purse = {name: [False] * amount for name, amount in opening.items()}
    purse["a"] += [True] * theft
    for sender, receiver, amount in payments:
        moved, purse[sender] = purse[sender][:amount], purse[sender][amount:]
        if receiver is not None:
            purse[receiver] += sorted(moved, reverse=True)
    return {name: sum(coins) for name, coins in purse.items()}


@pytest.mark.parametrize("seed", range(40))
async def test_random_ledgers_agree_with_the_paisa_by_paisa_model(seed: int) -> None:
    """Forty random ledgers with circles, merges, splits and cash."""
    rng = random.Random(seed)
    names = ["a", "b", "c", "d"]
    opening = {name: rng.randrange(0, 60) for name in names}
    book = Book(opening)
    theft = rng.randrange(1, 120)
    book.pay_in(0, "theft", "a", theft)
    payments: list[tuple[str, str | None, int]] = []
    for number in range(40):
        holders = [name for name in names if book.balance[name] > 0]
        if not holders:
            break
        sender = rng.choice(holders)
        amount = rng.randrange(1, book.balance[sender] + 1)
        others = [name for name in names if name != sender]
        receiver = None if rng.random() < 0.05 else rng.choice(others)
        payments.append((sender, receiver, amount))
        # One payment a minute: with ties the true order of two accounts cannot always be known.
        if receiver is None:
            book.withdraw(number + 1, f"p{number}", sender, amount)
        else:
            book.pay(number + 1, f"p{number}", sender, receiver, amount)
    result = await book.trace("theft")
    expected = paisa_by_paisa(opening, payments, theft)
    found = {name: amounts[0] for name, amounts in still_there(result).items()}
    assert {name: found.get(name, 0) for name in names} == expected
    total = result.present + result.stopped["cash_out"]
    assert total == Amounts(theft, theft)
