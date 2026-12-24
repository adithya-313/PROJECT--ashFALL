# File: decisions/money_trace.py
# Purpose: Follow a victim's money through one bank's ledger, payment by payment, under two allocation rules at once.
#          Pure logic: it reads rows through a small reader interface and never writes anything.
"""
What this file does
    Money has no marks on it. When stolen money lands in an account that already holds other money, somebody has to
    decide which rupees leave first. The two usual rules are both computed here, for every payment:

    fifo           First in, first out: money leaves in the order it arrived.
    proportional   Every payment carries the victim's share of the balance at that moment.

    Worked example. An account holds 1,000. The victim's 3,000 arrives, so the balance is 4,000. Then 2,000 leaves.
    fifo: the first 1,000 to leave is the old money, so the payment carries 1,000 of the victim's money.
    proportional: 3,000 / 4,000 of every rupee is the victim's, so the payment carries 1,500.

How the walk works
    Accounts that hold the victim's money are "open". The walk always handles the earliest unread row of all open
    accounts, so an account that receives the money twice, or gets it back in a circle, is handled in true time
    order. A payment to another account of this bank opens that account. The walk stops at five places:

    refunded       it went back to the victim. Scammers do this to win trust before they ask for more. The victim's
                   own account must never be followed or held
    other_bank     the money left this bank; only a hold request can follow it
    shop           goods were bought, so the shopkeeper earned it
    cash_out       cash was taken out at an ATM or a branch; it cannot be held
    not_followed   a limit of config/money_tracer.yaml was reached, or the part was under one rupee

What always holds
    Under each rule, every paise of the disputed amount is counted exactly once: still present in an account, or in
    one of the five stops. walk_money checks this itself and raises when it is not so.

Inside one payment
    When a payment carries both the victim's and other money, the victim's part counts as arriving first in the next
    account. A hold request carries only amounts, so the next bank could not know any finer order.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

from core.config_validator import load_yaml

__all__ = [
    "Amounts",
    "FIFO",
    "LedgerGap",
    "LedgerReader",
    "Movement",
    "PROPORTIONAL",
    "TraceHop",
    "TraceResult",
    "TraceSeed",
    "TracePolicy",
    "TracedAccount",
    "load_trace_policy",
    "order_by_balance",
    "walk_money",
]

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
TRACER_CONFIG_PATH: Path = REPO_ROOT / "config" / "money_tracer.yaml"

FIFO: str = "fifo"
PROPORTIONAL: str = "proportional"

CREDIT: str = "credit"
DEBIT: str = "debit"
CASH_OUT: str = "cash_out"

#: Where a payment that carries the victim's money went.
TO_ACCOUNT: str = "account"
TO_OTHER_BANK: str = "other_bank"
TO_SHOP: str = "shop"
TO_NOT_FOLLOWED: str = "not_followed"
TO_VICTIM: str = "refunded"
STOP_KINDS: tuple[str, ...] = (TO_VICTIM, TO_OTHER_BANK, TO_SHOP, CASH_OUT, TO_NOT_FOLLOWED)

SHOP_TYPE: str = "shop"


class LedgerGap(ValueError):
    """The bank's rows do not add up (a payment is missing or a balance cannot be explained), so no amount is safe."""


@dataclass(frozen=True)
class Amounts:
    """
    Purpose:
        One quantity of the victim's money, in paise, under both rules.

    Constraints:
        Whole paise, never negative. The two numbers describe the same payment; they are never added together.
    """

    fifo: int = 0
    proportional: int = 0

    def __add__(self, other: Amounts) -> Amounts:
        """Adds rule by rule."""
        return Amounts(self.fifo + other.fifo, self.proportional + other.proportional)

    def under(self, rule: str) -> int:
        """The amount under one named rule."""
        if rule not in (FIFO, PROPORTIONAL):
            raise ValueError(f"unknown allocation rule {rule!r}")
        return self.fifo if rule == FIFO else self.proportional


NOTHING: Amounts = Amounts()


@dataclass(frozen=True)
class Movement:
    """
    Purpose:
        One successful row of an account's ledger: money in, money out, or cash taken out.

    Fields:
        at: Event time of the row.
        kind: "credit", "debit" or "cash_out".
        ref: The payment_id, or the withdrawal id for cash. transfer_id is never used: split payments share it.
        amount_paise: The amount moved.
        balance_after_paise: The balance the bank recorded after the row, or None when it recorded none.
        other_account: The account on the other side when it is at this same bank, otherwise None.
        other_bank_id: The bank on the other side of a payment, or None for cash.
        payee_is_shop: For a payment, whether this bank sees the payee as a shop.
    """

    at: datetime
    kind: str
    ref: str
    amount_paise: int
    balance_after_paise: int | None
    other_account: str | None = None
    other_bank_id: str | None = None
    payee_is_shop: bool = False

    @property
    def signed_paise(self) -> int:
        """The change of the balance: positive for a credit, negative otherwise."""
        return self.amount_paise if self.kind == CREDIT else -self.amount_paise


class LedgerReader(Protocol):
    """What the walk needs from a ledger: decisions/trace_ledger.py reads Postgres, tests use rows in memory."""

    async def movements(self, account_id: str, since: datetime) -> list[Movement]:
        """Every successful row of the account from since up to the trace's own moment, in ledger order."""

    async def account_type(self, account_id: str) -> str:
        """What the bank sees the account as: "person" or "shop"."""


@dataclass(frozen=True)
class TracePolicy:
    """The four settings of config/money_tracer.yaml."""

    hold_rule: str
    max_hops: int
    max_accounts: int
    min_followed_paise: int


@dataclass(frozen=True)
class TraceSeed:
    """
    Purpose:
        One disputed payment, where the walk starts.

    Fields:
        payment_id: The payment the victim (or the sending bank) named.
        at: When it arrived.
        amount_paise: The whole payment.
        traced: How much of it is the victim's money. All of it for the victim's own payment, a part of it when a
            sending bank passed on a mixed payment.
        from_account: The sender when it is at this bank, otherwise None.
        to_account: The receiver when it is at this bank, otherwise None.
        to_bank_id: The receiver's bank.
        depth: How many payments away from the victim this one is: 1 for the victim's own payment. A bank that got a
            hold request goes on counting where the other bank stopped, so money sent back and forth between two
            banks still reaches the limit.
    """

    payment_id: str
    at: datetime
    amount_paise: int
    traced: Amounts
    from_account: str | None
    to_account: str | None
    to_bank_id: str
    depth: int = 1


@dataclass(frozen=True)
class TraceHop:
    """
    Purpose:
        One payment or withdrawal that carried some of the victim's money.

    Fields:
        depth: 1 for the victim's own payment, 2 for the next one, and so on.
        kind: "account" when it opened or reached an account that is followed, otherwise one of STOP_KINDS.
        traced: The victim's part of amount_paise, under both rules.
        note: Why the walk stopped here, for a "not_followed" hop. Empty otherwise.
    """

    ref: str
    at: datetime
    depth: int
    kind: str
    amount_paise: int
    traced: Amounts
    from_account: str | None
    to_account: str | None
    to_bank_id: str | None
    note: str = ""


@dataclass(frozen=True)
class TracedAccount:
    """
    Purpose:
        One account of this bank the victim's money reached, and how much of it is there now.

    Fields:
        depth: The smallest number of payments between the victim and this account.
        received: All of the victim's money that ever arrived. A circle counts again each time it comes back.
        present: What is still in the account.
        balance_paise: The account's whole balance at the trace's moment.
        last_traced_at: When the victim's money last arrived.
    """

    account_id: str
    account_type: str
    depth: int
    received: Amounts
    present: Amounts
    balance_paise: int
    first_traced_at: datetime
    last_traced_at: datetime


@dataclass(frozen=True)
class TraceResult:
    """
    Purpose:
        The finished walk.

    Fields:
        accounts: Ranked: most of the victim's money first under the hold rule, then the most recent arrival.
        hops: In time order.
        disputed: The money the walk started with.
        stopped: How much ended at each of STOP_KINDS.
    """

    accounts: tuple[TracedAccount, ...]
    hops: tuple[TraceHop, ...]
    disputed: Amounts
    stopped: dict[str, Amounts]

    @property
    def present(self) -> Amounts:
        """The victim's money still in accounts of this bank."""
        return sum((account.present for account in self.accounts), NOTHING)


def load_trace_policy(path: Path = TRACER_CONFIG_PATH) -> TracePolicy:
    """
    Purpose:
        Reads and checks config/money_tracer.yaml.

    Side effects / errors:
        Reads the file. Raises ValueError naming the entry that is missing or out of range; True and False are
        refused as numbers.
    """
    data = load_yaml(path)

    def value_of(name: str) -> object:
        """The value of one labelled entry, or None when the entry is absent."""
        entry = data.get(name) if isinstance(data, dict) else None
        return entry.get("value") if isinstance(entry, dict) else None

    def positive(name: str) -> int:
        """A whole number of at least 1."""
        value = value_of(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{path}: {name}.value must be a whole number of at least 1, got {value!r}")
        return value

    hold_rule = value_of("hold_rule")
    if hold_rule not in (FIFO, PROPORTIONAL):
        raise ValueError(f"{path}: hold_rule.value must be '{FIFO}' or '{PROPORTIONAL}', got {hold_rule!r}")
    return TracePolicy(str(hold_rule), positive("max_hops"), positive("max_accounts"), positive("min_followed_paise"))


def order_by_balance(rows: Sequence[Movement], balance_before: int | None) -> list[Movement]:
    """
    Purpose:
        Puts rows into the order the bank booked them. Event times are whole minutes, so a payment in and a payment
        out can share one, and their order changes who gets which rupee.

    Inputs:
        rows: Rows of one account, already sorted by time.
        balance_before: The recorded balance before the first row, or None when the bank has no earlier row.

    Key logic:
        Every row says what the balance was after it, so it also says what it was before it. Within one minute the
        next row is the one whose "before" equals the balance reached so far. When no row fits (a balance was not
        recorded), credits go first, so an account never seems to spend money it did not have.

    Returns:
        The same rows in ledger order.

    Constraints:
        O(n) for distinct times; O(k squared) for k rows inside one minute.
    """
    ordered: list[Movement] = []
    running = balance_before
    position = 0
    while position < len(rows):
        end = position
        while end < len(rows) and rows[end].at == rows[position].at:
            end += 1
        waiting = sorted(rows[position:end], key=lambda row: row.kind != CREDIT)
        position = end
        if running is None:
            running = _first_balance(waiting)
        while waiting:
            fitting = next((row for row in waiting if _balance_before(row) == running), waiting[0])
            waiting.remove(fitting)
            ordered.append(fitting)
            running = fitting.balance_after_paise
    return ordered


def _balance_before(row: Movement) -> int | None:
    """The balance just before a row, worked back from the recorded balance after it."""
    return None if row.balance_after_paise is None else row.balance_after_paise - row.signed_paise


def _first_balance(rows: Sequence[Movement]) -> int | None:
    """The one balance that some row starts from and no row leads to: where a minute with no earlier row began."""
    reached = {row.balance_after_paise for row in rows}
    return next((_balance_before(row) for row in rows if _balance_before(row) not in reached), _balance_before(rows[0]))


@dataclass
class _OpenAccount:
    """
    One account while the walk is inside it. parcels holds the fifo view: each deposit as [victim's part, other
    part], oldest first. proportional holds the victim's money under the other rule. balance is the sum of all.
    """

    account_id: str
    account_type: str
    depth: int
    first_traced_at: datetime
    last_traced_at: datetime
    balance: int
    rows: deque[Movement]
    parcels: deque[list[int]]
    proportional: int = 0
    received: Amounts = NOTHING

    def put_in(self, amount: int, traced: Amounts) -> None:
        """Adds one deposit, of which traced is the victim's money."""
        self.parcels.append([traced.fifo, amount - traced.fifo])
        self.proportional += traced.proportional
        self.balance += amount

    def take_out(self, amount: int) -> Amounts:
        """
        Removes amount and returns the victim's part of it under both rules. The proportional part is rounded down to
        whole paise; the rest stays in the account and leaves with a later payment, so nothing is lost by rounding.
        """
        if amount > self.balance:
            raise LedgerGap(f"account {self.account_id} pays {amount} paise but its rows only explain {self.balance}")
        proportional = self.proportional * amount // self.balance
        fifo = 0
        left = amount
        while left > 0:
            parcel = self.parcels[0]
            victim_part = min(left, parcel[0])
            other_part = min(left - victim_part, parcel[1])
            parcel[0] -= victim_part
            parcel[1] -= other_part
            fifo += victim_part
            left -= victim_part + other_part
            if parcel == [0, 0]:
                self.parcels.popleft()
        self.balance -= amount
        self.proportional -= proportional
        return Amounts(fifo, proportional)

    @property
    def present(self) -> Amounts:
        """The victim's money still here."""
        return Amounts(sum(parcel[0] for parcel in self.parcels), self.proportional)


class _Walk:
    """The state of one walk: the open accounts, the money between two accounts, and what was recorded so far."""

    def __init__(self, reader: LedgerReader, bank_id: str, policy: TracePolicy, victims: frozenset[str]) -> None:
        """Starts with no open account."""
        self.victims = victims
        self.reader = reader
        self.bank_id = bank_id
        self.policy = policy
        self.accounts: dict[str, _OpenAccount] = {}
        #: Money that left its sender but whose credit row has not been read yet, by payment_id.
        self.in_flight: dict[str, tuple[Amounts, int]] = {}
        self.hops: list[TraceHop] = []
        self.stopped: dict[str, Amounts] = {kind: NOTHING for kind in STOP_KINDS}

    def stop(self, hop: TraceHop) -> None:
        """Records a hop where the walk ends."""
        self.hops.append(hop)
        self.stopped[hop.kind] += hop.traced

    async def start(self, seed: TraceSeed) -> None:
        """Begins with one disputed payment. The named receiver is followed even when it is a shop: it is accused."""
        if seed.to_account is None:
            if seed.to_bank_id == self.bank_id:
                raise LedgerGap(f"payment {seed.payment_id} stayed in this bank, but no account received it")
            self.stop(
                TraceHop(seed.payment_id, seed.at, seed.depth, TO_OTHER_BANK, seed.amount_paise, seed.traced,
                         seed.from_account, None, seed.to_bank_id)
            )
            return
        if seed.to_account in self.victims:
            self.stop(
                TraceHop(seed.payment_id, seed.at, seed.depth, TO_VICTIM, seed.amount_paise, seed.traced,
                         seed.from_account, seed.to_account, seed.to_bank_id)
            )
            return
        await self.pass_on(seed.payment_id, seed.at, seed.amount_paise, seed.traced, seed.from_account,
                           seed.to_account, seed.depth)

    async def pass_on(
        self, ref: str, at: datetime, amount: int, traced: Amounts, sender: str | None, receiver: str, depth: int
    ) -> None:
        """Hands the money to an account of this bank, opening it when it is new."""
        self.hops.append(TraceHop(ref, at, depth, TO_ACCOUNT, amount, traced, sender, receiver, self.bank_id))
        self.in_flight[ref] = (traced, depth)
        if receiver not in self.accounts:
            await self.open_account(receiver, ref, at, depth)

    async def open_account(self, account_id: str, ref: str, at: datetime, depth: int) -> None:
        """Reads an account's rows from the disputed credit on. Money already there counts as the first deposit."""
        rows = await self.reader.movements(account_id, at)
        start = next((i for i, row in enumerate(rows) if row.kind == CREDIT and row.ref == ref), None)
        if start is None:
            raise LedgerGap(f"account {account_id} has no credit row for payment {ref}")
        balance = _balance_before(rows[start])
        if balance is None or balance < 0:
            raise LedgerGap(f"payment {ref} has no usable balance on account {account_id}")
        self.accounts[account_id] = _OpenAccount(
            account_id=account_id,
            account_type=await self.reader.account_type(account_id),
            depth=depth,
            first_traced_at=at,
            last_traced_at=at,
            balance=balance,
            rows=deque(rows[start:]),
            parcels=deque([[0, balance]] if balance else []),
        )

    def next_account(self) -> _OpenAccount | None:
        """
        The open account whose next row comes first. Within one minute, a credit from an account of this bank that
        carries nothing yet waits until every other row of that minute is read, because the victim's money may still
        be on its way to its sender.
        """
        waiting = [account for account in self.accounts.values() if account.rows]
        if not waiting:
            return None

        def order(account: _OpenAccount) -> tuple[datetime, bool, str]:
            """Time first, then rows that wait for nothing, then the name so that every run is the same."""
            row = account.rows[0]
            may_carry_later = row.kind == CREDIT and row.other_account is not None and row.ref not in self.in_flight
            return row.at, may_carry_later, account.account_id

        return min(waiting, key=order)

    def is_early(self, seeds: deque[TraceSeed], account: _OpenAccount | None) -> bool:
        """True when the next disputed payment happened no later than the next unread row."""
        return bool(seeds) and (account is None or seeds[0].at <= account.rows[0].at)

    async def read_row(self, account: _OpenAccount) -> None:
        """Books the next row of an account and follows the victim's money when the row carries some."""
        row = account.rows.popleft()
        if row.kind == CREDIT:
            traced, depth = self.in_flight.pop(row.ref, (NOTHING, account.depth))
            account.put_in(row.amount_paise, traced)
            if traced != NOTHING:
                account.received += traced
                account.last_traced_at = row.at
                account.depth = min(account.depth, depth)
            return
        traced = account.take_out(row.amount_paise)
        if traced != NOTHING:
            await self.follow(account, row, traced)

    async def follow(self, account: _OpenAccount, row: Movement, traced: Amounts) -> None:
        """Decides where money that left an account went, and either hands it on or stops there."""
        depth = account.depth + 1
        kind, note = self.destination(row, traced, depth)
        if kind == TO_ACCOUNT:
            assert row.other_account is not None
            await self.pass_on(row.ref, row.at, row.amount_paise, traced, account.account_id, row.other_account, depth)
            return
        self.stop(
            TraceHop(row.ref, row.at, depth, kind, row.amount_paise, traced, account.account_id, row.other_account,
                     row.other_bank_id, note)
        )

    def destination(self, row: Movement, traced: Amounts, depth: int) -> tuple[str, str]:
        """
        Names where a payment went. An account that is already open is always followed: its rows are being read, so
        leaving the money out would make its own sums wrong. That also covers a shop the victim named.
        """
        if row.kind == CASH_OUT:
            return CASH_OUT, ""
        if row.other_account in self.victims:
            return TO_VICTIM, ""
        if row.other_account in self.accounts:
            return TO_ACCOUNT, ""
        if row.payee_is_shop:
            return TO_SHOP, ""
        if max(traced.fifo, traced.proportional) < self.policy.min_followed_paise:
            return TO_NOT_FOLLOWED, "under the smallest amount that is followed"
        if depth > self.policy.max_hops:
            return TO_NOT_FOLLOWED, f"more than {self.policy.max_hops} payments away from the victim"
        if row.other_bank_id != self.bank_id:
            return TO_OTHER_BANK, ""
        if row.other_account is None:
            raise LedgerGap(f"payment {row.ref} stayed in this bank, but no account received it")
        if len(self.accounts) >= self.policy.max_accounts:
            return TO_NOT_FOLLOWED, f"more than {self.policy.max_accounts} accounts"
        return TO_ACCOUNT, ""


async def walk_money(
    reader: LedgerReader,
    bank_id: str,
    seeds: Sequence[TraceSeed],
    policy: TracePolicy,
    victims: frozenset[str] = frozenset(),
) -> TraceResult:
    """
    Purpose:
        Follows the disputed payments through this bank's ledger up to the reader's moment.

    Inputs:
        reader: The ledger, already limited to one bank and one moment.
        bank_id: This bank.
        seeds: The disputed payments, at least one.
        policy: The hold rule and the limits.
        victims: The victim's own accounts at this bank, when the seeds do not name them. The sender of a disputed
            payment is always one of them.

    Key logic:
        1. Take whichever comes first: the next disputed payment, or the next unread row of an open account.
        2. Book it, and follow the victim's part of every payment that leaves.
        3. When no row is left, check that every paise is counted once under both rules.

    Returns:
        The hops in time order, the accounts ranked for a hold, and the amounts that ended elsewhere.

    Side effects / errors:
        Reads only. Raises ValueError without seeds, and LedgerGap when the rows do not add up.

    Constraints:
        O(r x a) for r rows read and a open accounts; both are limited by the policy.
    """
    if not seeds:
        raise ValueError("a trace needs at least one disputed payment")
    senders = frozenset(seed.from_account for seed in seeds if seed.from_account is not None and seed.depth == 1)
    walk = _Walk(reader, bank_id, policy, victims | senders)
    unstarted = deque(sorted(seeds, key=lambda seed: (seed.at, seed.payment_id)))
    while True:
        account = walk.next_account()
        if walk.is_early(unstarted, account):
            await walk.start(unstarted.popleft())
        elif account is not None:
            await walk.read_row(account)
        else:
            break

    disputed = sum((seed.traced for seed in seeds), NOTHING)
    result = TraceResult(_rank(walk, policy.hold_rule), tuple(walk.hops), disputed, walk.stopped)
    counted = sum(result.stopped.values(), result.present)
    if walk.in_flight or counted != disputed:
        raise LedgerGap(f"counted {counted} of {disputed}; {len(walk.in_flight)} payments never arrived")
    return result


def _rank(walk: _Walk, hold_rule: str) -> tuple[TracedAccount, ...]:
    """The accounts, most likely to hold the money first."""
    accounts = [
        TracedAccount(
            account.account_id, account.account_type, account.depth, account.received, account.present,
            account.balance, account.first_traced_at, account.last_traced_at,
        )
        for account in walk.accounts.values()
    ]

    def order(account: TracedAccount) -> tuple[int, float, str]:
        """Most money first, then the latest arrival, then the name so that ties are the same in every run."""
        return -account.present.under(hold_rule), -account.last_traced_at.timestamp(), account.account_id

    return tuple(sorted(accounts, key=order))
