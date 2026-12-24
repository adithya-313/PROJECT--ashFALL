# File: evaluation/recovery_curve.py
# Purpose: Measure how much stolen money can still be held when a victim complains sooner or later, for the money
#          tracer and for Level 13's one-hop forwarding, on the test worlds. Every number is SIMULATED.
"""
WHAT: For each victim complaint of a finished world the same question is asked at several delays: had the victim
complained this long after the last payment, how much could have been held? Two methods answer it.

    one_hop   Level 13's baseline. The bank of the reported account holds what is there. For the rest it asks for one
              more hold, at the receiver of the newest payment out, and stops.
    tracer    Level 23. The bank follows the victim's money through its own ledger at once, holds it wherever it is,
              and asks the next bank for every payment that left, which does the same.

WHY IT IS FAIR: Both methods get the same complaints, the same moment, and the same Level 13 draws for the first
request: its delay, and whether the bank acts at all (N3). Every later request has a delay of its own, drawn from the
same ranges. A complaint counts only when even the longest delay ends inside the world, so every point of the curve is
about the same victims.

TWO NUMBERS PER METHOD: held is every rupee the method keeps in an account for this complaint. own is the part of it
that is the victim's own money under the hold rule. The pre-registered measure (config/evaluation.yaml,
money_held_and_returned) counts victim money, so own is the measure and held is shown beside it. They differ for the
baseline: it holds any balance up to the reported amount, which can be another victim's money or the mule's salary.
A rupee is held once: complaints are handled in the order they land, and what an earlier one holds is no longer free.

WHAT IT LEAVES OUT: The world is finished and does not react. A hold would have stopped later payments; that is not
counted for either method. Every lawful hold is assumed to be placed unless the bank misses it, so the curve shows
what tracing can reach, not what the action chooser would decide.

CRYPTO (issue G2): the world has no crypto exchange. A gang's crypto collector is an ordinary account at which the
money simply rests, so both methods can hold it there. A real collector would turn it into crypto and it would be gone.
The part held at collectors is therefore counted a second time on its own (at_collectors), so a reader can leave it out.

HELD IS NOT RETURNED (issue L3): held money is money that can no longer leave. The returned share is a separate number:
the held money times the world's own drawn share of held money that victims get back.

Test worlds are read once, for this result. Nothing is tuned on them.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from core.event_clock import world_minute_to_ist
from decisions.money_trace import (
    CASH_OUT,
    TO_OTHER_BANK,
    TO_SHOP,
    TO_VICTIM,
    Amounts,
    TraceHop,
    TracePolicy,
    TraceSeed,
    load_trace_policy,
    walk_money,
)
from evaluation.ledger_in_memory import MemoryLedger, ledgers_from_feed
from nationalsim.hold_flow import (
    HoldRequest,
    OutgoingTransfer,
    classify_hold_outcome,
    compute_hold_latency,
    decide_one_hop_forwarding,
)
from scripts.build_level_16_datasets import plan_blocks
from world.bank_feed import project_run
from world.bank_feed_config import load_bank_feed_config
from world.config_reader import draw_in_range, get_parameter_entry
from world.hold_replay import load_hold_configuration
from world.interactive_records import InteractiveWorldOutput
from world.label_builder import build_label_events
from world.sampled_world import run_sampled_world
from world.world_configs import read_world_configs
from world.world_sampler import load_sampler_config

__all__ = ["DELAYS_MINUTES", "Case", "CaseResult", "HoldDraws", "curve_point", "follow_with_tracer", "hold_one_hop"]

HOUR: int = 60
DAY: int = 24 * HOUR
#: From a victim who calls at once to the 15 days that make recovery hard (config/world_ranges.yaml, issue L1).
DELAYS_MINUTES: tuple[int, ...] = (0, 30, HOUR, 3 * HOUR, 6 * HOUR, 12 * HOUR, DAY, 3 * DAY, 7 * DAY, 15 * DAY)
#: Keeps these draws apart from every other random stream of a world.
RECOVERY_SALT: int = 23005

#: The 120 test worlds of Levels 17 to 21 (docs/handoff/level_18a1b.md).
TEST_BLOCKS: tuple[int, ...] = (1, 2, 3)
SAMPLER_SEED: int = 1
PRESET: str = "small"
#: The role the hidden truth gives a gang's crypto collector account (world/cash_out.py).
COLLECTOR_ROLE: str = "cash_out"
#: How many worlds keep their own sums in the result, so a showcase can run them again and compare to the paisa.
WORLDS_KEPT: int = 3


@dataclass(frozen=True)
class HoldDraws:
    """
    Purpose:
        The luck of one complaint, drawn once and used at every delay and by both methods.

    Fields:
        minutes: Processing minutes of each successive hold request, before bank and night factors.
        uniforms: For each request, one number that decides whether the bank acts and one for reaching 1930.
        missed_share, unreachable_share, unreachable_minutes: The world's Level 13 values for this complaint.
    """

    minutes: tuple[float, ...]
    uniforms: tuple[tuple[float, float], ...]
    missed_share: float
    unreachable_share: float
    unreachable_minutes: float


@dataclass(frozen=True)
class Case:
    """
    Purpose:
        One complaint with everything needed to ask the question at any delay.

    Fields:
        ledgers: Every bank's ledger. Each method reads only the ledger of the bank that acts.
        bank_factors: How slow each bank is.
        seeds: The disputed payments, as the reported account's bank sees them.
        account_id, bank_id: The reported account.
        victim_id, victim_bank_id: Whoever complained. Money on this account is not a recovery, for either method.
        collectors: The gangs' crypto collector accounts (hidden truth), only used to count, never to decide.
    """

    ledgers: dict[str, MemoryLedger]
    bank_factors: dict[str, float]
    hold_config: dict[str, Any]
    seeds: tuple[TraceSeed, ...]
    account_id: str
    bank_id: str
    victim_id: str
    victim_bank_id: str
    draws: HoldDraws
    collectors: frozenset[str] = frozenset()

    def victims_at(self, bank_id: str) -> frozenset[str]:
        """The victim's account, for the victim's own bank only."""
        return frozenset({self.victim_id}) if bank_id == self.victim_bank_id else frozenset()

    @property
    def stolen_paise(self) -> int:
        """The disputed amount."""
        return sum(seed.amount_paise for seed in self.seeds)

    def lands_at(self, bank_id: str, sent_at: datetime, request: int) -> datetime | None:
        """When the request-th hold request of this complaint reaches a bank, or None when the bank never acts."""
        number = min(request, len(self.draws.minutes) - 1)
        acts, reaches = self.draws.uniforms[number]
        if acts < self.draws.missed_share:
            return None
        minutes = compute_hold_latency(
            base_latency_minutes=self.draws.minutes[number],
            bank_hold_delay_factor=self.bank_factors[bank_id],
            arrival_dt=sent_at,
            night_hours=self.hold_config["night_hours"],
            night_multiplier=self.hold_config["night_multiplier"],
            weekend_multiplier=self.hold_config["weekend_multiplier"],
            # Only the victim has to get through to 1930. Later requests go from bank to bank.
            u_unreachable=reaches if request == 0 else 1.0,
            unreachable_share=self.draws.unreachable_share,
            unreachable_extra_delay_minutes=self.draws.unreachable_minutes,
        )
        return sent_at + timedelta(minutes=minutes)


@dataclass(frozen=True)
class CaseResult:
    """
    What one method holds for one complaint, how much of it is the victim's own, and where the rest went.
    collector_paise is the part of own_paise that is held at a crypto collector.
    """

    held_paise: int
    own_paise: int
    cash_out_paise: int = 0
    shop_paise: int = 0
    refunded_paise: int = 0
    collector_paise: int = 0


class HeldBook:
    """What one method already holds on each account, so that no rupee is held for two complaints."""

    def __init__(self) -> None:
        """Nothing is held yet."""
        self.held: dict[tuple[str, str], int] = {}

    def hold(self, bank_id: str, account_id: str, wanted: int, balance: int) -> int:
        """Holds up to wanted of the free balance and returns how much that was."""
        key = (bank_id, account_id)
        amount = classify_hold_outcome(
            max(0, balance - self.held.get(key, 0)), wanted, account_id, 0, missed=False
        ).held_amount_paise
        self.held[key] = self.held.get(key, 0) + amount
        return amount


async def _traced_on(case: Case, bank_id: str, moment: datetime, seeds: list[TraceSeed], policy: TracePolicy,
                     account_id: str) -> tuple[int, list[TraceHop]]:
    """How much of the victim's own money is on an account at a moment, and the hops the walk found."""
    result = await walk_money(case.ledgers[bank_id].at(moment), bank_id, seeds, policy, case.victims_at(bank_id))
    present = {account.account_id: account.present.under(policy.hold_rule) for account in result.accounts}
    return present.get(account_id, 0), list(result.hops)


async def hold_one_hop(case: Case, complained_at: datetime, policy: TracePolicy, book: HeldBook) -> CaseResult:
    """
    Purpose:
        Level 13's baseline: hold at the reported account, then once more at the receiver of the newest payment out.

    Key logic:
        The forwarding rule itself is Level 13's decide_one_hop_forwarding, not a copy of it.
    """
    lands = case.lands_at(case.bank_id, complained_at, 0)
    if lands is None:
        return CaseResult(0, 0)
    ledger = case.ledgers[case.bank_id]
    held = book.hold(case.bank_id, case.account_id, case.stolen_paise, ledger.balance_at(case.account_id, lands))
    traced, hops = await _traced_on(case, case.bank_id, lands, list(case.seeds), policy, case.account_id)
    own = min(held, traced)
    at_collector = own if case.account_id in case.collectors else 0
    banks = sorted(case.ledgers)
    rows = ledger.at(lands).visible(case.account_id)
    # The rule compares minutes only to find the newest payment. The ledger's own order is finer, so it is used.
    transfers = [
        OutgoingTransfer(row.ref, case.account_id, "", banks.index(row.other_bank_id), row.amount_paise, number)
        for number, row in enumerate(rows)
        if row.kind == "debit" and row.other_bank_id is not None
    ]
    request = HoldRequest("complaint", case.seeds[0].payment_id, 0, case.account_id, case.stolen_paise, len(rows))
    outcome = classify_hold_outcome(held, case.stolen_paise, case.account_id, 0, missed=False)
    forwarded = decide_one_hop_forwarding(request, outcome, transfers)
    if forwarded is None:
        return CaseResult(held, own, collector_paise=at_collector)
    next_bank = banks[forwarded.receiving_bank_index]
    next_lands = case.lands_at(next_bank, lands, 1)
    receiver = case.ledgers[next_bank].receiver_of(forwarded.payment_id)
    if next_lands is None or receiver in case.victims_at(next_bank):
        return CaseResult(held, own, collector_paise=at_collector)
    balance = case.ledgers[next_bank].balance_at(receiver, next_lands)
    second = book.hold(next_bank, receiver, forwarded.amount_paise, balance)
    hop = next((hop for hop in hops if hop.ref == forwarded.payment_id), None)
    if hop is not None and hop.traced.under(policy.hold_rule) > 0:
        seed = TraceSeed(hop.ref, hop.at, hop.amount_paise, hop.traced, None, receiver, next_bank, hop.depth)
        second_own = min(second, (await _traced_on(case, next_bank, next_lands, [seed], policy, receiver))[0])
        own += second_own
        at_collector += second_own if receiver in case.collectors else 0
    return CaseResult(held + second, own, collector_paise=at_collector)


async def follow_with_tracer(
    case: Case, complained_at: datetime, policy: TracePolicy, book: HeldBook
) -> CaseResult:
    """
    Purpose:
        Level 23: the walk at the reported bank, then at every bank the money left for.

    Returns:
        The victim's money still present when each bank looked, and the parts that had become cash or goods.
    """
    lands = case.lands_at(case.bank_id, complained_at, 0)
    waiting = [] if lands is None else [(case.bank_id, lands, list(case.seeds), 0)]
    held = cash = shop = refunded = at_collector = 0
    while waiting:
        bank_id, moment, seeds, request = waiting.pop()
        ledger = case.ledgers[bank_id].at(moment)
        result = await walk_money(ledger, bank_id, seeds, policy, case.victims_at(bank_id))
        for account in result.accounts:
            traced = account.present.under(policy.hold_rule)
            if traced > 0:
                amount = book.hold(bank_id, account.account_id, traced, account.balance_paise)
                held += amount
                at_collector += amount if account.account_id in case.collectors else 0
        cash += result.stopped[CASH_OUT].under(policy.hold_rule)
        shop += result.stopped[TO_SHOP].under(policy.hold_rule)
        refunded += result.stopped[TO_VICTIM].under(policy.hold_rule)
        for hop in result.hops:
            if hop.kind != TO_OTHER_BANK or hop.traced.under(policy.hold_rule) == 0:
                continue
            assert hop.to_bank_id is not None
            next_lands = case.lands_at(hop.to_bank_id, moment, request + 1)
            if next_lands is None:
                continue
            receiver = case.ledgers[hop.to_bank_id].receiver_of(hop.ref)
            seed = TraceSeed(hop.ref, hop.at, hop.amount_paise, hop.traced, None, receiver, hop.to_bank_id, hop.depth)
            waiting.append((hop.to_bank_id, next_lands, [seed], request + 1))
    return CaseResult(held, held, cash, shop, refunded, at_collector)


def _draws_of_complaint(ranges: dict[str, Any], split: str, rng: np.random.Generator, requests: int) -> HoldDraws:
    """Draws one complaint's luck from the world's own ranges."""

    def draw(name: str) -> float:
        """One value of a named range."""
        return float(draw_in_range(get_parameter_entry(ranges, name), rng, split, name))

    return HoldDraws(
        minutes=tuple(draw("hold_latency_minutes") for _ in range(requests)),
        uniforms=tuple((float(rng.uniform()), float(rng.uniform())) for _ in range(requests)),
        missed_share=draw("hold_missed_share"),
        unreachable_share=draw("share_of_victims_unable_to_reach_1930_first_try"),
        unreachable_minutes=draw("unreachable_1930_extra_delay_minutes"),
    )


def cases_of_world(output: InteractiveWorldOutput, seed: int, max_hops: int) -> tuple[list[Case], int, float]:
    """
    Purpose:
        Turns the complaints of a finished world into cases.

    Returns:
        The cases, how many complaints were too late in the world for the longest delay, and the world's share of
        held money that victims get back.
    """
    labels = build_label_events(output)
    ledgers = ledgers_from_feed(project_run(output, labels))
    bank_ids = load_bank_feed_config().bank_ids_by_index
    factors = {bank_ids[bank.bank_index]: bank.hold_delay_factor for bank in output.world.banks}
    ranges = output.effective_config["world_configs"]["world_ranges"]
    split = output.effective_config["settings"]["range_name"]
    rng = np.random.default_rng(np.random.SeedSequence([seed, RECOVERY_SALT]))
    returned_share = float(
        draw_in_range(get_parameter_entry(ranges, "share_of_held_money_returned_to_victims"), rng, split,
                      "share_of_held_money_returned_to_victims")
    )
    start: date = output.plan.clock.start_date
    world_end = world_minute_to_ist(output.plan.n_days * DAY, start)
    hold_config = load_hold_configuration()
    collectors = frozenset(role.account_id for role in output.result.truth.roles if role.role == COLLECTOR_ROLE)
    cases: list[Case] = []
    too_late_in_world = 0
    for label in labels:
        draws = _draws_of_complaint(ranges, split, rng, max_hops)
        bank_id = bank_ids[label.reported_bank_index]
        seeds = tuple(
            TraceSeed(row.ref, row.at, row.amount_paise, Amounts(row.amount_paise, row.amount_paise), None,
                      label.reported_account, bank_id)
            for row in ledgers[bank_id].rows.get(label.reported_account, [])
            if row.kind == "credit" and row.ref in label.payment_ids
        )
        if not seeds or max(seed.at for seed in seeds) + timedelta(minutes=max(DELAYS_MINUTES)) > world_end:
            too_late_in_world += 1
            continue
        cases.append(
            Case(ledgers, factors, hold_config, seeds, label.reported_account, bank_id, label.complainant_account,
                 bank_ids[label.complainant_bank_index], draws, collectors)
        )
    return cases, too_late_in_world, returned_share


@dataclass
class WorldPoint:
    """The sums of one world at one delay, in paise."""

    stolen: int = 0
    one_hop_held: int = 0
    one_hop_own: int = 0
    tracer_held: int = 0
    cash_out: int = 0
    shop: int = 0
    refunded: int = 0
    one_hop_at_collectors: int = 0
    tracer_at_collectors: int = 0


async def measure_world(cases: Sequence[Case], policy: TracePolicy) -> dict[int, WorldPoint]:
    """Asks both methods about every case at every delay."""
    points = {delay: WorldPoint() for delay in DELAYS_MINUTES}
    for delay, point in points.items():
        one_hop_book, tracer_book = HeldBook(), HeldBook()
        moments = [(max(seed.at for seed in case.seeds) + timedelta(minutes=delay), case) for case in cases]
        # Both methods serve the complaints in the same order: when they reach the bank.
        moments.sort(key=lambda item: item[1].lands_at(item[1].bank_id, item[0], 0) or item[0])
        for complained_at, case in moments:
            one_hop = await hold_one_hop(case, complained_at, policy, one_hop_book)
            traced = await follow_with_tracer(case, complained_at, policy, tracer_book)
            point.stolen += case.stolen_paise
            point.one_hop_held += one_hop.held_paise
            point.one_hop_own += one_hop.own_paise
            point.tracer_held += traced.held_paise
            point.cash_out += traced.cash_out_paise
            point.shop += traced.shop_paise
            point.refunded += traced.refunded_paise
            point.one_hop_at_collectors += one_hop.collector_paise
            point.tracer_at_collectors += traced.collector_paise
    return points


def curve_point(delay: int, worlds: Sequence[tuple[WorldPoint, float]], rng: np.random.Generator) -> dict[str, Any]:
    """
    Purpose:
        One point of the curve over all worlds, as shares of the stolen money.

    Inputs:
        worlds: Each world's sums at this delay with its share of held money that is returned.

    Key logic:
        The range is a 95% bootstrap over whole worlds, because complaints of one world are not independent. The
        gain is resampled as a pair, so luck that both methods share cancels out.
    """
    stolen: Any = np.array([point.stolen for point, _ in worlds], dtype=float)
    returned = np.array([share for _, share in worlds])
    any_money = np.array([point.one_hop_held for point, _ in worlds], dtype=float)
    held = {
        "one_hop": np.array([point.one_hop_own for point, _ in worlds], dtype=float),
        "tracer": np.array([point.tracer_held for point, _ in worlds], dtype=float),
    }
    at_collectors = {
        "one_hop": np.array([point.one_hop_at_collectors for point, _ in worlds], dtype=float),
        "tracer": np.array([point.tracer_at_collectors for point, _ in worlds], dtype=float),
    }
    picks: Any = rng.integers(0, len(worlds), size=(2000, len(worlds)))
    totals = stolen[picks].sum(axis=1)

    def interval(values: Any) -> list[float]:
        """The 95% range of a pooled share."""
        return [round(float(q), 4) for q in np.percentile(values[picks].sum(axis=1) / totals, [2.5, 97.5])]

    def share(values: Any) -> float:
        """The pooled share of the stolen money."""
        return round(float(values.sum() / stolen.sum()), 4)

    return {
        "delay_minutes": delay,
        "stolen_paise": int(stolen.sum()),
        **{
            method: {
                "held_paise": int(values.sum()),
                "held_share": share(values),
                "held_share_95": interval(values),
                "returned_share": share(values * returned),
                "at_collectors_share": share(at_collectors[method]),
            }
            for method, values in held.items()
        },
        "gain": share(held["tracer"] - held["one_hop"]),
        "gain_95": interval(held["tracer"] - held["one_hop"]),
        # The gain when money at crypto collectors counts as gone, for both methods.
        "gain_without_collectors": share(
            held["tracer"] - at_collectors["tracer"] - held["one_hop"] + at_collectors["one_hop"]
        ),
        "gain_without_collectors_95": interval(
            held["tracer"] - at_collectors["tracer"] - held["one_hop"] + at_collectors["one_hop"]
        ),
        # Everything the baseline holds, with money that is not this victim's.
        "one_hop_any_money_share": share(any_money),
        "gone_as_cash_share": share(np.array([point.cash_out for point, _ in worlds], dtype=float)),
        "gone_as_goods_share": share(np.array([point.shop for point, _ in worlds], dtype=float)),
        "refunded_share": share(np.array([point.refunded for point, _ in worlds], dtype=float)),
    }


async def run(worlds: int | None = None) -> dict[str, Any]:
    """Runs the test worlds and returns the whole result document. worlds limits their number, for a quick look."""
    policy = load_trace_policy()
    sampler = load_sampler_config()
    ranges = read_world_configs().world_ranges
    specs = plan_blocks({"test": list(TEST_BLOCKS)}, SAMPLER_SEED, sampler, ranges)["test"][:worlds]
    by_delay: dict[int, list[tuple[WorldPoint, float]]] = {delay: [] for delay in DELAYS_MINUTES}
    complaints = left_out = 0
    first_worlds: list[dict[str, Any]] = []
    for spec in specs:
        output = run_sampled_world(spec, PRESET, None, sampler, "level-23-recovery")
        cases, too_late_in_world, returned_share = cases_of_world(output, spec.seed, policy.max_hops)
        complaints += len(cases)
        left_out += too_late_in_world
        points = await measure_world(cases, policy)
        if cases:
            for delay, point in points.items():
                by_delay[delay].append((point, returned_share))
        if len(first_worlds) < WORLDS_KEPT:
            sums = [{"delay_minutes": delay, **asdict(point)} for delay, point in points.items()]
            first_worlds.append({"world_id": spec.world_id, "complaints": len(cases), "sums": sums})
    rng = np.random.default_rng(RECOVERY_SALT)
    return {
        "simulated": True,
        "split": "test",
        "worlds": len(specs),
        "worlds_with_complaints": len(by_delay[0]),
        "complaints": complaints,
        "complaints_too_late_in_the_world": left_out,
        "policy": asdict(policy),
        "first_worlds": first_worlds,
        "points": [curve_point(delay, sums, rng) for delay, sums in by_delay.items()],
    }


def main() -> None:
    """Command line: writes the result to a JSON file and prints one line per delay."""
    parser = argparse.ArgumentParser(description="Recovery against complaint delay on the test worlds (SIMULATED).")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=None)
    arguments = parser.parse_args()
    document = asyncio.run(run(arguments.worlds))
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    for point in document["points"]:
        print(
            f"{point['delay_minutes']:>6} min  one hop {point['one_hop']['held_share']:.1%}  "
            f"(any money {point['one_hop_any_money_share']:.1%})  "
            f"tracer {point['tracer']['held_share']:.1%}  gain {point['gain']:.1%} {point['gain_95']}  "
            f"at collectors {point['one_hop']['at_collectors_share']:.1%} / "
            f"{point['tracer']['at_collectors_share']:.1%}  without them {point['gain_without_collectors_95']}  "
            f"cash {point['gone_as_cash_share']:.1%}  goods {point['gone_as_goods_share']:.1%}  "
            f"refunded {point['refunded_share']:.1%}"
        )


if __name__ == "__main__":
    main()
