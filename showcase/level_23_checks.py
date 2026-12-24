# File: showcase/level_23_checks.py
# Purpose: The six Level 23 showcase checks: a complaint followed across two hops and a second bank, amounts that can be
#          worked out on paper, cash that is not recoverable, a lost connection, recovery against delay, and a shop.
"""
WHAT: Each check_23_N function is one showcase check. The ledgers are hand-built and SIMULATED; everything that reads
them is the real system: the walk, the store with row-level security, the action chooser, and the national hold desk.

WHY: Level 23 promises exact amounts under two rules, holds at other banks without seeing their accounts, a trace that
survives a lost connection without asking twice, and no lien on a genuine shop.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import asyncpg
import fakeredis
import numpy as np

from core.config_validator import load_yaml
from core.event_clock import IST
from decisions.trace_store import StoredTrace, run_trace
from evaluation.ledger_in_memory import LedgerBook
from evaluation.recovery_curve import WORLDS_KEPT, run
from nationalsim.hold_desk import Latency
from nationalsim.hold_flow import compute_hold_latency
from showcase.framework import CheckOutcome
from showcase.level_23_banks import START, THEFT, Banks, fragile_session, ref, sita_books
from world.config_reader import draw_in_range, get_parameter_entry, read_world_ranges
from world.hold_replay import load_hold_configuration

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
RECOVERY_PATH: Path = REPO_ROOT / "reports" / "level_23" / "recovery.json"
EDGE_CASE_PATH: Path = REPO_ROOT / "scenarios" / "edge_cases" / "08-trace_outage_mid_trace.yaml"
RUPEE: int = 100


def setting(name: str) -> Any:
    """Returns the value of one showcase setting from config/showcase_level_23.yaml."""
    return load_yaml(REPO_ROOT / "config" / "showcase_level_23.yaml")["showcase_level_23"][name]["value"]


def require(condition: bool, message: str) -> None:
    """Fails the running check with a plain message when its condition does not hold."""
    if not condition:
        raise ValueError(message)


def rupees(paise: int) -> str:
    """An amount for people: Rs 12,000, with paise only when there are any."""
    whole, rest = divmod(paise, RUPEE)
    return f"Rs {whole:,}" + (f".{rest:02d}" if rest else "")


@asynccontextmanager
async def empty_banks(workspace: Any) -> AsyncIterator[Banks]:
    """Three empty banks in the showcase's throwaway schema."""
    async with asyncpg.create_pool(
        workspace.dsn, min_size=1, max_size=4, server_settings={"search_path": workspace.schema_name}
    ) as pool:
        banks = Banks(workspace.connection, pool, fakeredis.FakeRedis())
        await banks.clear()
        yield banks


async def load_all(banks: Banks, books: list[LedgerBook]) -> None:
    """Stores the ledgers. Every account that is not the victim or a shop gets the risk score of a likely mule."""
    for book in books:
        scores = {
            account: setting("genuine_score" if account == "sita" or account in book.shops else "mule_score")
            for account in book.rows
        }
        await banks.load(book, scores)


async def traces_by_bank(banks: Banks) -> dict[str, StoredTrace]:
    """The one trace every bank has after a settled complaint."""
    rows = await banks.rows("SELECT bank_id, id FROM traces ORDER BY id")
    return {row["bank_id"]: await banks.trace(row["bank_id"], row["id"]) for row in rows}


def still_present(trace: StoredTrace, rule: str = "fifo") -> dict[str, int]:
    """The victim's money on each account of a finished trace."""
    assert trace.result is not None
    return {account["account_id"]: account["present"][f"{rule}_paise"] for account in trace.result["accounts"]}


def stopped(trace: StoredTrace, kind: str, rule: str = "fifo") -> int:
    """How much of the victim's money ended in one way."""
    assert trace.result is not None
    return int(trace.result["stopped"][kind][f"{rule}_paise"])


def _hop_amount(traces: dict[str, StoredTrace], payment: str) -> str:
    """The label of one arrow: the victim's part of a payment under both rules."""
    for trace in traces.values():
        assert trace.result is not None
        for hop in trace.result["hops"]:
            if hop["ref"] == ref(payment):
                fifo, share = hop["traced"]["fifo_paise"], hop["traced"]["proportional_paise"]
                return rupees(fifo) if fifo == share else f"{fifo // RUPEE:,} / {share // RUPEE:,}"
    raise ValueError(f"no trace contains {payment}")


async def check_23_1(workspace: Any) -> CheckOutcome:
    """
    23-1 normal: Sita's Rs 50,000 is followed from her bank to a mule at bank_1, on to a second mule there and to a
    third at bank_2. Each bank traces only its own ledger, and every rupee still present is held.
    """
    async with empty_banks(workspace) as banks:
        await load_all(banks, sita_books())
        await banks.complain()
        await banks.settle()
        traces = await traces_by_bank(banks)
        holds = await banks.rows("SELECT bank_id, to_bank_id, status, held_paise FROM trace_holds ORDER BY id")
        liens = await banks.rows(
            "SELECT account_id, amount_paise FROM actions WHERE status = 'active' ORDER BY account_id"
        )
    require(set(traces) == {"bank_0", "bank_1", "bank_2"}, f"traces ran at {sorted(traces)}")
    present = {**still_present(traces["bank_1"]), **still_present(traces["bank_2"])}
    # The first mule had Rs 2,000 of its own, which left first. So Rs 23,000 of the 25,000 it sent on is Sita's.
    expected = {"mule-1": 1_200_000, "mule-2": 2_300_000, "mule-3": 1_000_000}
    require(present == expected, f"present {present}, expected {expected}")
    cash = stopped(traces["bank_2"], "cash_out")
    require(sum(present.values()) + cash == 5_000_000, "the parts do not add up to the stolen Rs 50,000")
    require({lien["account_id"]: lien["amount_paise"] for lien in liens} == expected, f"liens {liens}")
    require([hold["status"] for hold in holds] == ["applied", "applied"], f"hold answers {holds}")
    foreign = {hop["to_account"] for hop in (traces["bank_0"].result or {})["hops"]}
    require(foreign == {None}, "Sita's bank learned an account number of another bank")

    chart = {
        "type": "money_graph",
        "title": "SIMULATED: Sita's money. Arrows: her part of the payment, FIFO / proportional, in rupees",
        "columns": ["bank_0 (Sita's bank)", "bank_1", "bank_2", "gone"],
        "nodes": [
            {"id": "sita", "column": 0, "row": 0, "title": "sita", "note": "victim"},
            {"id": "mule-1", "column": 1, "row": 0, "title": "mule-1", "note": f"holds {rupees(present['mule-1'])}"},
            {"id": "mule-2", "column": 1, "row": 1, "title": "mule-2", "note": f"holds {rupees(present['mule-2'])}"},
            {"id": "mule-3", "column": 2, "row": 0, "title": "mule-3", "note": f"holds {rupees(present['mule-3'])}"},
            {"id": "cash", "column": 3, "row": 0, "title": "ATM cash", "note": "not recoverable"},
        ],
        "edges": [
            {"from": "sita", "to": "mule-1", "label": _hop_amount(traces, "theft")},
            {"from": "mule-1", "to": "mule-2", "label": _hop_amount(traces, "onward")},
            {"from": "mule-1", "to": "mule-3", "label": _hop_amount(traces, "across")},
            {"from": "mule-3", "to": "cash", "label": _hop_amount(traces, "w-1")},
        ],
    }
    held = sum(present.values())
    return CheckOutcome(
        key_number=f"{rupees(held)} of Rs 50,000 held at 3 accounts of 2 banks",
        evidence={
            "SIMULATED": True,
            "present_fifo_paise": present,
            "present_proportional_paise": {
                **still_present(traces["bank_1"], "proportional"), **still_present(traces["bank_2"], "proportional"),
            },
            "cash_out_paise": cash,
            "hold_requests": [f"{hold['bank_id']} -> {hold['to_bank_id']}: {hold['status']}" for hold in holds],
        },
        chart=chart,
    )


def puzzle_book(theft: str = THEFT, tag: str = "") -> LedgerBook:
    """
    One bank, amounts in rupees. a has 10,000 of its own and receives 40,000 stolen.

        split    a pays 20,000 to b and 20,000 to c
        merge    b and c each pay their 20,000 to d
        cycle    d pays 10,000 back to a
        partial  d withdraws 15,000 at an ATM

    theft and tag rename the payments, so the same puzzle can stand beside another story in one database.
    """
    book = LedgerBook(START, {"a": 1_000_000, "b": 0, "c": 0, "d": 0}, bank="bank_1")
    book.pay_in(0, theft, "a", 4_000_000, "bank_0")
    book.pay(1, ref(tag + "split-1"), "a", "b", 2_000_000)
    book.pay(2, ref(tag + "split-2"), "a", "c", 2_000_000)
    book.pay(3, ref(tag + "merge-1"), "b", "d", 2_000_000)
    book.pay(4, ref(tag + "merge-2"), "c", "d", 2_000_000)
    book.pay(5, ref(tag + "cycle"), "d", "a", 1_000_000)
    book.withdraw(6, ref(tag + "partial"), "d", 1_500_000)
    return book


#: Worked out on paper. FIFO: a's own 10,000 leave first, so split-1 carries 10,000 and split-2 20,000 of the stolen
#: money; inside a mixed payment the victim's part counts first, so the cycle carries 10,000, and of the cash 10,000
#: are b's clean half and 5,000 stolen. Proportional: four fifths of a are stolen, and so of every payment after it.
PUZZLE_HOPS: dict[str, tuple[int, int]] = {
    "split-1": (10_000, 16_000),
    "split-2": (20_000, 16_000),
    "merge-1": (10_000, 16_000),
    "merge-2": (20_000, 16_000),
    "cycle": (10_000, 8_000),
    "partial": (5_000, 12_000),
}
PUZZLE_PRESENT: dict[str, tuple[int, int]] = {"a": (20_000, 16_000), "b": (0, 0), "c": (0, 0), "d": (15_000, 12_000)}


async def check_23_2(workspace: Any) -> CheckOutcome:
    """23-2 edge: a split, a merge, a cycle and a partial withdrawal give exactly the amounts worked out on paper."""
    async with empty_banks(workspace) as banks:
        await load_all(banks, [puzzle_book()])
        await banks.complain("bank_1")
        await banks.settle()
        trace = (await traces_by_bank(banks))["bank_1"]
    assert trace.result is not None

    def pair(amounts: dict[str, int]) -> tuple[float, float]:
        """An amount under both rules, in rupees."""
        return amounts["fifo_paise"] / RUPEE, amounts["proportional_paise"] / RUPEE

    hops = {hop["ref"].split("-", 1)[1]: pair(hop["traced"]) for hop in trace.result["hops"] if hop["ref"] != THEFT}
    present = {account["account_id"]: pair(account["present"]) for account in trace.result["accounts"]}
    require(hops == PUZZLE_HOPS, f"hops {hops}, expected {PUZZLE_HOPS}")
    require(present == PUZZLE_PRESENT, f"present {present}, expected {PUZZLE_PRESENT}")
    for rule in (0, 1):
        total = sum(amounts[rule] for amounts in present.values()) + hops["partial"][rule]
        require(total == 40_000, f"the parts add up to {total}, not to the stolen Rs 40,000")
    return CheckOutcome(
        key_number=f"{len(hops)} payments and {len(present)} accounts exact under both rules",
        evidence={"SIMULATED": True, "columns": "FIFO, proportional (rupees)", "hops": hops, "still_present": present},
    )


async def check_23_3(workspace: Any) -> CheckOutcome:
    """23-3 edge: money that was withdrawn at an ATM is reported as not recoverable, and nothing is held for it."""
    amount = 3_000_000
    async with empty_banks(workspace) as banks:
        home = LedgerBook(START, {"sita": amount}, bank="bank_0")
        home.pay_away(0, THEFT, "sita", amount, "bank_1")
        away = LedgerBook(START, {"mule-1": 0}, bank="bank_1")
        away.pay_in(0, THEFT, "mule-1", amount, "bank_0")
        away.withdraw(30, ref("w-1"), "mule-1", amount)
        await load_all(banks, [home, away])
        await banks.complain()
        await banks.settle()
        trace = (await traces_by_bank(banks))["bank_1"]
        hold = (await banks.rows("SELECT status, held_paise FROM trace_holds"))[0]
        actions = await banks.rows("SELECT id FROM actions")
    cash = (stopped(trace, "cash_out"), stopped(trace, "cash_out", "proportional"))
    require(cash == (amount, amount), f"cash_out {cash}, expected the whole {amount} under both rules")
    require(still_present(trace) == {"mule-1": 0}, "money that left as cash is still shown as present")
    require(hold == {"status": "too_late", "held_paise": 0}, f"the answer was {hold}")
    require(actions == [], "an action was taken although nothing was left to hold")
    return CheckOutcome(
        key_number=f"{rupees(amount)} not recoverable, 0 held",
        evidence={"SIMULATED": True, "not_recoverable_paise": amount, "answer_to_the_victims_bank": hold["status"]},
    )


async def check_23_4(workspace: Any) -> CheckOutcome:
    """
    23-4 negative: Postgres ends the connection before every query of a trace in turn. The trace resumes each time, and
    in the end there is one lien per account and one hold request, exactly as without any outage.
    """
    case = load_yaml(EDGE_CASE_PATH)
    require(case["name"] == "trace_outage_mid_trace" and case["active_from_level"] == 23, "the edge case moved")
    async with empty_banks(workspace) as banks:
        await load_all(banks, [sita_books()[1]])
        trace_id = await banks.complain("bank_1")
        cuts, state = 0, ""
        while state != "complete":
            session, left = fragile_session(banks, "bank_1", cuts + 1)
            state = await run_trace(session, "bank_1", trace_id, banks.policy, banks.desk.follow_up)
            require(state in ("interrupted", "complete"), f"after a cut the trace was {state}")
            if left[0] <= 0:
                cuts += 1
            else:
                require(state == "complete", "the trace stopped although its connection was never cut")
            require(cuts < setting("most_cuts"), "the trace never finished")
        counts = (
            await banks.rows(
                "SELECT (SELECT count(*) FROM trace_holds) AS holds, (SELECT count(*) FROM actions) AS liens, "
                "(SELECT count(*) FROM national_outbox) AS messages, (SELECT attempts FROM traces) AS attempts"
            )
        )[0]
        trace = await banks.trace("bank_1", trace_id)
    require(cuts >= setting("fewest_cuts"), f"only {cuts} cuts reached the trace; it was hardly tested")
    require((counts["holds"], counts["liens"], counts["messages"]) == (1, 2, 1), f"after {cuts} cuts: {counts}")
    require(still_present(trace) == {"mule-1": 1_200_000, "mule-2": 2_300_000}, "the resumed trace differs")
    return CheckOutcome(
        key_number=f"{cuts} lost connections, 1 hold request, 0 duplicates",
        evidence={"SIMULATED": True, "edge_case": case["name"], "connections_cut": cuts, **counts},
    )


async def check_23_5(workspace: Any) -> CheckOutcome:
    """
    23-5 results: money held against how long the victim waited, tracer beside the one-hop baseline, on the 120 test
    worlds. The committed result is used, and its first worlds are run again and must match to the paisa.
    """
    del workspace
    document = json.loads(RECOVERY_PATH.read_text(encoding="utf-8"))
    again = await run(WORLDS_KEPT)
    require(document["split"] == "test" and document["worlds"] == setting("test_worlds"), "not the 120 test worlds")
    require(again["first_worlds"] == document["first_worlds"], "the first worlds no longer give the committed sums")
    require(again["policy"] == document["policy"], "the tracer's settings changed since the measurement")
    points = {point["delay_minutes"]: point for point in document["points"]}
    day = 24 * 60
    first, last = points[0], points[15 * day]
    require(last["gain_95"][0] > 0, "at 15 days the tracer is not clearly better than one hop")
    require(last["gain_without_collectors_95"][0] > 0, "the gain rests on money at crypto collectors")
    require(all(point["tracer"]["returned_share"] <= point["tracer"]["held_share"] for point in points.values()),
            "more money was returned than held")
    clear = min(delay for delay in points if all(points[d]["gain_95"][0] > 0 for d in points if d >= delay))
    series = [
        {"name": name, "points": [[delay / day, round(point[method]["held_share"] * 100, 1)]
                                  for delay, point in points.items()]}
        for method, name in (("tracer", "held: money tracer"), ("one_hop", "held: one hop (Level 13)"))
    ]
    series.append({"name": "returned: money tracer", "points": [
        [delay / day, round(point["tracer"]["returned_share"] * 100, 1)] for delay, point in points.items()]})
    return CheckOutcome(
        key_number=f"15 days: {last['tracer']['held_share']:.1%} held, one hop {last['one_hop']['held_share']:.1%}",
        evidence={
            "SIMULATED": True,
            "worlds": document["worlds"],
            "complaints": document["complaints"],
            "worlds_run_again_now": [world["world_id"] for world in again["first_worlds"]],
            "at_once": f"tracer {first['tracer']['held_share']:.1%}, one hop {first['one_hop']['held_share']:.1%}, "
                       f"95% range of the gain {first['gain_95']}",
            "gain_is_clear_from": f"{clear / 60:g} hours after the last stolen payment",
            "one_hop_with_money_of_others_after_15_days": f"{last['one_hop_any_money_share']:.1%}",
            "crypto_collectors": "the world has no crypto exchange, so money rests at a gang's collector and looks "
                                 f"holdable; without it the 15-day gain is {last['gain_without_collectors']:.1%}, "
                                 f"95% range {last['gain_without_collectors_95']} (issue 23-1)",
            "picture": "reports/level_23/recovery.png",
        },
        chart={"type": "scatter", "title": "SIMULATED: share of the stolen money (%) by complaint delay",
               "x_label": "days between the last stolen payment and the complaint", "y_label": "% of stolen money",
               "series": series},
    )


def level_13_latency(seed: int) -> tuple[Latency, list[int]]:
    """The hold delay of Level 13, drawn from the test range with a fixed seed, and the minutes it gave so far."""
    rng = np.random.default_rng(seed)
    entry = get_parameter_entry(read_world_ranges(), "hold_latency_minutes")
    hold_config = load_hold_configuration()
    drawn: list[int] = []

    def latency(message: dict[str, Any]) -> int:
        """Minutes until one request lands, at a bank that is as fast as the average."""
        del message
        drawn.append(
            compute_hold_latency(
                float(draw_in_range(entry, rng, "test", "hold_latency_minutes")), 1.0, START.astimezone(IST),
                hold_config["night_hours"], hold_config["night_multiplier"], hold_config["weekend_multiplier"],
                1.0, 0.0, 0.0,
            )
        )
        return drawn[-1]

    return latency, drawn


async def check_23_6(workspace: Any) -> CheckOutcome:
    """
    23-6 edge: a mule buys gold at a genuine jeweller. The trace stops there and the shop is left alone. Another part
    moves to bank_2 and is withdrawn while the hold request is on its way: too_late. Held is not reported as returned.
    """
    async with empty_banks(workspace) as banks:
        home = LedgerBook(START, {"sita": 5_000_000}, bank="bank_0")
        home.pay_away(0, THEFT, "sita", 5_000_000, "bank_1")
        middle = LedgerBook(START, {"mule-1": 0, "jeweller": 900_000}, ("jeweller",), "bank_1")
        middle.pay_in(0, THEFT, "mule-1", 5_000_000, "bank_0")
        middle.pay(20, ref("gold"), "mule-1", "jeweller", 3_000_000)
        middle.pay_away(25, ref("across"), "mule-1", 1_500_000, "bank_2")
        last = LedgerBook(START, {"mule-3": 0}, bank="bank_2")
        last.pay_in(25, ref("across"), "mule-3", 1_500_000, "bank_1")
        # One minute after the complaint: the money was there when Sita called.
        last.withdraw(61, ref("w-1"), "mule-3", 1_500_000)
        await load_all(banks, [home, middle, last])
        await banks.complain("bank_0", 60)
        latency, minutes = level_13_latency(workspace.seed)
        await banks.settle(latency)
        traces = await traces_by_bank(banks)
        holds = await banks.rows("SELECT to_bank_id, status, held_paise FROM trace_holds ORDER BY id")
        liens = await banks.rows("SELECT account_id, amount_paise FROM actions")
    require("jeweller" not in still_present(traces["bank_1"]), "the trace went on through the shop")
    require(stopped(traces["bank_1"], "shop") == 3_000_000, "the gold is not reported as money that stopped at a shop")
    require(liens == [{"account_id": "mule-1", "amount_paise": 500_000}], f"liens {liens}")
    answers = {hold["to_bank_id"]: (hold["status"], hold["held_paise"]) for hold in holds}
    require(answers == {"bank_1": ("applied", 500_000), "bank_2": ("too_late", 0)}, f"answers {answers}")
    recovery = json.loads(RECOVERY_PATH.read_text(encoding="utf-8"))["points"][0]["tracer"]
    return CheckOutcome(
        key_number="Rs 5,000 held, Rs 30,000 stopped at the shop, 1 hold too late",
        evidence={
            "SIMULATED": True,
            "hold_delay_minutes": minutes,
            "answers": {bank: status for bank, (status, _) in answers.items()},
            "money_held_paise": 500_000,
            "money_returned": "none recorded: a lien only keeps money from leaving (issue L3)",
            "test_worlds_complaint_at_once": f"held {recovery['held_share']:.1%}, "
                                             f"returned to victims {recovery['returned_share']:.1%}",
        },
    )


