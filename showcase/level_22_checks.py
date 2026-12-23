# File: showcase/level_22_checks.py
# Purpose: The five Level 22 showcase checks: a simulated day, a flood beyond capacity, analyst mistakes counted
#          against the truth, a decision path the shadow log does not touch, and a case decided through the API.
"""
WHAT: Each check_22_N function is one showcase check. Checks 22-1 to 22-3 generate a SIMULATED population from the
fixed seed, run every account through the real action chooser and store, open the real cases and let the simulated
analyst work the real queue. Check 22-4 makes real decisions through the bank client and compares the SQL they send.
Check 22-5 talks to the real console routes over HTTP in memory.

WHY: Level 22 promises that review capacity is limited and visible, that a verdict becomes exactly one label, that
analyst mistakes reach the labels like real ones would, and that watching decisions costs the decision path nothing.

The hidden truth used here is the generated population itself. Only showcase, evaluation and tests may use it: it
decides whether the simulated analyst is right, and check 22-3 counts the wrong labels against it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import asyncpg
import fakeredis
import fastapi
import httpx
import numpy as np
import orjson

from api.main import include_console_routes
from api.v1.bank_scope import bank_scoped_transaction
from api.v1.bank_service import InProcessBankClient
from api.v1.errors import ApiError, handle_api_error
from core.config import config
from core.config_validator import load_yaml
from core.event_clock import IST, ManualClock
from decisions.action_chooser import ACCOUNT_KIND, NO_ACTION_NAME, ActionCase, ComplaintRef, choose_action
from decisions.action_config import DEFAULT_COSTS_PATH, DecisionCosts, load_decision_costs
from decisions.action_store import costs_file_sha256, save_action_choice
from decisions.analyst_cases import ANALYST_LABEL_SOURCE, open_case_for_decision, read_case_queue
from evaluation.simulated_analyst import AnalystDay, whole_cases_per_day, work_one_day
from showcase.framework import CheckOutcome
from world.analyst import AnalystParams, draw_analyst_params, load_analyst_config
from world.config_reader import read_world_ranges

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_PATH: str = "config/showcase_level_22.yaml"
COSTS: DecisionCosts = load_decision_costs()
COSTS_SHA256: str = costs_file_sha256(DEFAULT_COSTS_PATH)

#: When every generated decision is made, and when the analysts start: 09:00 IST the next morning.
DECIDED_AT: datetime = datetime(2026, 9, 10, 12, 0, tzinfo=timezone.utc)
SHIFT_START: datetime = datetime(2026, 9, 11, 9, 0, tzinfo=IST)

#: One run id per check, so the checks share a schema without sharing a queue.
RUN_NORMAL: str = "2200000000000001"
RUN_FLOOD: str = "2200000000000002"
RUN_MISTAKES: str = "2200000000000003"
RUN_STATEMENTS: str = "2200000000000004"
RUN_API: str = "2200000000000005"

#: The measured share of right judgements may differ from the expected one by at most this many standard errors.
MAX_STANDARD_ERRORS: float = 4.0


@dataclass(frozen=True)
class WorkedDay:
    """
    WHAT: One simulated day: how many cases were opened, the truth about their accounts, the team and its day.
    WHY: Checks 22-1 to 22-3 look at the same kind of day from three sides, so they build it the same way.
    """

    opened: int
    truth: dict[str, bool]
    team: AnalystParams
    day: AnalystDay


def setting(name: str) -> Any:
    """Returns the value of one showcase setting from config/showcase_level_22.yaml."""
    return load_yaml(REPO_ROOT / CONFIG_PATH)["showcase_level_22"][name]["value"]


def require(condition: bool, message: str) -> None:
    """Fails the running check with a plain message when its condition does not hold."""
    if not condition:
        raise ValueError(message)


def draw_team(seed: int) -> AnalystParams:
    """Draws the analyst team from the training ranges of the world configuration with the showcase seed."""
    return draw_analyst_params(read_world_ranges(), "training", np.random.default_rng(seed), load_analyst_config())


def generate_population(count: int, seed: int) -> list[tuple[ActionCase, bool]]:
    """
    WHAT: Generates count SIMULATED account cases, each with the hidden truth whether the account is a mule.

    WHY: The checks need a population whose truth is known. Everything after this point is real code: the chooser
    decides what to do about each account and the store saves it.

    Args:
        count: How many accounts to generate.
        seed: Seed of the population's own random stream.

    Returns:
        (case, is_mule) pairs in a fixed order for a given seed.
    """
    rng = np.random.default_rng(seed)
    balance_low, balance_high = setting("balance_range_paise")
    complaint_low, complaint_high = setting("complaint_range_paise")
    population: list[tuple[ActionCase, bool]] = []
    for number in range(count):
        is_mule = bool(rng.random() < setting("mule_share"))
        low, high = setting("mule_probability_range" if is_mule else "genuine_probability_range")
        complaints = tuple(
            ComplaintRef(f"sim-{number:05d}-c{index}", int(rng.integers(complaint_low, complaint_high + 1)), False)
            for index in range(int(rng.integers(1, setting("most_complaints") + 1)))
        )
        case = ActionCase(
            case_id=f"acct:sim-{number:05d}",
            bank_id=setting("bank"),
            account_id=f"sim-{number:05d}",
            case_kind=ACCOUNT_KIND,
            account_type="person",
            mule_probability=float(rng.uniform(low, high)),
            balance_paise=int(rng.integers(balance_low, balance_high + 1)),
            payment_amount_paise=None,
            complaints=complaints,
            decided_at_minute=int(DECIDED_AT.timestamp() // 60),
        )
        population.append((case, is_mule))
    return population


async def open_cases(connection: asyncpg.Connection, run_id: str, population: list[tuple[ActionCase, bool]]) -> int:
    """Runs every generated account through the chooser, the store and the case opening; returns the cases opened."""
    opened = 0
    for case, _ in population:
        choice = choose_action(case, COSTS)
        decision_id = await save_action_choice(connection, run_id, case, choice, DECIDED_AT, COSTS_SHA256)
        if await open_case_for_decision(connection, decision_id) is not None:
            opened += 1
    return opened


async def simulate_day(workspace: Any, run_id: str, count: int, team: AnalystParams) -> WorkedDay:
    """
    WHAT: Opens cases for count generated accounts in one run and lets the team work one shift.

    WHY: Everything runs under the bank's own database role, so the simulated day also proves that role is enough.
    """
    population = generate_population(count, workspace.seed)
    truth = {case.account_id: is_mule for case, is_mule in population}
    bank_id = setting("bank")
    async with bank_scoped_transaction(workspace.connection, bank_id) as scoped:
        opened = await open_cases(scoped, run_id, population)
        day = await work_one_day(
            scoped, bank_id, run_id, team, truth, np.random.default_rng(workspace.seed), SHIFT_START
        )
    return WorkedDay(opened=opened, truth=truth, team=team, day=day)


async def analyst_labels(connection: asyncpg.Connection, run_id: str) -> list[asyncpg.Record]:
    """Reads the labels the analyst left in one run, straight from the labels table."""
    rows: list[asyncpg.Record] = await connection.fetch(
        "SELECT label_id, account_id, verdict, via FROM labels WHERE run_id = $1 AND source = $2",
        run_id,
        ANALYST_LABEL_SOURCE,
    )
    return rows


def queue_depth_chart(worked: WorkedDay) -> dict[str, Any]:
    """Builds the open-cases-over-the-shift chart: it starts at the opened cases and falls as cases finish."""
    points: list[tuple[float, float]] = [(0.0, float(worked.day.open_at_start))]
    for position, case in enumerate(worked.day.decided, start=1):
        hours = (case.decided_at - SHIFT_START).total_seconds() / 3600
        points.append((round(hours, 4), float(worked.day.open_at_start - position)))
    return {
        "type": "timeline",
        "points": points,
        "shaded": [],
        "title": "SIMULATED: open cases during one shift",
        "x_label": "hours since the shift began",
        "y_label": "open cases",
    }


async def check_22_1(workspace: Any) -> CheckOutcome:
    """
    22-1 normal: a simulated day. Every generated case the chooser acted on is opened, the team closes them all
    within the shift, each verdict is one label, and the shadow log shows an outcome for every one of them.
    """
    team = draw_team(workspace.seed)
    worked = await simulate_day(workspace, RUN_NORMAL, int(setting("normal_day_cases")), team)
    closed = len(worked.day.decided)
    acted = await workspace.connection.fetchval(
        "SELECT count(*) FROM decisions WHERE run_id = $1 AND chosen_action <> $2", RUN_NORMAL, NO_ACTION_NAME
    )
    require(worked.opened > 0, "no case was opened, so the day proves nothing")
    require(worked.opened == acted, f"{acted} decisions acted on an account but {worked.opened} cases were opened")
    require(closed == worked.opened, f"{worked.opened} cases were opened but {closed} were closed")

    labels = await analyst_labels(workspace.connection, RUN_NORMAL)
    expected_ids = {f"{RUN_NORMAL}-case-{case.case_id}" for case in worked.day.decided}
    require(len(labels) == closed, f"{closed} closed cases left {len(labels)} labels")
    require({row["label_id"] for row in labels} == expected_ids, "a label does not belong to a closed case")
    require({row["via"] for row in labels} == {"simulated_analyst"}, "a simulated label is not marked as simulated")
    completed = await workspace.connection.fetchval(
        "SELECT count(*) FROM shadow_log WHERE run_id = $1 AND outcome_source = $2", RUN_NORMAL, ANALYST_LABEL_SOURCE
    )
    require(completed == closed, f"the shadow log completed {completed} of {closed} decisions")

    last_finish = max(case.decided_at for case in worked.day.decided)
    shift_end = SHIFT_START + timedelta(minutes=team.shift_minutes)
    require(last_finish <= shift_end, f"the last case finished at {last_finish}, after the shift ended")
    fraud = sum(1 for row in labels if row["verdict"] == "fraud")
    evidence = {
        "simulated": True, "opened": worked.opened, "closed": closed, "labels": len(labels), "fraud_labels": fraud,
        "not_fraud_labels": len(labels) - fraud, "capacity": worked.day.capacity,
        "analysts": team.analysts_on_shift, "minutes_per_case": team.minutes_per_case,
        "last_case_finished": last_finish.isoformat(),
    }
    key = f"SIMULATED: {worked.opened} cases opened, {closed} closed, {len(labels)} labels ({fraud} fraud)"
    return CheckOutcome(key, evidence, chart=queue_depth_chart(worked))


async def check_22_2(workspace: Any) -> CheckOutcome:
    """
    22-2 edge: a flood beyond capacity. The team closes exactly its capacity, the most harmful cases first, and the
    reported overflow equals the harm of the cases that are really still open after the shift.
    """
    team = draw_team(workspace.seed)
    capacity = whole_cases_per_day(team)
    worked = await simulate_day(workspace, RUN_FLOOD, capacity * int(setting("flood_multiple")), team)
    day = worked.day
    require(worked.opened > capacity, f"only {worked.opened} cases for a capacity of {capacity}: this is no flood")
    require(len(day.decided) == capacity, f"{len(day.decided)} cases were closed with a capacity of {capacity}")

    left = await read_case_queue(
        workspace.connection, setting("bank"), RUN_FLOOD, capacity=capacity, limit=worked.opened
    )
    left_harm = sum(case.waiting_harm_paise for case in left.cases)
    require(day.overflow_count == left.total_open == worked.opened - capacity, "the overflow count is wrong")
    require(day.overflow_harm_paise == left_harm, f"overflow {day.overflow_harm_paise} but {left_harm} is waiting")
    closed_least = await workspace.connection.fetchval(
        """
        SELECT min(CASE WHEN EXISTS (SELECT 1 FROM actions a WHERE a.decision_id = c.decision_id
                                     AND a.status = 'active')
                        THEN c.action_harm_paise ELSE c.no_action_harm_paise END)
        FROM analyst_cases c WHERE c.run_id = $1 AND c.status = 'closed'
        """,
        RUN_FLOOD,
    )
    require(closed_least >= left.cases[0].waiting_harm_paise, "a case left waiting is worse than one that was closed")
    evidence = {
        "simulated": True, "opened": worked.opened, "capacity": capacity, "closed": len(day.decided),
        "overflow_count": day.overflow_count, "overflow_harm_paise": day.overflow_harm_paise,
        "queue_load": round(day.queue_load, 4), "least_harm_closed_paise": closed_least,
        "most_harm_left_paise": left.cases[0].waiting_harm_paise,
    }
    rupees = day.overflow_harm_paise / 100
    key = (
        f"SIMULATED: {worked.opened} cases, capacity {capacity}; {day.overflow_count} overflow with "
        f"Rs {rupees:,.0f} of expected harm waiting"
    )
    return CheckOutcome(key, evidence)


async def check_22_3(workspace: Any) -> CheckOutcome:
    """
    22-3 edge: the analyst's mistakes become wrong labels. They are counted from the labels table against the truth,
    and the share of right judgements matches the accuracy the analyst was given.
    """
    team = draw_team(workspace.seed)
    worked = await simulate_day(workspace, RUN_MISTAKES, whole_cases_per_day(team), team)
    labels = await analyst_labels(workspace.connection, RUN_MISTAKES)
    missed = sum(1 for row in labels if worked.truth[row["account_id"]] and row["verdict"] == "not_fraud")
    accused = sum(1 for row in labels if not worked.truth[row["account_id"]] and row["verdict"] == "fraud")
    wrong = missed + accused
    require(len(labels) == len(worked.day.decided), "a closed case has no label")
    require(0 < wrong < len(labels), f"{wrong} of {len(labels)} labels are wrong, which shows no human mistakes")
    require(
        wrong == sum(1 for case in worked.day.decided if case.said_mule != case.is_mule),
        "the wrong labels in the table are not the analyst's mistakes",
    )

    judged = [case for case in worked.day.decided if not case.followed_score]
    require(len(judged) > 0, "the analyst copied every score, so the accuracy setting was never used")
    right_share = sum(1 for case in judged if case.said_mule == case.is_mule) / len(judged)
    expected_share = sum(case.accuracy for case in judged) / len(judged)
    variance = sum(case.accuracy * (1.0 - case.accuracy) for case in judged)
    standard_error = variance**0.5 / len(judged)
    distance = abs(right_share - expected_share)
    require(
        distance <= MAX_STANDARD_ERRORS * standard_error,
        f"the analyst was right {right_share:.3f} of the time, expected {expected_share:.3f}",
    )
    evidence = {
        "simulated": True, "labels": len(labels), "wrong_labels": wrong, "mules_cleared": missed,
        "genuine_accused": accused, "judged": len(judged), "copied_the_score": len(labels) - len(judged),
        "right_share_when_judging": round(right_share, 4), "expected_share": round(expected_share, 4),
        "standard_error": round(standard_error, 4), "allowed_standard_errors": MAX_STANDARD_ERRORS,
    }
    key = (
        f"SIMULATED: {wrong} of {len(labels)} labels wrong ({missed} mules cleared, {accused} genuine accused); "
        f"right {right_share:.3f} when judging, expected {expected_share:.3f}"
    )
    return CheckOutcome(key, evidence)


async def decision_statements(pool: asyncpg.Pool, statements: list[str], number: int, now: datetime) -> list[str]:
    """
    WHAT: Makes one decision through the bank client with feature logging on and returns the SQL it sent.

    WHY: asyncpg numbers its savepoints for as long as a connection lives, so that number is removed; everything
    else must be equal, text for text.
    """
    statements.clear()
    client = InProcessBankClient(
        pool, setting("bank"), ManualClock(now), redis_client=fakeredis.FakeRedis(),
        decision_clock=ManualClock(now), decision_feature_logging=True,
    )
    request = {
        "payment_id": f"{RUN_STATEMENTS}-{number:06d}", "sender_account_id": "sim-sender",
        "receiver_bank_id": "bank_1", "receiver_vpa": "shop@bank1", "amount_paise": 150000,
        "event_time": now.astimezone(IST).isoformat(), "channel": "upi_app", "payee_type": "merchant",
    }
    outcome = await client.post("/v1/decisions", orjson.dumps(request), f"showcase-22-{number}")
    require(outcome.status == 200, f"the decision answered {outcome.status}: {outcome.body}")
    return [re.sub(r"__asyncpg_savepoint_\w+?__", "savepoint", statement) for statement in statements]


async def check_22_4(workspace: Any) -> CheckOutcome:
    """
    22-4 consistency: the shadow log costs the decision path nothing. One decision is made with the shadow_log view
    in place and one with it taken away; both send the same statements, and none of them names the view.
    """
    # feature_log has partitions for today and the next week only, so these two decisions happen now.
    now = datetime.now(timezone.utc)
    statements: list[str] = []
    pool = await asyncpg.create_pool(
        dsn=workspace.dsn, min_size=1, max_size=1, server_settings={"search_path": workspace.schema_name}
    )
    try:
        pooled = await pool.acquire()
        pooled.add_query_logger(lambda record: statements.append(record.query))
        await pool.release(pooled)
        with_log = await decision_statements(pool, statements, 1, now)
        await workspace.connection.execute("ALTER VIEW shadow_log RENAME TO shadow_log_switched_off")
        try:
            without_log = await decision_statements(pool, statements, 2, now)
        finally:
            await workspace.connection.execute("ALTER VIEW shadow_log_switched_off RENAME TO shadow_log")
    finally:
        await pool.close()

    require(any("INSERT INTO bank_decision_requests" in sql for sql in with_log), "no decision was stored")
    require(any("feature_log" in sql for sql in with_log), "the decision logged no features")
    require(with_log == without_log, "the decision path sent different statements without the shadow log")
    require(not any("shadow_log" in sql for sql in with_log), "a decision statement names shadow_log")
    shown = await workspace.connection.fetchval("SELECT count(*) FROM shadow_log WHERE run_id = $1", RUN_STATEMENTS)
    require(shown == 2, f"the shadow log shows {shown} of the 2 decisions")
    key = f"{len(with_log)} identical statements with and without the shadow log; both decisions appear in it"
    return CheckOutcome(key, {"statements": len(with_log), "identical": True, "decisions_shown": shown})


def build_console_app(pool: asyncpg.Pool) -> fastapi.FastAPI:
    """Builds an app with the real console routes on the showcase's own database pool."""
    app = fastapi.FastAPI(title="ashFALL showcase console")
    include_console_routes(app)
    app.add_exception_handler(ApiError, handle_api_error)  # type: ignore[arg-type]
    app.state.db_pool = pool
    return app


async def check_22_5(workspace: Any) -> CheckOutcome:
    """
    22-5 negative: a prepared case is decided through the API exactly once. The page returns its evidence; the
    decision is refused while writes are switched off, accepted once, and refused the second time with one label.
    """
    bank_id = setting("bank")
    population = generate_population(int(setting("normal_day_cases")), workspace.seed)
    # Doing nothing opens no case, so the first account the chooser acts on is prepared.
    case = next(case for case, _ in population if choose_action(case, COSTS).chosen_action != NO_ACTION_NAME)
    require(await open_cases(workspace.connection, RUN_API, [(case, True)]) == 1, "the prepared case was not opened")
    case_id = await workspace.connection.fetchval("SELECT id FROM analyst_cases WHERE run_id = $1", RUN_API)
    path = f"/v1/console/{bank_id}/cases/{case_id}"
    answer = {"verdict": "not_fraud", "reason": "SIMULATED: salary account, checked with the customer"}

    pool = await asyncpg.create_pool(
        dsn=workspace.dsn, min_size=1, max_size=2, server_settings={"search_path": workspace.schema_name}
    )
    saved_switch = config.console_writes_enabled
    try:
        transport = httpx.ASGITransport(app=build_console_app(pool))
        async with httpx.AsyncClient(transport=transport, base_url="http://showcase") as client:
            config.console_writes_enabled = False
            refused = await client.post(f"{path}/decision", json=answer)
            config.console_writes_enabled = True
            page = await client.get(path)
            first = await client.post(f"{path}/decision", json=answer)
            second = await client.post(f"{path}/decision", json={**answer, "verdict": "fraud"})
    finally:
        config.console_writes_enabled = saved_switch
        await pool.close()

    require(refused.status_code == 403, f"writes were switched off but the API answered {refused.status_code}")
    require(page.status_code == 200, f"the case page answered {page.status_code}")
    detail = page.json()
    require(detail["can_decide"] is True, "the open case cannot be decided")
    require(len(detail["decision"]["complaint_ids"]) == len(case.complaints), "the page lost a complaint")
    require(len(detail["decision"]["candidates"]) > 1 and len(detail["actions"]) > 0, "the page lost its evidence")
    require(first.status_code == 200 and first.json()["status"] == "closed", f"the verdict failed: {first.text}")
    require(second.status_code == 409, f"a second verdict answered {second.status_code}")
    labels = await analyst_labels(workspace.connection, RUN_API)
    require(len(labels) == 1, f"the case left {len(labels)} labels")
    require(labels[0]["verdict"] == "not_fraud", "the label is not the first verdict")
    key = "403 while switched off, then decided once (200), refused again (409), exactly 1 label"
    return CheckOutcome(
        key,
        {
            "switched_off": refused.status_code, "first": first.status_code, "second": second.status_code,
            "labels": len(labels), "verdict": labels[0]["verdict"],
            "candidates_shown": len(detail["decision"]["candidates"]), "actions_shown": len(detail["actions"]),
        },
    )
