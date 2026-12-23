# File: tests/integration/test_analyst_cases.py
# Purpose: Prove, on a real Postgres schema, which decisions open a review case, in which order the open cases are
#          listed, and that a verdict writes one label and nothing else. Every case is made by the real chooser and
#          the real store, so the harms are the stored ones.

from datetime import datetime, timedelta, timezone

import asyncpg
import pytest

from api.v1.bank_scope import bank_scoped_transaction
from decisions.action_chooser import ActionCase, ComplaintRef, choose_action
from decisions.action_config import DEFAULT_COSTS_PATH, DecisionCosts, load_decision_costs
from decisions.action_runner import decide_and_store
from decisions.action_store import costs_file_sha256, record_approval, save_action_choice
from decisions.analyst_cases import (
    CASE_QUEUE_CONFIG_PATH,
    REPO_ROOT,
    CaseAlreadyDecided,
    CaseNotFound,
    decide_case_verdict,
    load_daily_capacity,
    newest_event_time,
    open_case_for_decision,
    read_case_queue,
)
from features.label_store import LabelRow, insert_labels
from world.analyst import load_analyst_config

pytestmark = pytest.mark.anyio

COSTS: DecisionCosts = load_decision_costs()
COSTS_SHA256: str = costs_file_sha256(DEFAULT_COSTS_PATH)
RUN_ID: str = "a1b2c3d4e5f60718"
BANK: str = "bank_0"
DECIDED_AT: datetime = datetime(2026, 9, 10, 12, 0, tzinfo=timezone.utc)
RESOLVED_AT: datetime = DECIDED_AT + timedelta(hours=2)
PLENTY: int = 100

#: Hand-worked harms. Lien: 0.7 x 1,500,000 still lost + 0.3 x 30 days x 50,000 x 1/4 held = 1,162,500.
LIEN_HARM: int = 1_162_500
#: Freeze: 0.03 x 30 days x 50,000 + 30,000 for the analyst = 75,000. Doing nothing: 0.97 x 5,000,000.
FREEZE_HARM: int = 75_000
FREEZE_NO_ACTION_HARM: int = 4_850_000


def account_case(
    name: str,
    probability: float,
    balance: int,
    disputed: tuple[int, ...] = (),
    account_type: str = "person",
) -> ActionCase:
    """Builds one account case with its own account and one complaint per disputed amount."""
    return ActionCase(
        case_id=f"case-{name}",
        bank_id=BANK,
        account_id=f"acc-{name}",
        case_kind="account",
        account_type=account_type,
        mule_probability=probability,
        balance_paise=balance,
        payment_amount_paise=None,
        complaints=tuple(ComplaintRef(f"{name}-c{i}", amount, False) for i, amount in enumerate(disputed)),
        decided_at_minute=int(DECIDED_AT.timestamp() // 60),
    )


def lien_case(name: str = "lien") -> ActionCase:
    """The worked example of Level 21: one complaint, and a lien that acts at once."""
    return account_case(name, 0.7, 2_000_000, (500_000,))


def freeze_case(name: str = "freeze") -> ActionCase:
    """Three complaints and p=0.97: the freeze wins and waits for approval."""
    return account_case(name, 0.97, 5_000_000, (100_000, 150_000, 50_000))


async def save(connection: asyncpg.Connection, case: ActionCase, decided_at: datetime = DECIDED_AT) -> int:
    """Chooses and saves the decision of one case and returns the decision id."""
    choice = choose_action(case, COSTS)
    return await save_action_choice(connection, RUN_ID, case, choice, decided_at, COSTS_SHA256)


async def open_case(connection: asyncpg.Connection, case: ActionCase, decided_at: datetime = DECIDED_AT) -> int:
    """Saves one decision, opens its case and returns the case id."""
    case_id = await open_case_for_decision(connection, await save(connection, case, decided_at))
    assert case_id is not None
    return case_id


async def approval_task_id(connection: asyncpg.Connection) -> int:
    """Returns the id of the only approval task in the schema."""
    [row] = await connection.fetch("SELECT id FROM approval_tasks")
    task_id: int = row["id"]
    return task_id


async def decide(connection: asyncpg.Connection, case_id: int, verdict: str = "not_fraud", bank: str = BANK) -> None:
    """Gives one person's verdict two hours after the case opened."""
    await decide_case_verdict(connection, bank, case_id, verdict, "Salary account", "person", RESOLVED_AT)


async def add_transaction(connection: asyncpg.Connection, payment_id: str, event_time: datetime) -> None:
    """Stores one credit transaction of the bank with the given payment id and event time."""
    await connection.execute(
        """
        INSERT INTO transactions (
            source, account_id, amount, payment_id, bank_id, side, amount_paise, event_time, status
        )
        VALUES ('world', 'acc-x', 1, $1, $2, 'credit', 100, $3, 'success')
        """,
        payment_id,
        BANK,
        event_time,
    )


async def test_only_an_account_decision_that_acts_opens_a_case(isolated_schema) -> None:
    """The lien opens one case with the stored facts; a no_action and a payment decision open none."""
    connection, _ = isolated_schema
    quiet_case = account_case("quiet", 0.02, 300_000, account_type="shop")
    assert choose_action(quiet_case, COSTS).chosen_action == "no_action"
    payment_case = ActionCase(
        case_id="pay:1", bank_id=BANK, account_id="acc-sender", case_kind="payment", account_type="person",
        mule_probability=0.9, balance_paise=1_000_000, payment_amount_paise=900_000, complaints=(),
        decided_at_minute=int(DECIDED_AT.timestamp() // 60),
    )
    assert choose_action(payment_case, COSTS).chosen_action != "no_action"

    assert await open_case_for_decision(connection, await save(connection, quiet_case)) is None
    assert await open_case_for_decision(connection, await save(connection, payment_case)) is None
    decision_id = await save(connection, lien_case())
    case_id = await open_case_for_decision(connection, decision_id)

    [row] = await connection.fetch("SELECT * FROM analyst_cases")
    assert row["id"] == case_id
    assert row["decision_id"] == decision_id
    assert (row["run_id"], row["bank_id"], row["account_id"]) == (RUN_ID, BANK, "acc-lien")
    assert (row["no_action_harm_paise"], row["action_harm_paise"]) == (1_400_000, LIEN_HARM)
    assert (row["status"], row["opened_at"]) == ("open", DECIDED_AT)


async def test_an_unknown_decision_is_refused(isolated_schema) -> None:
    connection, _ = isolated_schema
    with pytest.raises(ValueError, match="no decision is stored"):
        await open_case_for_decision(connection, 12345)


async def test_a_pending_freeze_waits_at_the_harm_of_doing_nothing(isolated_schema) -> None:
    """
    The freeze is not in force yet, so its case ranks by 4,850,000, not by the 75,000 it would leave once
    approved. With room for one case, the lien is overflow; listing one case does not change the totals.
    """
    connection, _ = isolated_schema
    lien_id = await open_case(connection, lien_case())
    freeze_id = await open_case(connection, freeze_case())

    queue = await read_case_queue(connection, BANK, RUN_ID, capacity=1, limit=PLENTY)

    assert [(case.case_id, case.rank, case.waiting_harm_paise, case.over_capacity) for case in queue.cases] == [
        (freeze_id, 1, FREEZE_NO_ACTION_HARM, False),
        (lien_id, 2, LIEN_HARM, True),
    ]
    assert queue.cases[0].complaint_count == 3
    assert (queue.total_open, queue.overflow_count, queue.overflow_harm_paise) == (2, 1, LIEN_HARM)

    short = await read_case_queue(connection, BANK, RUN_ID, capacity=1, limit=1)
    assert [case.case_id for case in short.cases] == [freeze_id]
    assert (short.total_open, short.overflow_count, short.overflow_harm_paise) == (2, 1, LIEN_HARM)


async def test_approval_moves_the_case_down_and_rejection_leaves_it_on_top(isolated_schema) -> None:
    """An approved freeze protects the money, so 75,000 is left. A rejected one protects nothing."""
    connection, _ = isolated_schema
    lien_id = await open_case(connection, lien_case())
    freeze_id = await open_case(connection, freeze_case())
    task_id = await approval_task_id(connection)

    transaction = connection.transaction()
    await transaction.start()
    await record_approval(connection, task_id, True, RESOLVED_AT)
    approved = await read_case_queue(connection, BANK, RUN_ID, PLENTY, PLENTY)
    await transaction.rollback()
    await record_approval(connection, task_id, False, RESOLVED_AT)
    rejected = await read_case_queue(connection, BANK, RUN_ID, PLENTY, PLENTY)

    assert [(case.case_id, case.waiting_harm_paise) for case in approved.cases] == [
        (lien_id, LIEN_HARM), (freeze_id, FREEZE_HARM),
    ]
    assert [(case.case_id, case.waiting_harm_paise) for case in rejected.cases] == [
        (freeze_id, FREEZE_NO_ACTION_HARM), (lien_id, LIEN_HARM),
    ]


async def test_equal_harms_are_reviewed_oldest_first(isolated_schema) -> None:
    connection, _ = isolated_schema
    later_id = await open_case(connection, lien_case("later"), DECIDED_AT + timedelta(hours=1))
    earlier_id = await open_case(connection, lien_case("earlier"), DECIDED_AT)

    queue = await read_case_queue(connection, BANK, RUN_ID, PLENTY, PLENTY)

    assert [case.case_id for case in queue.cases] == [earlier_id, later_id]


async def test_an_empty_queue_has_zero_totals_and_bad_sizes_are_refused(isolated_schema) -> None:
    connection, _ = isolated_schema
    await open_case(connection, lien_case())

    other_run = await read_case_queue(connection, BANK, "ffffffffffffffff", 1, PLENTY)

    assert (other_run.cases, other_run.total_open, other_run.overflow_count) == ((), 0, 0)
    assert other_run.overflow_harm_paise == 0
    with pytest.raises(ValueError, match="capacity"):
        await read_case_queue(connection, BANK, RUN_ID, 0, PLENTY)
    with pytest.raises(ValueError, match="limit"):
        await read_case_queue(connection, BANK, RUN_ID, 1, 0)


async def test_a_bank_sees_only_its_cases_and_cannot_rewrite_a_harm(isolated_schema) -> None:
    """Row-level security hides bank_0's case from bank_1, and the bank role has no UPDATE on the harms."""
    connection, _ = isolated_schema
    await open_case(connection, lien_case())

    async with bank_scoped_transaction(connection, "bank_1") as scoped:
        assert await scoped.fetchval("SELECT count(*) FROM analyst_cases") == 0
    async with bank_scoped_transaction(connection, BANK) as scoped:
        assert await scoped.fetchval("SELECT count(*) FROM analyst_cases") == 1
    with pytest.raises(asyncpg.InsufficientPrivilegeError):
        async with bank_scoped_transaction(connection, BANK) as scoped:
            await scoped.execute("UPDATE analyst_cases SET action_harm_paise = 1")


async def test_decide_and_store_opens_exactly_one_case(isolated_schema) -> None:
    """Under the bank role, deciding the same case twice leaves one decision and one case."""
    connection, _ = isolated_schema
    async with bank_scoped_transaction(connection, BANK) as scoped:
        for _ in range(2):
            await decide_and_store(scoped, None, None, COSTS, COSTS_SHA256, RUN_ID, BANK, lien_case())  # type: ignore[arg-type]

    assert await connection.fetchval("SELECT count(*) FROM decisions") == 1
    assert await connection.fetchval("SELECT count(*) FROM analyst_cases") == 1


def test_the_committed_capacity_is_the_midpoint_it_claims_to_be() -> None:
    """The 144 in config/case_queue.yaml follows from the simulated analyst's own training ranges."""
    analyst = load_analyst_config()
    analysts = sum(analyst["analysts_on_shift"]["training"]) / 2
    minutes_per_case = sum(analyst["minutes_per_case"]["training"]) / 2

    assert load_daily_capacity() == analysts * analyst["shift_minutes"]["value"] / minutes_per_case


def test_the_api_image_contains_the_queue_settings() -> None:
    """The image copies config files one by one; without this one the queue route fails in the container only."""
    relative = CASE_QUEUE_CONFIG_PATH.relative_to(REPO_ROOT).as_posix()
    assert f"COPY {relative} {relative}" in (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")


@pytest.mark.parametrize("bad_value", ["0", "true", "1.5", "null"])
def test_a_capacity_that_is_not_a_positive_whole_number_is_refused(tmp_path, bad_value: str) -> None:
    path = tmp_path / "case_queue.yaml"
    path.write_text(f"daily_capacity_cases:\n  value: {bad_value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="daily_capacity_cases"):
        load_daily_capacity(path)


@pytest.mark.parametrize("verdict", ["fraud", "not_fraud"])
async def test_a_verdict_writes_one_label_and_touches_no_action(isolated_schema, verdict: str) -> None:
    """The bank role can decide a case; the pending freeze and its approval task stay exactly as they were."""
    connection, _ = isolated_schema
    case_id = await open_case(connection, freeze_case())
    before = [await connection.fetch(f"SELECT * FROM {table}") for table in ("actions", "approval_tasks", "decisions")]

    async with bank_scoped_transaction(connection, BANK) as scoped:
        await decide(scoped, case_id, verdict)

    after = [await connection.fetch(f"SELECT * FROM {table}") for table in ("actions", "approval_tasks", "decisions")]
    assert after == before
    case = await connection.fetchrow("SELECT * FROM analyst_cases")
    assert (case["status"], case["verdict"], case["reason"]) == ("closed", verdict, "Salary account")
    assert (case["reviewer"], case["closed_at"]) == ("person", RESOLVED_AT)
    [label] = await connection.fetch("SELECT * FROM labels")
    assert (label["run_id"], label["bank_id"], label["source"]) == (RUN_ID, BANK, "analyst")
    assert (label["label_id"], label["account_id"]) == (f"{RUN_ID}-case-{case_id}", "acc-freeze")
    assert (label["payment_ids"], label["verdict"], label["via"]) == ([], verdict, "person")
    assert label["arrival_time"] == RESOLVED_AT
    assert (await read_case_queue(connection, BANK, RUN_ID, 1, 1)).total_open == 0


async def test_a_case_is_decided_once_and_only_by_its_own_bank(isolated_schema) -> None:
    connection, _ = isolated_schema
    decision_id = await save(connection, lien_case())
    case_id = await open_case_for_decision(connection, decision_id)
    assert case_id is not None

    with pytest.raises(CaseNotFound):
        await decide(connection, case_id, bank="bank_1")
    await decide(connection, case_id)
    with pytest.raises(CaseAlreadyDecided):
        await decide(connection, case_id, "fraud")

    assert await open_case_for_decision(connection, decision_id) == case_id
    assert await connection.fetchval("SELECT status FROM analyst_cases") == "closed"
    assert await connection.fetchval("SELECT verdict FROM labels") == "not_fraud"
    assert await connection.fetchval("SELECT count(*) FROM labels") == 1


async def test_the_case_stays_open_when_its_label_cannot_be_written(isolated_schema) -> None:
    """A label with the same key already exists, so the whole verdict is undone."""
    connection, _ = isolated_schema
    case_id = await open_case(connection, lien_case())
    clash = LabelRow(
        run_id=RUN_ID, bank_id=BANK, label_id=f"{RUN_ID}-case-{case_id}", source="analyst", account_id="acc-lien",
        payment_ids=(), verdict="fraud", arrival_time=DECIDED_AT,
    )
    await insert_labels(connection, [clash])

    with pytest.raises(RuntimeError, match="already exists"):
        await decide(connection, case_id)

    assert await connection.fetchval("SELECT status FROM analyst_cases") == "open"


async def test_a_verdict_before_the_case_opened_is_refused(isolated_schema) -> None:
    connection, _ = isolated_schema
    case_id = await open_case(connection, lien_case())
    with pytest.raises(ValueError, match="before case"):
        await decide_case_verdict(
            connection, BANK, case_id, "fraud", "r", "person", DECIDED_AT - timedelta(seconds=1)
        )
    assert await connection.fetchval("SELECT count(*) FROM labels") == 0


async def test_a_persons_time_is_the_newest_event_of_the_same_run(isolated_schema) -> None:
    """A later payment of this run moves the time; a later payment of another run does not."""
    connection, _ = isolated_schema
    await open_case(connection, lien_case())
    not_before = DECIDED_AT + timedelta(minutes=30)
    assert await newest_event_time(connection, BANK, RUN_ID, not_before) == not_before
    assert await newest_event_time(connection, BANK, RUN_ID, DECIDED_AT - timedelta(days=1)) == DECIDED_AT

    payment_time = DECIDED_AT + timedelta(hours=5)
    await add_transaction(connection, f"{RUN_ID}-000001", payment_time)
    await add_transaction(connection, "ffffffffffffffff-000001", DECIDED_AT + timedelta(days=9))
    assert await newest_event_time(connection, BANK, RUN_ID, not_before) == payment_time

    request_time = DECIDED_AT + timedelta(hours=6)
    await connection.execute(
        "INSERT INTO bank_decision_requests (bank_id, payment_id, request, decision, mode) "
        "VALUES ($1, $2, jsonb_build_object('event_time', $3::text), 'unscored', 'shadow')",
        BANK, f"{RUN_ID}-000002", request_time.isoformat(),
    )
    assert await newest_event_time(connection, BANK, RUN_ID, not_before) == request_time


async def test_an_approval_keeps_its_reason_and_writes_no_label(isolated_schema) -> None:
    connection, _ = isolated_schema
    await open_case(connection, freeze_case())
    task_id = await approval_task_id(connection)

    await record_approval(connection, task_id, True, RESOLVED_AT, reason="Three complaints", reviewer="person")

    task = await connection.fetchrow("SELECT status, reason, reviewer FROM approval_tasks")
    assert tuple(task) == ("approved", "Three complaints", "person")
    assert await connection.fetchval("SELECT status FROM actions") == "active"
    assert await connection.fetchval("SELECT count(*) FROM labels") == 0
    assert await connection.fetchval("SELECT status FROM analyst_cases") == "open"
