# File: tests/integration/test_action_store.py
# Purpose: Proves decisions.action_store writes one decision, the money rows the winning action really writes, and
#          one approval task when an analyst must review it, against a throwaway Postgres schema with 0022 applied.
"""
What these tests check
    The store is the only place that writes a chooser answer to the database. These tests build real cases, run the
    real chooser, save the answer, and then read the tables back, so they prove:

    1. A lien saves one row per complaint, and load_stored_decision returns the saved answer.
    2. The lien rows stop at the balance: a case whose complaints ask for more than the account holds protects only
       what is there.
    3. A hold saves rows only for police-screened complaints.
    4. no_action writes no actions row.
    5. A freeze writes one unnamed actions row and one pending approval task.
    6. The unique keys refuse a second save of the same case and a second unnamed action row.
    7. Loading a case that was never saved raises ValueError instead of returning nothing.

How to run
    py -3.12 -m pytest tests/integration/test_action_store.py -q -p no:cacheprovider
"""

import asyncpg
import pytest

from decisions.action_chooser import ActionCase, ComplaintRef, choose_action
from decisions.action_config import DecisionCosts, load_decision_costs
from decisions.action_store import load_stored_decision, save_action_choice

pytestmark = pytest.mark.anyio

COSTS: DecisionCosts = load_decision_costs()


def _account_case(
    balance_paise: int,
    mule_probability: float,
    complaints: tuple[ComplaintRef, ...],
) -> ActionCase:
    """Builds one valid account case for a person, decided at minute 100."""
    return ActionCase(
        case_id="case-1",
        bank_id="bank-1",
        account_id="acct-1",
        case_kind="account",
        account_type="person",
        mule_probability=mule_probability,
        balance_paise=balance_paise,
        payment_amount_paise=None,
        complaints=complaints,
        decided_at_minute=100,
    )


async def test_lien_saves_one_row_per_complaint_and_reads_back(isolated_schema) -> None:
    """
    A lien on two complaints writes two rows, each with its own encumbrance name and disputed amount, and
    load_stored_decision returns the same answer with its reasons.
    """
    connection, _ = isolated_schema
    # p=0.7, balance 2,000,000, disputes 1,200,000 + 800,000. The lien protects all 2,000,000, so fraud harm is 0
    # and genuine harm is 0.3 * 30 * 50,000 = 450,000; doing nothing costs 0.7 * 2,000,000 = 1,400,000.
    complaints = (ComplaintRef("c1", 1_200_000, False), ComplaintRef("c2", 800_000, False))
    case = _account_case(2_000_000, 0.7, complaints)
    choice = choose_action(case, COSTS)
    assert choice.chosen_action == "lien_on_disputed_amount"
    assert choice.expected_harm_paise == 450_000

    decision_id = await save_action_choice(connection, "run-1", case, choice)

    rows = await connection.fetch(
        "SELECT action, complaint_id, encumbrance_id, amount_paise FROM actions "
        "WHERE decision_id = $1 ORDER BY complaint_id",
        decision_id,
    )
    assert [(row["action"], row["complaint_id"], row["encumbrance_id"], row["amount_paise"]) for row in rows] == [
        ("lien_on_disputed_amount", "c1", "lien_c1", 1_200_000),
        ("lien_on_disputed_amount", "c2", "lien_c2", 800_000),
    ]

    stored = await load_stored_decision(connection, "run-1", "bank-1", "case-1")
    assert stored.decision_id == decision_id
    assert stored.chosen_action == "lien_on_disputed_amount"
    assert stored.expected_harm_paise == 450_000
    assert stored.needs_approval is False
    assert stored.reasons == choice.reasons

    assert await connection.fetchval("SELECT count(*) FROM approval_tasks") == 0


async def test_lien_rows_stop_at_the_balance(isolated_schema) -> None:
    """
    Two complaints that together ask for 2,500,000 on a balance of 2,000,000 write 1,500,000 then 500,000, so the
    rows never protect more money than the account holds.
    """
    connection, _ = isolated_schema
    complaints = (ComplaintRef("c1", 1_500_000, False), ComplaintRef("c2", 1_000_000, False))
    case = _account_case(2_000_000, 0.7, complaints)
    choice = choose_action(case, COSTS)
    assert choice.chosen_action == "lien_on_disputed_amount"

    decision_id = await save_action_choice(connection, "run-1", case, choice)

    rows = await connection.fetch(
        "SELECT complaint_id, amount_paise FROM actions WHERE decision_id = $1 ORDER BY complaint_id",
        decision_id,
    )
    assert [(row["complaint_id"], row["amount_paise"]) for row in rows] == [("c1", 1_500_000), ("c2", 500_000)]
    assert sum(row["amount_paise"] for row in rows) == case.balance_paise


async def test_hold_saves_the_screened_complaint_only(isolated_schema) -> None:
    """
    A hold on one screened complaint of 300,000 writes that one row, named hold_c1, and no row for any unscreened
    complaint, because a hold of the reported amount needs a police-screened notice.
    """
    connection, _ = isolated_schema
    # p=0.95, balance 500,000, one screened complaint of 300,000. The hold protects 300,000, so fraud harm is
    # 0.95 * 200,000 = 190,000 and genuine harm is 0.05 * 30 * 50,000 * 0.6 = 45,000, total 235,000. The lien
    # protects the same 300,000 for the same total, and the tie goes to the milder action, so the hold wins.
    complaints = (ComplaintRef("c1", 300_000, True),)
    case = _account_case(500_000, 0.95, complaints)
    choice = choose_action(case, COSTS)
    assert choice.chosen_action == "hold_reported_amount"
    assert choice.expected_harm_paise == 235_000

    decision_id = await save_action_choice(connection, "run-1", case, choice)

    rows = await connection.fetch(
        "SELECT action, complaint_id, encumbrance_id, amount_paise FROM actions WHERE decision_id = $1",
        decision_id,
    )
    assert [(row["action"], row["complaint_id"], row["encumbrance_id"], row["amount_paise"]) for row in rows] == [
        ("hold_reported_amount", "c1", "hold_c1", 300_000),
    ]


async def test_no_action_writes_no_actions_row(isolated_schema) -> None:
    """A person with weak evidence gets no_action, so the decision is saved with no actions row at all."""
    connection, _ = isolated_schema
    # p=0.001, balance 100,000: no action costs 100 paise, while the warning costs 0.001 * 90,000 = 90 plus
    # 0.999 * 0.01 * 50,000 = 500 paise of friction, so no action wins.
    case = _account_case(100_000, 0.001, ())
    choice = choose_action(case, COSTS)
    assert choice.chosen_action == "no_action"
    assert choice.expected_harm_paise == 100

    decision_id = await save_action_choice(connection, "run-1", case, choice)

    assert await connection.fetchval("SELECT count(*) FROM actions WHERE decision_id = $1", decision_id) == 0
    assert await connection.fetchval("SELECT chosen_action FROM decisions WHERE id = $1", decision_id) == "no_action"


async def test_freeze_writes_one_unnamed_action_and_one_approval_task(isolated_schema) -> None:
    """A freeze protects by stopping the account, so it writes one row with no complaint, plus one pending task."""
    connection, _ = isolated_schema
    complaints = (
        ComplaintRef("c1", 100_000, False),
        ComplaintRef("c2", 150_000, False),
        ComplaintRef("c3", 50_000, False),
    )
    case = _account_case(5_000_000, 0.97, complaints)
    choice = choose_action(case, COSTS)
    assert choice.chosen_action == "full_account_freeze"
    assert choice.needs_approval is True

    decision_id = await save_action_choice(connection, "run-1", case, choice)

    rows = await connection.fetch(
        "SELECT complaint_id, encumbrance_id, amount_paise FROM actions WHERE decision_id = $1", decision_id
    )
    assert len(rows) == 1
    assert rows[0]["complaint_id"] is None
    assert rows[0]["encumbrance_id"] is None
    assert rows[0]["amount_paise"] == 0

    tasks = await connection.fetch("SELECT action, status FROM approval_tasks WHERE decision_id = $1", decision_id)
    assert [(task["action"], task["status"]) for task in tasks] == [("full_account_freeze", "pending")]


async def test_unique_keys_refuse_a_second_save_and_a_second_unnamed_row(isolated_schema) -> None:
    """The unique keys refuse a repeated decision and a second unnamed action row for the same decision."""
    connection, _ = isolated_schema
    case = _account_case(2_000_000, 0.7, (ComplaintRef("c1", 500_000, False),))
    choice = choose_action(case, COSTS)
    await save_action_choice(connection, "run-1", case, choice)

    with pytest.raises(asyncpg.UniqueViolationError):
        await save_action_choice(connection, "run-1", case, choice)

    # A no_action decision has no actions row, so two unnamed rows for it must collide on the partial unique index.
    no_action_case = _account_case(100_000, 0.001, ())
    no_action_choice = choose_action(no_action_case, COSTS)
    no_action_id = await save_action_choice(connection, "run-2", no_action_case, no_action_choice)
    await connection.execute(
        "INSERT INTO actions (decision_id, action) VALUES ($1, 'short_payment_delay')",
        no_action_id,
    )
    with pytest.raises(asyncpg.UniqueViolationError):
        await connection.execute(
            "INSERT INTO actions (decision_id, action) VALUES ($1, 'pre_payment_warning')",
            no_action_id,
        )


async def test_loading_an_unsaved_case_raises(isolated_schema) -> None:
    """A case that was never saved raises ValueError, so a caller cannot mistake a missing decision for a choice."""
    connection, _ = isolated_schema

    with pytest.raises(ValueError, match="no decision is stored"):
        await load_stored_decision(connection, "run-1", "bank-1", "case-missing")
