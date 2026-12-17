# File: tests/integration/test_action_store.py
# Purpose: Proves decisions.action_store writes the decision snapshot, the action rows, per-action approval tasks
#          and appeals, reads them back, and keeps one bank's rows hidden from another, against a throwaway
#          Postgres schema with migration 0023 applied.
"""
What these tests check
    The store is the only place that writes a chooser answer to the database. These tests build real cases, run
    the real chooser, save the answer, and then read the tables back, so they prove:

    1. The worked example saves one active lien row and the full decision snapshot: 8 candidates, the lien
       candidate's harm in the JSONB, the cost-file hash, the times, and the reasons.
    2. Stacked complaints fill their rows in complaint order and stop at the balance.
    3. A complaint whose capped amount is zero still gets its row with amount 0.
    4. A hold saves the police-screened complaint only.
    5. no_action writes no actions row.
    6. A freeze waits as 'pending_approval' with one open task; approving makes the action active, and a second
       approval raises ValueError.
    7. A rejected task rejects its action.
    8. A repeated save returns the same decision id and writes nothing in any of the four tables; the partial
       unique index still refuses a second unnamed action row.
    9. An appeal can be opened on an active action only, resolves as a release or an uphold, a second open
       appeal is refused by the database, and a resolved appeal cannot be resolved again.
    10. Row-level security hides bank_0's decision and action from role ashfall_bank_api scoped to bank_1.
    11. A naive decided_at raises ValueError and writes nothing.
    12. Loading a case that was never saved raises ValueError.

How to run
    py -3.12 -m pytest tests/integration/test_action_store.py -q -p no:cacheprovider
"""

import json
from datetime import datetime, timedelta, timezone

import asyncpg
import pytest

from api.v1.bank_scope import bank_scoped_transaction
from decisions.action_chooser import ActionCase, ActionChoice, ComplaintRef, choose_action
from decisions.action_config import DEFAULT_COSTS_PATH, DecisionCosts, load_decision_costs
from decisions.action_store import (
    costs_file_sha256,
    load_stored_decision,
    open_appeal,
    record_approval,
    resolve_appeal,
    save_action_choice,
)

pytestmark = pytest.mark.anyio

COSTS: DecisionCosts = load_decision_costs()
COSTS_SHA256: str = costs_file_sha256(DEFAULT_COSTS_PATH)
DECIDED_AT = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
RESOLVED_AT = DECIDED_AT + timedelta(hours=2)
CANDIDATE_FIELDS = [
    "action",
    "precondition_met",
    "unmet_reason",
    "protected_paise",
    "fraud_harm_paise",
    "genuine_harm_paise",
    "review_cost_paise",
    "expected_harm_paise",
    "needs_approval",
]


def _account_case(
    case_id: str,
    bank_id: str,
    balance_paise: int,
    mule_probability: float,
    complaints: tuple[ComplaintRef, ...],
) -> ActionCase:
    """Builds one valid account case for a person, decided at minute 100."""
    return ActionCase(
        case_id=case_id,
        bank_id=bank_id,
        account_id="acct-1",
        case_kind="account",
        account_type="person",
        mule_probability=mule_probability,
        balance_paise=balance_paise,
        payment_amount_paise=None,
        complaints=complaints,
        decided_at_minute=100,
    )


def _worked_example_case() -> tuple[ActionCase, ActionChoice]:
    """
    Balance 2,000,000, p=0.7, one complaint of 500,000. Lien by hand: protected 500,000, fraud
    0.7 * 1,500,000 = 1,050,000, genuine 0.3 * 30 * 50,000 * (500,000 / 2,000,000) = 112,500, total 1,162,500.
    """
    case = _account_case("case-1", "bank-1", 2_000_000, 0.7, (ComplaintRef("c1", 500_000, False),))
    return case, choose_action(case, COSTS)


def _freeze_case(case_id: str) -> tuple[ActionCase, ActionChoice]:
    """Three complaints, balance 5,000,000, p=0.97: the freeze is the winner and needs an analyst."""
    complaints = (
        ComplaintRef("c1", 100_000, False),
        ComplaintRef("c2", 150_000, False),
        ComplaintRef("c3", 50_000, False),
    )
    case = _account_case(case_id, "bank-1", 5_000_000, 0.97, complaints)
    return case, choose_action(case, COSTS)


async def _table_counts(connection: asyncpg.Connection) -> dict[str, int]:
    """Row counts of the four action-chooser tables, for comparing before and after a call."""
    counts: dict[str, int] = {}
    for table in ("decisions", "actions", "approval_tasks", "appeals"):
        counts[table] = await connection.fetchval(f"SELECT count(*) FROM {table}")
    return counts


async def test_worked_example_saves_active_lien_and_candidate_snapshot(isolated_schema) -> None:
    """
    The worked example saves one active lien row of 500,000 named lien_c1, and the decision snapshot holds the
    case, the 8 candidates in severity order, the cost-file hash, the times and the reasons. Loading it returns
    the same decision with its action row.
    """
    connection, _ = isolated_schema
    case, choice = _worked_example_case()
    assert choice.chosen_action == "lien_on_disputed_amount"
    assert choice.expected_harm_paise == 1_162_500
    assert choice.needs_approval is False

    decision_id = await save_action_choice(connection, "run-1", case, choice, DECIDED_AT, COSTS_SHA256)

    decision = await connection.fetchrow("SELECT * FROM decisions WHERE id = $1", decision_id)
    assert decision["run_id"] == "run-1"
    assert decision["bank_id"] == "bank-1"
    assert decision["case_id"] == "case-1"
    assert decision["account_id"] == "acct-1"
    assert decision["case_kind"] == "account"
    assert decision["account_type"] == "person"
    assert decision["mule_probability"] == 0.7
    assert decision["balance_paise"] == 2_000_000
    assert decision["payment_amount_paise"] is None
    assert list(decision["complaint_ids"]) == ["c1"]
    assert decision["chosen_action"] == "lien_on_disputed_amount"
    assert decision["needs_approval"] is False
    assert decision["expected_harm_paise"] == 1_162_500
    assert decision["costs_sha256"] == COSTS_SHA256
    assert decision["decided_at"] == DECIDED_AT
    assert decision["expires_at"] == DECIDED_AT + timedelta(days=30)
    assert tuple(json.loads(decision["reasons"])) == choice.reasons

    candidates = json.loads(decision["candidates"])
    assert len(candidates) == 8
    assert [candidate["action"] for candidate in candidates] == [candidate.action for candidate in choice.candidates]
    # JSONB stores object keys in its own order, so the test checks the key set of every candidate, not key order.
    for candidate in candidates:
        assert set(candidate) == set(CANDIDATE_FIELDS)
    lien = next(candidate for candidate in candidates if candidate["action"] == "lien_on_disputed_amount")
    assert lien["expected_harm_paise"] == 1_162_500
    assert lien["protected_paise"] == 500_000

    rows = await connection.fetch("SELECT * FROM actions WHERE decision_id = $1", decision_id)
    assert len(rows) == 1
    row = rows[0]
    assert (row["action"], row["complaint_id"], row["encumbrance_id"], row["amount_paise"]) == (
        "lien_on_disputed_amount",
        "c1",
        "lien_c1",
        500_000,
    )
    assert row["status"] == "active"
    assert row["run_id"] == "run-1"
    assert row["bank_id"] == "bank-1"
    assert row["account_id"] == "acct-1"
    assert row["starts_at"] == DECIDED_AT
    assert row["expires_at"] == DECIDED_AT + timedelta(days=30)
    assert row["released_at"] is None
    assert await connection.fetchval("SELECT count(*) FROM approval_tasks") == 0

    stored = await load_stored_decision(connection, "run-1", "bank-1", "case-1")
    assert stored.decision_id == decision_id
    assert stored.chosen_action == "lien_on_disputed_amount"
    assert stored.expected_harm_paise == 1_162_500
    assert stored.needs_approval is False
    assert stored.reasons == choice.reasons
    assert len(stored.actions) == 1
    stored_action = stored.actions[0]
    assert stored_action.id == row["id"]
    assert stored_action.action == "lien_on_disputed_amount"
    assert stored_action.account_id == case.account_id
    assert stored_action.complaint_id == "c1"
    assert stored_action.encumbrance_id == "lien_c1"
    assert stored_action.amount_paise == 500_000
    assert stored_action.status == "active"
    assert stored_action.starts_at == DECIDED_AT
    assert stored_action.expires_at == DECIDED_AT + timedelta(days=30)
    assert stored_action.released_at is None


async def test_stacked_complaints_fill_rows_in_order_up_to_the_balance(isolated_schema) -> None:
    """
    Two complaints of 200,000 and 300,000 on a balance of 400,000 fill the balance in complaint order: c1 gets
    200,000 and c2 gets the remaining 200,000. With p=0.9 the lien costs 0.1 * 30 * 50,000 = 150,000, below
    the freeze (150,000 genuine + 30,000 review), the suspension (214,000) and doing nothing (360,000).
    """
    connection, _ = isolated_schema
    complaints = (ComplaintRef("c1", 200_000, False), ComplaintRef("c2", 300_000, False))
    case = _account_case("case-stacked", "bank-1", 400_000, 0.9, complaints)
    choice = choose_action(case, COSTS)
    assert choice.chosen_action == "lien_on_disputed_amount"
    assert choice.expected_harm_paise == 150_000

    decision_id = await save_action_choice(connection, "run-1", case, choice, DECIDED_AT, COSTS_SHA256)

    rows = await connection.fetch(
        "SELECT complaint_id, encumbrance_id, amount_paise FROM actions WHERE decision_id = $1 ORDER BY id",
        decision_id,
    )
    assert [(row["complaint_id"], row["encumbrance_id"], row["amount_paise"]) for row in rows] == [
        ("c1", "lien_c1", 200_000),
        ("c2", "lien_c2", 200_000),
    ]
    assert sum(row["amount_paise"] for row in rows) == case.balance_paise


async def test_cap_to_zero_still_records_the_complaint_row(isolated_schema) -> None:
    """
    Two complaints of 400,000 and 100,000 on a balance of 400,000 write 400,000 then 0: the second complaint is
    still recorded, with amount 0, so every complaint stays traceable.
    """
    connection, _ = isolated_schema
    complaints = (ComplaintRef("c1", 400_000, False), ComplaintRef("c2", 100_000, False))
    case = _account_case("case-zero", "bank-1", 400_000, 0.9, complaints)
    choice = choose_action(case, COSTS)
    assert choice.chosen_action == "lien_on_disputed_amount"
    assert choice.expected_harm_paise == 150_000

    decision_id = await save_action_choice(connection, "run-1", case, choice, DECIDED_AT, COSTS_SHA256)

    rows = await connection.fetch(
        "SELECT complaint_id, encumbrance_id, amount_paise FROM actions WHERE decision_id = $1 ORDER BY id",
        decision_id,
    )
    assert [(row["complaint_id"], row["encumbrance_id"], row["amount_paise"]) for row in rows] == [
        ("c1", "lien_c1", 400_000),
        ("c2", "lien_c2", 0),
    ]


async def test_hold_saves_the_screened_complaint_only(isolated_schema) -> None:
    """
    A hold on one police-screened complaint of 300,000 writes that one row, named hold_c1. With p=0.95 and a
    balance of 500,000 the hold costs 0.95 * 200,000 + 0.05 * 30 * 50,000 * (300,000 / 500,000) = 235,000,
    which ties the lien, and the tie goes to the milder hold.
    """
    connection, _ = isolated_schema
    complaints = (ComplaintRef("c1", 300_000, True),)
    case = _account_case("case-hold", "bank-1", 500_000, 0.95, complaints)
    choice = choose_action(case, COSTS)
    assert choice.chosen_action == "hold_reported_amount"
    assert choice.expected_harm_paise == 235_000

    decision_id = await save_action_choice(connection, "run-1", case, choice, DECIDED_AT, COSTS_SHA256)

    rows = await connection.fetch(
        "SELECT action, complaint_id, encumbrance_id, amount_paise FROM actions WHERE decision_id = $1",
        decision_id,
    )
    assert [(row["action"], row["complaint_id"], row["encumbrance_id"], row["amount_paise"]) for row in rows] == [
        ("hold_reported_amount", "c1", "hold_c1", 300_000),
    ]


async def test_no_action_writes_no_actions_row(isolated_schema) -> None:
    """
    A person with weak evidence gets no_action, so the decision is saved with no actions row at all. With
    p=0.001 and a balance of 100,000, no action costs 100 paise, while the warning costs 90 + 500 = 590.
    """
    connection, _ = isolated_schema
    case = _account_case("case-none", "bank-1", 100_000, 0.001, ())
    choice = choose_action(case, COSTS)
    assert choice.chosen_action == "no_action"
    assert choice.expected_harm_paise == 100

    decision_id = await save_action_choice(connection, "run-1", case, choice, DECIDED_AT, COSTS_SHA256)

    assert await connection.fetchval("SELECT count(*) FROM actions WHERE decision_id = $1", decision_id) == 0
    assert await connection.fetchval("SELECT chosen_action FROM decisions WHERE id = $1", decision_id) == "no_action"


async def test_freeze_waits_for_approval_then_approve_makes_it_active(isolated_schema) -> None:
    """
    A freeze writes one unnamed action row of 5,000,000 in status 'pending_approval', plus one open task created
    at decided_at. Approving makes the task 'approved' and the action 'active'; approving again raises ValueError.
    """
    connection, _ = isolated_schema
    case, choice = _freeze_case("case-freeze")
    assert choice.chosen_action == "full_account_freeze"
    assert choice.needs_approval is True

    decision_id = await save_action_choice(connection, "run-1", case, choice, DECIDED_AT, COSTS_SHA256)

    action_row = await connection.fetchrow("SELECT * FROM actions WHERE decision_id = $1", decision_id)
    assert action_row["complaint_id"] is None
    assert action_row["encumbrance_id"] is None
    assert action_row["amount_paise"] == 5_000_000
    assert action_row["status"] == "pending_approval"
    assert action_row["starts_at"] == DECIDED_AT
    assert action_row["expires_at"] == DECIDED_AT + timedelta(days=30)

    task = await connection.fetchrow("SELECT * FROM approval_tasks")
    assert task["action_id"] == action_row["id"]
    assert task["run_id"] == "run-1"
    assert task["bank_id"] == "bank-1"
    assert task["status"] == "open"
    assert task["created_at"] == DECIDED_AT
    assert task["resolved_at"] is None

    await record_approval(connection, task["id"], True, RESOLVED_AT)

    task_after = await connection.fetchrow("SELECT * FROM approval_tasks WHERE id = $1", task["id"])
    assert task_after["status"] == "approved"
    assert task_after["resolved_at"] == RESOLVED_AT
    action_after = await connection.fetchrow("SELECT * FROM actions WHERE id = $1", action_row["id"])
    assert action_after["status"] == "active"
    assert action_after["released_at"] is None

    with pytest.raises(ValueError, match="not 'open'"):
        await record_approval(connection, task["id"], True, RESOLVED_AT)


async def test_rejected_approval_rejects_the_action(isolated_schema) -> None:
    """A rejected task becomes 'rejected' with its resolved_at, and its pending action becomes 'rejected'."""
    connection, _ = isolated_schema
    case, choice = _freeze_case("case-reject")
    decision_id = await save_action_choice(connection, "run-1", case, choice, DECIDED_AT, COSTS_SHA256)
    action_id = await connection.fetchval("SELECT id FROM actions WHERE decision_id = $1", decision_id)
    task_id = await connection.fetchval("SELECT id FROM approval_tasks WHERE action_id = $1", action_id)

    await record_approval(connection, task_id, False, RESOLVED_AT)

    task_after = await connection.fetchrow("SELECT * FROM approval_tasks WHERE id = $1", task_id)
    assert task_after["status"] == "rejected"
    assert task_after["resolved_at"] == RESOLVED_AT
    action_after = await connection.fetchrow("SELECT * FROM actions WHERE id = $1", action_id)
    assert action_after["status"] == "rejected"
    assert action_after["released_at"] is None


async def test_repeated_save_returns_the_same_decision_and_writes_nothing(isolated_schema) -> None:
    """
    A second save of the same (run_id, bank_id, case_id) returns the same decision id and leaves the row counts
    of all four tables unchanged. The partial unique index still refuses a second unnamed action row.
    """
    connection, _ = isolated_schema
    case, choice = _freeze_case("case-freeze")
    first_id = await save_action_choice(connection, "run-1", case, choice, DECIDED_AT, COSTS_SHA256)

    # A second case with an open appeal, so all four tables hold rows before the repeated save.
    lien_case, lien_choice = _worked_example_case()
    lien_decision_id = await save_action_choice(connection, "run-2", lien_case, lien_choice, DECIDED_AT, COSTS_SHA256)
    lien_action_id = await connection.fetchval("SELECT id FROM actions WHERE decision_id = $1", lien_decision_id)
    await open_appeal(connection, lien_action_id, "The customer asked for a review.", DECIDED_AT)

    counts_before = await _table_counts(connection)
    assert counts_before == {"decisions": 2, "actions": 2, "approval_tasks": 1, "appeals": 1}

    second_id = await save_action_choice(connection, "run-1", case, choice, DECIDED_AT, COSTS_SHA256)

    assert second_id == first_id
    assert await _table_counts(connection) == counts_before

    with pytest.raises(asyncpg.UniqueViolationError):
        await connection.execute(
            """
            INSERT INTO actions (
                decision_id, run_id, bank_id, account_id, action, complaint_id,
                encumbrance_id, amount_paise, status, starts_at, expires_at
            )
            VALUES ($1, 'run-1', 'bank-1', 'acct-1', 'full_account_freeze', NULL, NULL, 0, 'active', $2, $3)
            """,
            first_id,
            DECIDED_AT,
            DECIDED_AT + timedelta(days=30),
        )


async def test_appeal_releases_an_active_action_and_refuses_bad_appeals(isolated_schema) -> None:
    """
    An appeal opens on an active lien; a second open appeal on the same action is refused by the database; a
    release makes the appeal and the action 'released' with released_at; an uphold keeps the action active; a
    pending approval action cannot be appealed; and a resolved appeal cannot be resolved again.
    """
    connection, _ = isolated_schema
    case, choice = _worked_example_case()
    decision_id = await save_action_choice(connection, "run-1", case, choice, DECIDED_AT, COSTS_SHA256)
    action_id = await connection.fetchval("SELECT id FROM actions WHERE decision_id = $1", decision_id)
    assert await connection.fetchval("SELECT status FROM actions WHERE id = $1", action_id) == "active"

    appeal_id = await open_appeal(connection, action_id, "The customer asked for a review.", DECIDED_AT)

    appeal = await connection.fetchrow("SELECT * FROM appeals WHERE id = $1", appeal_id)
    assert appeal["action_id"] == action_id
    assert appeal["run_id"] == "run-1"
    assert appeal["bank_id"] == "bank-1"
    assert appeal["reason"] == "The customer asked for a review."
    assert appeal["status"] == "open"
    assert appeal["opened_at"] == DECIDED_AT
    assert appeal["resolved_at"] is None

    with pytest.raises(asyncpg.UniqueViolationError):
        await open_appeal(connection, action_id, "A second open appeal.", DECIDED_AT)

    await resolve_appeal(connection, appeal_id, True, RESOLVED_AT)

    appeal_after = await connection.fetchrow("SELECT * FROM appeals WHERE id = $1", appeal_id)
    assert appeal_after["status"] == "released"
    assert appeal_after["resolved_at"] == RESOLVED_AT
    action_after = await connection.fetchrow("SELECT * FROM actions WHERE id = $1", action_id)
    assert action_after["status"] == "released"
    assert action_after["released_at"] == RESOLVED_AT

    with pytest.raises(ValueError, match="not 'open'"):
        await resolve_appeal(connection, appeal_id, True, RESOLVED_AT)

    # The uphold path: a second lien decision, appealed and upheld, leaves its action active.
    uphold_case, uphold_choice = _worked_example_case()
    uphold_decision_id = await save_action_choice(
        connection, "run-2", uphold_case, uphold_choice, DECIDED_AT, COSTS_SHA256
    )
    uphold_action_id = await connection.fetchval("SELECT id FROM actions WHERE decision_id = $1", uphold_decision_id)
    uphold_appeal_id = await open_appeal(connection, uphold_action_id, "A second review request.", DECIDED_AT)
    await resolve_appeal(connection, uphold_appeal_id, False, RESOLVED_AT)

    uphold_appeal = await connection.fetchrow("SELECT * FROM appeals WHERE id = $1", uphold_appeal_id)
    assert uphold_appeal["status"] == "upheld"
    assert uphold_appeal["resolved_at"] == RESOLVED_AT
    uphold_action = await connection.fetchrow("SELECT * FROM actions WHERE id = $1", uphold_action_id)
    assert uphold_action["status"] == "active"
    assert uphold_action["released_at"] is None

    # An action still waiting for approval cannot be appealed.
    freeze_case, freeze_choice = _freeze_case("case-freeze")
    freeze_decision_id = await save_action_choice(
        connection, "run-3", freeze_case, freeze_choice, DECIDED_AT, COSTS_SHA256
    )
    freeze_action_id = await connection.fetchval("SELECT id FROM actions WHERE decision_id = $1", freeze_decision_id)
    with pytest.raises(ValueError, match="not 'active'"):
        await open_appeal(connection, freeze_action_id, "Too early to appeal.", DECIDED_AT)


async def test_rls_hides_another_banks_decision_and_action(isolated_schema) -> None:
    """
    A bank_0 decision and its action are stored and visible to the owner connection. Under role
    ashfall_bank_api with app.bank_id = bank_1, neither table shows a row.
    """
    connection, _ = isolated_schema
    case = _account_case("case-rls", "bank_0", 2_000_000, 0.7, (ComplaintRef("c1", 500_000, False),))
    choice = choose_action(case, COSTS)
    decision_id = await save_action_choice(connection, "run-1", case, choice, DECIDED_AT, COSTS_SHA256)

    assert await connection.fetchval("SELECT count(*) FROM decisions WHERE id = $1", decision_id) == 1
    assert await connection.fetchval("SELECT count(*) FROM actions WHERE decision_id = $1", decision_id) == 1

    async with bank_scoped_transaction(connection, "bank_1") as scoped_connection:
        assert await scoped_connection.fetchval("SELECT count(*) FROM decisions") == 0
        assert await scoped_connection.fetchval("SELECT count(*) FROM actions") == 0


async def test_naive_decided_at_raises(isolated_schema) -> None:
    """A decided_at without a timezone raises ValueError before anything is written."""
    connection, _ = isolated_schema
    case, choice = _worked_example_case()

    with pytest.raises(ValueError, match="timezone"):
        await save_action_choice(
            connection,
            "run-1",
            case,
            choice,
            datetime(2026, 1, 1, 12, 0),
            COSTS_SHA256,
        )

    assert await connection.fetchval("SELECT count(*) FROM decisions") == 0


async def test_loading_an_unsaved_case_raises(isolated_schema) -> None:
    """A case that was never saved raises ValueError, so a caller cannot mistake a missing decision for a choice."""
    connection, _ = isolated_schema

    with pytest.raises(ValueError, match="no decision is stored"):
        await load_stored_decision(connection, "run-1", "bank-1", "case-missing")
