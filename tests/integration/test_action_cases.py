# File: tests/integration/test_action_cases.py
# Purpose: Proves decisions.action_cases builds ActionCases and CaseSkipped answers from real Postgres rows
#          and Redis payee-risk scores, following rulings R8-R13.
"""
What these tests check (real Postgres schema with all migrations, fakeredis for payee risk)
    1. An account case with a savings account, balance 2,000,000, one complaint label for a 500,000 credit
       payment and a prior-day raw score gives a person account case with that complaint and the calibrated
       probability from calibrate_account_score.
    2. A police_bulk label marks the complaint police_screened True.
    3. Labels arriving at or after decided_at, not_fraud labels and registry labels are ignored.
    4. A score snapshot at the same instant as decided_at is not prior: the case skips "no_prior_day_score".
    5. A current account maps to shop; a missing account_opened skips "no_account_type"; no balance row
       skips "no_balance".
    6. A scored decision request gives a payment case with its amount and probability; an unscored row
       skips "unscored_payment".

How to run
    py -3.12 -m pytest tests/integration/test_action_cases.py -q -p no:cacheprovider
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import asyncpg
import fakeredis
import pytest

from decisions.account_calibration import calibrate_account_score, load_account_calibrator
from decisions.action_cases import CaseSkipped, build_account_case, build_payment_case
from decisions.action_chooser import ActionCase, choose_action
from decisions.action_config import DEFAULT_COSTS_PATH, DecisionCosts, load_decision_costs
from decisions.action_runner import decide_and_store
from decisions.action_store import costs_file_sha256, load_stored_decision
from decisions.payment_calibration import APPLICATION_RULE, Calibrator
from features.payee_risk_store import write_payee_risk

pytestmark = pytest.mark.anyio

RUN_ID = "run-r3"
BANK_ID = "bank_1"
ACCOUNT_ID = "acc_person_1"
DECIDED_AT = datetime(2026, 2, 10, 12, 0, tzinfo=timezone.utc)
PRIOR_SNAPSHOT = DECIDED_AT - timedelta(days=1)
RAW_SCORE = 0.7

COSTS: DecisionCosts = load_decision_costs()
COSTS_SHA256: str = costs_file_sha256(DEFAULT_COSTS_PATH)


@pytest.fixture()
def tiny_calibrator(tmp_path: Path) -> Calibrator:
    """Writes the tiny three-point calibrator JSON to a temp file and loads it with its own sha256."""
    payload = {
        "x_thresholds": [0.0, 0.5, 1.0],
        "y_thresholds": [0.01, 0.2, 0.9],
        "y_min": 0.0,
        "y_max": 1.0,
        "application": APPLICATION_RULE,
    }
    path = tmp_path / "tiny_account_calibrator.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    return load_account_calibrator(path, sha256)


def _redis_with_score(account_id: str, snapshot_time: datetime, raw_score: float) -> Any:
    """Builds a fakeredis client and stores one payee-risk score with the producer's own writer."""
    redis_client = fakeredis.FakeRedis()
    write_payee_risk(redis_client, RUN_ID, BANK_ID, account_id, snapshot_time, raw_score, 0)
    return redis_client


def _amount_string(amount_paise: int) -> str:
    """Formats whole paise as a two-decimal rupees text for transactions.amount (NUMERIC(18,2))."""
    return f"{amount_paise // 100}.{amount_paise % 100:02d}"


async def _insert_account_opened(
    connection: asyncpg.Connection,
    account_id: str,
    account_type: str,
    event_time: datetime,
    event_id: str,
) -> None:
    """Stores one bank_account_events account_opened row with details.account_type."""
    await connection.execute(
        """
        INSERT INTO bank_account_events (bank_id, event_id, account_id, kind, event_time, details)
        VALUES ($1, $2, $3, 'account_opened', $4, $5::jsonb)
        """,
        BANK_ID,
        event_id,
        account_id,
        event_time,
        json.dumps({"account_type": account_type}),
    )


async def _insert_transaction(
    connection: asyncpg.Connection,
    account_id: str,
    side: str,
    payment_id: str,
    amount_paise: int,
    balance_after_paise: int | None,
    event_time: datetime,
) -> None:
    """Stores one world transactions row with the exact amount_paise and optional balance_after_paise."""
    await connection.execute(
        """
        INSERT INTO transactions (
            source, account_id, amount, payment_id, bank_id, side,
            amount_paise, event_time, status, balance_after_paise
        )
        VALUES ('world', $1, $2::numeric, $3, $4, $5, $6, $7, 'success', $8)
        """,
        account_id,
        _amount_string(amount_paise),
        payment_id,
        BANK_ID,
        side,
        amount_paise,
        event_time,
        balance_after_paise,
    )


async def _insert_label(
    connection: asyncpg.Connection,
    label_id: str,
    account_id: str,
    source: str,
    verdict: str,
    payment_ids: list[str],
    arrival_time: datetime,
) -> str:
    """Stores one labels row under this run and returns its full label_id."""
    full_label_id = f"{RUN_ID}-{label_id}"
    await connection.execute(
        """
        INSERT INTO labels (
            run_id, bank_id, label_id, source, account_id, payment_ids, verdict, arrival_time
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
        """,
        RUN_ID,
        BANK_ID,
        full_label_id,
        source,
        account_id,
        payment_ids,
        verdict,
        arrival_time,
    )
    return full_label_id


async def _insert_decision_request(
    connection: asyncpg.Connection,
    payment_id: str,
    sender_account_id: str,
    amount_paise: int,
    event_time: datetime,
    score_calibrated: float | None,
) -> None:
    """Stores one bank_decision_requests row with the request JSON and optional calibrated score."""
    request = {
        "sender_account_id": sender_account_id,
        "amount_paise": amount_paise,
        "event_time": event_time.isoformat(),
        "receiver_bank_id": "bank_2",
    }
    await connection.execute(
        """
        INSERT INTO bank_decision_requests (
            bank_id, payment_id, request, decision, mode, score_calibrated
        )
        VALUES ($1, $2, $3::jsonb, 'unscored', 'live', $4)
        """,
        BANK_ID,
        payment_id,
        json.dumps(request),
        score_calibrated,
    )


async def test_account_case_gives_a_person_with_the_complaint_and_calibrated_probability(
    isolated_schema, tiny_calibrator: Calibrator
) -> None:
    """
    A savings account with balance 2,000,000, one complaint label for a 500,000 credit payment and a
    prior-day raw score gives a person account case with one unscreened ComplaintRef and the calibrated
    probability.
    """
    connection, _ = isolated_schema
    await _insert_account_opened(connection, ACCOUNT_ID, "savings", DECIDED_AT - timedelta(days=30), "evt-open-1")
    await _insert_transaction(
        connection, ACCOUNT_ID, "credit", "pay-1", 500_000, 2_000_000, DECIDED_AT - timedelta(hours=1)
    )
    label_id = await _insert_label(
        connection,
        "label-1",
        ACCOUNT_ID,
        "complaint",
        "fraud",
        ["pay-1"],
        DECIDED_AT - timedelta(hours=1),
    )
    redis_client = _redis_with_score(ACCOUNT_ID, PRIOR_SNAPSHOT, RAW_SCORE)

    result = await build_account_case(
        connection, redis_client, tiny_calibrator, COSTS, RUN_ID, BANK_ID, ACCOUNT_ID, DECIDED_AT
    )

    assert isinstance(result, ActionCase)
    assert result.case_id == f"acct:{ACCOUNT_ID}:{DECIDED_AT.isoformat()}"
    assert result.bank_id == BANK_ID
    assert result.account_id == ACCOUNT_ID
    assert result.case_kind == "account"
    assert result.account_type == "person"
    assert result.balance_paise == 2_000_000
    assert result.payment_amount_paise is None
    assert result.decided_at_minute == math.floor(DECIDED_AT.timestamp() / 60)
    assert result.mule_probability == calibrate_account_score(tiny_calibrator, RAW_SCORE)
    assert result.mule_probability != RAW_SCORE
    assert len(result.complaints) == 1
    complaint = result.complaints[0]
    assert complaint.complaint_id == label_id
    assert complaint.disputed_paise == 500_000
    assert complaint.police_screened is False


async def test_police_bulk_label_marks_the_complaint_police_screened(
    isolated_schema, tiny_calibrator: Calibrator
) -> None:
    """A police_bulk fraud label becomes one police_screened ComplaintRef with its disputed sum."""
    connection, _ = isolated_schema
    await _insert_account_opened(connection, ACCOUNT_ID, "savings", DECIDED_AT - timedelta(days=30), "evt-open-1")
    await _insert_transaction(
        connection, ACCOUNT_ID, "credit", "pay-2", 300_000, 800_000, DECIDED_AT - timedelta(hours=2)
    )
    label_id = await _insert_label(
        connection,
        "label-police",
        ACCOUNT_ID,
        "police_bulk",
        "fraud",
        ["pay-2"],
        DECIDED_AT - timedelta(hours=2),
    )
    redis_client = _redis_with_score(ACCOUNT_ID, PRIOR_SNAPSHOT, RAW_SCORE)

    result = await build_account_case(
        connection, redis_client, tiny_calibrator, COSTS, RUN_ID, BANK_ID, ACCOUNT_ID, DECIDED_AT
    )

    assert isinstance(result, ActionCase)
    assert len(result.complaints) == 1
    assert result.complaints[0].complaint_id == label_id
    assert result.complaints[0].police_screened is True
    assert result.complaints[0].disputed_paise == 300_000


async def test_ignored_labels_are_not_complaints(isolated_schema, tiny_calibrator: Calibrator) -> None:
    """
    A label arriving after decided_at, a not_fraud label and a registry label are all ignored; only the
    one valid complaint label becomes a ComplaintRef.
    """
    connection, _ = isolated_schema
    await _insert_account_opened(connection, ACCOUNT_ID, "savings", DECIDED_AT - timedelta(days=30), "evt-open-1")
    await _insert_transaction(
        connection, ACCOUNT_ID, "credit", "pay-3", 100_000, 900_000, DECIDED_AT - timedelta(hours=3)
    )
    valid_label_id = await _insert_label(
        connection,
        "label-valid",
        ACCOUNT_ID,
        "complaint",
        "fraud",
        ["pay-3"],
        DECIDED_AT - timedelta(hours=1),
    )
    await _insert_label(
        connection,
        "label-late",
        ACCOUNT_ID,
        "complaint",
        "fraud",
        ["pay-3"],
        DECIDED_AT + timedelta(minutes=1),
    )
    await _insert_label(
        connection,
        "label-same-instant",
        ACCOUNT_ID,
        "complaint",
        "fraud",
        ["pay-3"],
        DECIDED_AT,
    )
    await _insert_label(
        connection,
        "label-not-fraud",
        ACCOUNT_ID,
        "complaint",
        "not_fraud",
        ["pay-3"],
        DECIDED_AT - timedelta(hours=2),
    )
    await _insert_label(
        connection,
        "label-registry",
        ACCOUNT_ID,
        "registry",
        "fraud",
        ["pay-3"],
        DECIDED_AT - timedelta(hours=2),
    )
    redis_client = _redis_with_score(ACCOUNT_ID, PRIOR_SNAPSHOT, RAW_SCORE)

    result = await build_account_case(
        connection, redis_client, tiny_calibrator, COSTS, RUN_ID, BANK_ID, ACCOUNT_ID, DECIDED_AT
    )

    assert isinstance(result, ActionCase)
    assert [complaint.complaint_id for complaint in result.complaints] == [valid_label_id]


async def test_score_at_the_same_instant_as_decided_at_is_not_prior(
    isolated_schema, tiny_calibrator: Calibrator
) -> None:
    """A score snapshot written at decided_at itself is refused: the case skips no_prior_day_score."""
    connection, _ = isolated_schema
    await _insert_account_opened(connection, ACCOUNT_ID, "savings", DECIDED_AT - timedelta(days=30), "evt-open-1")
    await _insert_transaction(
        connection, ACCOUNT_ID, "credit", "pay-4", 100_000, 500_000, DECIDED_AT - timedelta(hours=1)
    )
    redis_client = _redis_with_score(ACCOUNT_ID, DECIDED_AT, RAW_SCORE)

    result = await build_account_case(
        connection, redis_client, tiny_calibrator, COSTS, RUN_ID, BANK_ID, ACCOUNT_ID, DECIDED_AT
    )

    assert isinstance(result, CaseSkipped)
    assert result.case_id == f"acct:{ACCOUNT_ID}:{DECIDED_AT.isoformat()}"
    assert result.reason == "no_prior_day_score"


async def test_current_account_is_shop_and_missing_type_or_balance_skips(
    isolated_schema, tiny_calibrator: Calibrator
) -> None:
    """
    A current account maps to shop. An account with no account_opened event skips no_account_type. An
    account whose only transaction has a NULL balance skips no_balance.
    """
    connection, _ = isolated_schema

    shop_account = "acc_shop_1"
    await _insert_account_opened(connection, shop_account, "current", DECIDED_AT - timedelta(days=30), "evt-open-shop")
    await _insert_transaction(
        connection, shop_account, "credit", "pay-shop", 200_000, 1_500_000, DECIDED_AT - timedelta(hours=1)
    )
    shop_result = await build_account_case(
        connection,
        _redis_with_score(shop_account, PRIOR_SNAPSHOT, RAW_SCORE),
        tiny_calibrator,
        COSTS,
        RUN_ID,
        BANK_ID,
        shop_account,
        DECIDED_AT,
    )
    assert isinstance(shop_result, ActionCase)
    assert shop_result.account_type == "shop"

    no_type_account = "acc_person_no_type"
    await _insert_transaction(
        connection, no_type_account, "credit", "pay-no-type", 100_000, 700_000, DECIDED_AT - timedelta(hours=1)
    )
    no_type_result = await build_account_case(
        connection,
        _redis_with_score(no_type_account, PRIOR_SNAPSHOT, RAW_SCORE),
        tiny_calibrator,
        COSTS,
        RUN_ID,
        BANK_ID,
        no_type_account,
        DECIDED_AT,
    )
    assert isinstance(no_type_result, CaseSkipped)
    assert no_type_result.reason == "no_account_type"
    assert no_type_result.case_id == f"acct:{no_type_account}:{DECIDED_AT.isoformat()}"

    no_balance_account = "acc_person_no_balance"
    await _insert_account_opened(
        connection, no_balance_account, "savings", DECIDED_AT - timedelta(days=30), "evt-open-nobalance"
    )
    await _insert_transaction(
        connection, no_balance_account, "credit", "pay-no-balance", 100_000, None, DECIDED_AT - timedelta(hours=1)
    )
    no_balance_result = await build_account_case(
        connection,
        _redis_with_score(no_balance_account, PRIOR_SNAPSHOT, RAW_SCORE),
        tiny_calibrator,
        COSTS,
        RUN_ID,
        BANK_ID,
        no_balance_account,
        DECIDED_AT,
    )
    assert isinstance(no_balance_result, CaseSkipped)
    assert no_balance_result.reason == "no_balance"
    assert no_balance_result.case_id == f"acct:{no_balance_account}:{DECIDED_AT.isoformat()}"


async def test_payment_case_from_scored_request_and_unscored_skip(isolated_schema) -> None:
    """
    A scored decision request gives a payment case with the sender, amount and calibrated probability from
    the row, and no complaints. An unscored request skips unscored_payment.
    """
    connection, _ = isolated_schema
    sender = "acc_person_2"
    await _insert_account_opened(connection, sender, "savings", DECIDED_AT - timedelta(days=30), "evt-open-sender")
    await _insert_transaction(
        connection, sender, "debit", "pay-scored", 250_000, 1_250_000, DECIDED_AT - timedelta(minutes=5)
    )
    await _insert_decision_request(connection, "pay-scored", sender, 250_000, DECIDED_AT, 0.42)
    await _insert_decision_request(connection, "pay-unscored", sender, 250_000, DECIDED_AT, None)

    scored_result = await build_payment_case(connection, COSTS, RUN_ID, BANK_ID, "pay-scored")

    assert isinstance(scored_result, ActionCase)
    assert scored_result.case_id == "pay:pay-scored"
    assert scored_result.case_kind == "payment"
    assert scored_result.account_id == sender
    assert scored_result.account_type == "person"
    assert scored_result.balance_paise == 1_250_000
    assert scored_result.payment_amount_paise == 250_000
    assert scored_result.mule_probability == 0.42
    assert scored_result.complaints == ()
    assert scored_result.decided_at_minute == math.floor(DECIDED_AT.timestamp() / 60)

    unscored_result = await build_payment_case(connection, COSTS, RUN_ID, BANK_ID, "pay-unscored")

    assert isinstance(unscored_result, CaseSkipped)
    assert unscored_result.case_id == "pay:pay-unscored"
    assert unscored_result.reason == "unscored_payment"


async def test_decide_and_store_saves_the_chosen_action_and_is_idempotent(
    isolated_schema, tiny_calibrator: Calibrator
) -> None:
    """
    Test 1's account case run through decide_and_store stores a decision whose chosen action equals
    choose_action on the same case. Running it a second time returns the same decision id and keeps the
    row counts of all four action-chooser tables. A CaseSkipped passes straight through with no write.
    """
    connection, _ = isolated_schema
    await _insert_account_opened(connection, ACCOUNT_ID, "savings", DECIDED_AT - timedelta(days=30), "evt-open-1")
    await _insert_transaction(
        connection, ACCOUNT_ID, "credit", "pay-1", 500_000, 2_000_000, DECIDED_AT - timedelta(hours=1)
    )
    await _insert_label(
        connection,
        "label-1",
        ACCOUNT_ID,
        "complaint",
        "fraud",
        ["pay-1"],
        DECIDED_AT - timedelta(hours=1),
    )
    redis_client = _redis_with_score(ACCOUNT_ID, PRIOR_SNAPSHOT, RAW_SCORE)
    case = await build_account_case(
        connection, redis_client, tiny_calibrator, COSTS, RUN_ID, BANK_ID, ACCOUNT_ID, DECIDED_AT
    )
    assert isinstance(case, ActionCase)
    expected_choice = choose_action(case, COSTS)

    decision_id = await decide_and_store(
        connection, redis_client, tiny_calibrator, COSTS, COSTS_SHA256, RUN_ID, BANK_ID, case
    )

    assert isinstance(decision_id, int)
    stored = await load_stored_decision(connection, RUN_ID, BANK_ID, case.case_id)
    assert stored.decision_id == decision_id
    assert stored.chosen_action == expected_choice.chosen_action
    assert stored.expected_harm_paise == expected_choice.expected_harm_paise

    async def _table_counts() -> dict[str, int]:
        """Row counts of the four action-chooser tables."""
        counts: dict[str, int] = {}
        for table in ("decisions", "actions", "approval_tasks", "appeals"):
            counts[table] = await connection.fetchval(f"SELECT count(*) FROM {table}")
        return counts

    counts_before = await _table_counts()
    second_id = await decide_and_store(
        connection, redis_client, tiny_calibrator, COSTS, COSTS_SHA256, RUN_ID, BANK_ID, case
    )

    assert second_id == decision_id
    assert await _table_counts() == counts_before

    skipped = CaseSkipped(case_id="acct:skipped", reason="no_balance")
    skipped_result = await decide_and_store(
        connection, redis_client, tiny_calibrator, COSTS, COSTS_SHA256, RUN_ID, BANK_ID, skipped
    )
    assert skipped_result is skipped
    assert await _table_counts() == counts_before
