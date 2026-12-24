# File: tests/integration/test_decision_risk_source.py
# Purpose: Level 23d: a stored decision says which account score it was made with, and when that score was made.
"""Real Postgres with migration 0028, the real case builder, chooser and store. The scores are in fakeredis."""

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import asyncpg
import fakeredis
import pytest

from decisions.action_cases import build_account_case, build_payment_case
from decisions.action_chooser import ActionCase
from decisions.action_config import DEFAULT_COSTS_PATH, load_decision_costs
from decisions.action_runner import decide_and_store
from decisions.action_store import costs_file_sha256, load_stored_decision
from decisions.payment_calibration import Calibrator
from features.live_risk_store import write_live_risk
from features.payee_risk_store import AccountRisk, write_payee_risk

pytestmark = pytest.mark.anyio

RUN = "a1b2c3d4e5f60718"
BANK = "bank_1"
ACCOUNT = "acc_person_1"
DECIDED_AT = datetime(2026, 2, 10, 12, 0, tzinfo=timezone.utc)
MIDNIGHT = DECIDED_AT - timedelta(hours=17, minutes=30)
AN_HOUR_AGO = DECIDED_AT - timedelta(hours=1)
LINE = Calibrator(x_thresholds=(0.0, 1.0), y_thresholds=(0.0, 1.0))
COSTS = load_decision_costs()


async def store(connection: asyncpg.Connection, case: Any) -> Any:
    """Decides the case, stores the decision and reads it back."""
    assert isinstance(case, ActionCase), case
    await decide_and_store(connection, None, LINE, COSTS, costs_file_sha256(DEFAULT_COSTS_PATH), RUN, BANK, case)
    return await load_stored_decision(connection, RUN, BANK, case.case_id)


async def open_account(connection: asyncpg.Connection) -> None:
    """An account opened a month ago, with money on it."""
    await connection.execute(
        "INSERT INTO bank_account_events (bank_id, event_id, account_id, kind, event_time, details) "
        "VALUES ($1, 'opened', $2, 'account_opened', $3, $4::jsonb)",
        BANK, ACCOUNT, DECIDED_AT - timedelta(days=30), json.dumps({"account_type": "savings"}),
    )
    await connection.execute(
        "INSERT INTO transactions (source, account_id, amount, payment_id, bank_id, side, amount_paise, event_time, "
        "status, balance_after_paise) VALUES ('world', $1, 100, 'p1', $2, 'credit', 10000, $3, 'success', 500000)",
        ACCOUNT, BANK, AN_HOUR_AGO,
    )


@pytest.mark.parametrize(
    ("live_scores", "source", "scored_at", "probability"),
    [(True, "live", AN_HOUR_AGO, 0.9), (False, "day_close", MIDNIGHT, 0.4)],
)
async def test_an_account_decision_names_its_score(
    isolated_schema: Any, live_scores: bool, source: str, scored_at: datetime, probability: float
) -> None:
    """The account has both scores. The switch decides which one is used, and the decision says which it was."""
    connection, _ = isolated_schema
    await open_account(connection)
    client = fakeredis.FakeRedis()
    write_payee_risk(client, RUN, BANK, ACCOUNT, MIDNIGHT, 0.4, 0)
    write_live_risk(client, RUN, BANK, ACCOUNT, AccountRisk(AN_HOUR_AGO, 0.9, 0), kept_scores=5)

    case = await build_account_case(
        connection, client, LINE, COSTS, RUN, BANK, ACCOUNT, DECIDED_AT, live_scores=live_scores
    )
    stored = await store(connection, case)
    assert (stored.risk_source, stored.risk_scored_at) == (source, scored_at)
    assert await connection.fetchval("SELECT mule_probability FROM decisions") == probability


async def test_a_payment_decision_names_no_account_score(isolated_schema: Any) -> None:
    connection, _ = isolated_schema
    await open_account(connection)
    request = {"sender_account_id": ACCOUNT, "amount_paise": 200_000, "event_time": DECIDED_AT.isoformat()}
    await connection.execute(
        "INSERT INTO bank_decision_requests (bank_id, payment_id, request, decision, mode, score_calibrated) "
        "VALUES ($1, 'p2', $2::jsonb, 'unscored', 'live', 0.3)", BANK, json.dumps(request),
    )
    stored = await store(connection, await build_payment_case(connection, COSTS, RUN, BANK, "p2"))
    assert (stored.risk_source, stored.risk_scored_at) == (None, None)


def account_case(**changes: Any) -> ActionCase:
    """A case that nobody built from a stored score."""
    values: dict[str, Any] = {
        "case_id": "c", "bank_id": BANK, "account_id": ACCOUNT, "case_kind": "account", "account_type": "person",
        "mule_probability": 0.4, "balance_paise": 1, "payment_amount_paise": None, "complaints": (),
        "decided_at_minute": 1,
    }
    return ActionCase(**{**values, **changes})


def test_half_a_source_and_a_payment_with_a_source_are_refused() -> None:
    assert account_case().risk_source is None
    with pytest.raises(ValueError, match="given together"):
        account_case(risk_source="live")
    with pytest.raises(ValueError, match="given together"):
        account_case(risk_scored_at=DECIDED_AT)
    with pytest.raises(ValueError, match="no account score"):
        account_case(case_kind="payment", payment_amount_paise=1, risk_source="live", risk_scored_at=DECIDED_AT)


@pytest.mark.parametrize(
    "values",
    ["'live', NULL", "NULL, now()", "'yesterday', '2026-02-10 11:00+00'", "'live', '2026-02-11 00:00+00'"],
    ids=["no time", "no source", "unknown source", "made after the decision"],
)
async def test_the_table_refuses_a_source_that_makes_no_sense(isolated_schema: Any, values: str) -> None:
    """The columns are an audit record, so the database checks them too, whoever writes."""
    connection, _ = isolated_schema
    with pytest.raises(asyncpg.CheckViolationError, match="ck_decisions_risk_source"):
        await connection.execute(
            f"""
            INSERT INTO decisions (run_id, bank_id, case_id, account_id, case_kind, account_type, mule_probability,
                balance_paise, complaint_ids, chosen_action, needs_approval, expected_harm_paise, reasons, candidates,
                costs_sha256, decided_at, expires_at, risk_source, risk_scored_at)
            VALUES ('r', '{BANK}', 'c', 'a', 'account', 'person', 0.5, 1, '{{}}', 'no_action', false, 0, '[]', '[]',
                repeat('0', 64), '2026-02-10 12:00+00', '2026-02-11 12:00+00', {values})
            """
        )
