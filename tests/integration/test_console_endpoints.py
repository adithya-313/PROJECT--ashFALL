# File: tests/integration/test_console_endpoints.py
# Purpose: Proves the read-only console endpoints through the real FastAPI app and a real PostgreSQL schema.
#
# What this file proves, in plain English:
#   - a bank can read its own decisions, one decision, its overview and one account page;
#   - a bank asking for another bank's payment or account gets 404, exactly like asking for something that does
#     not exist, because every read runs inside bank_scoped_transaction() and the database's RLS does the cut;
#   - a decision with stored stage times reports those exact values and their sum, and a decision without them
#     reports null for both (never 0);
#   - the list is newest first and the "before" cursor continues it without repeating a row;
#   - the overview counts are exactly the seeded rows in the window;
#   - an unknown bank in the path is a 404;
#   - the model page returns the Level 18 files unchanged, and a missing file is a 503 naming it.
#
# How it runs: each test gets its own throwaway schema (the repo's isolated_schema fixture), the real app is
# called through httpx.ASGITransport without its lifespan, and the app's pool is put back afterwards. Rows are
# seeded through the owner connection, which bypasses RLS; the endpoint then reads them as the bank role.

import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import quote

import asyncpg
import fastapi
import httpx
import orjson
import pytest
from fastapi.responses import ORJSONResponse

from api.main import app as shared_app
from api.main import include_console_routes, lifespan
from api.v1 import console_service
from api.v1.bank_scope import load_known_banks
from api.v1.decision_scoring import DECISION_SCORING_MODES, DECISION_THRESHOLDS
from api.v1.errors import ApiError, handle_api_error, handle_bank_auth_error
from api.v1.request_auth import BankAuthError
from core.event_clock import IST
from decisions.action_chooser import ActionCase, ActionChoice, ComplaintRef, choose_action
from decisions.action_config import DEFAULT_COSTS_PATH, DecisionCosts, load_decision_costs
from decisions.action_store import costs_file_sha256, save_action_choice
from tests.integration.conftest import get_test_database_url

pytestmark = pytest.mark.anyio

# The console routes are mounted only when config.console_api_enabled is True, so the shared api.main.app (used by
# the fuzz guard) stays switched off. The console tests build their own app with the routes mounted, using the shared
# lifespan, so they exercise the real handlers while the shared app keeps refusing unsigned console requests.
console_app = fastapi.FastAPI(title="PROJECT-ashFALL", default_response_class=ORJSONResponse, lifespan=lifespan)
include_console_routes(console_app)
console_app.add_exception_handler(ApiError, handle_api_error)  # type: ignore[arg-type]
console_app.add_exception_handler(BankAuthError, handle_bank_auth_error)  # type: ignore[arg-type]

#: The newest seeded decision time. Everything is seeded relative to it.
NEWEST = datetime(2026, 10, 28, 11, 59, 0, tzinfo=IST)
#: A decision old enough to fall outside a 30-minute window counted back from NEWEST.
OLD = datetime(2026, 10, 28, 10, 0, 0, tzinfo=IST)


async def create_pool_on_schema(schema_name: str) -> asyncpg.Pool:
    """
    Opens the pool the app reads from, on this test's throwaway schema.

    WHY the retries: on this development host (Docker Desktop on Windows) the port proxy resets a cold
    connection every so often, and asyncpg then raises ConnectionResetError while the pool is being filled.
    Postgres itself is fine, so the pool is retried a few times; a database that is really unreachable still
    fails the test after the last attempt instead of being hidden.
    """
    last_error: BaseException | None = None
    for _ in range(4):
        try:
            return await asyncpg.create_pool(
                dsn=get_test_database_url(),
                min_size=1,
                max_size=3,
                server_settings={"search_path": schema_name},
            )
        except (OSError, asyncio.TimeoutError, asyncpg.PostgresError) as error:
            last_error = error
            await asyncio.sleep(1.0)
    raise AssertionError(f"could not open a pool on schema {schema_name}: {last_error!r}")


@pytest.fixture
async def env(isolated_schema):
    """Gives the real app a pool on the isolated schema, and restores app.state afterwards."""
    connection, schema_name = isolated_schema
    pool = await create_pool_on_schema(schema_name)
    had_pool = hasattr(console_app.state, "db_pool")
    saved_pool = getattr(console_app.state, "db_pool", None)
    console_app.state.db_pool = pool
    try:
        yield {"connection": connection, "pool": pool, "schema": schema_name}
    finally:
        if had_pool:
            console_app.state.db_pool = saved_pool
        else:
            delattr(console_app.state, "db_pool")
        await pool.close()


async def get(env: dict[str, Any], path: str) -> httpx.Response:
    """Sends one unsigned GET to the real app. The console takes the bank from the path, so no headers are signed."""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=console_app), base_url="http://test") as client:
        return await client.get(path)


def decision_request(
    payment_id: str,
    sender_account_id: str,
    event_time: datetime,
    amount_paise: int = 250000,
    receiver_vpa: str | None = "shop@bank1",
) -> dict[str, Any]:
    """The request JSONB a decision row stores, shaped exactly like DecisionRequest.model_dump(mode="json")."""
    return {
        "payment_id": payment_id,
        "sender_account_id": sender_account_id,
        "receiver_bank_id": "bank_1",
        "receiver_vpa": receiver_vpa,
        "amount_paise": amount_paise,
        "event_time": event_time.isoformat(),
        "channel": "upi_app",
        "payee_type": "merchant",
    }


async def insert_decision(
    connection: asyncpg.Connection,
    bank_id: str,
    payment_id: str,
    *,
    sender_account_id: str = "acc_bank0_a",
    event_time: datetime = NEWEST,
    amount_paise: int = 250000,
    decision: str = "unscored",
    decision_path: str | None = "unscored",
    score_raw: float | None = None,
    score_calibrated: float | None = None,
    reason_codes: list[str] | None = None,
    fallback_reason: str | None = None,
    receiver_vpa: str | None = "shop@bank1",
) -> None:
    """Seeds one decision row through the owner connection."""
    request_json = orjson.dumps(
        decision_request(payment_id, sender_account_id, event_time, amount_paise, receiver_vpa)
    ).decode("utf-8")
    reason_codes_json = None if reason_codes is None else orjson.dumps(reason_codes).decode("utf-8")
    await connection.execute(
        """
        INSERT INTO bank_decision_requests (
            bank_id, payment_id, request, decision, mode,
            decision_path, score_raw, score_calibrated, fallback_reason, reason_codes
        )
        VALUES ($1, $2, $3::jsonb, $4, 'shadow', $5, $6, $7, $8, $9::jsonb)
        """,
        bank_id,
        payment_id,
        request_json,
        decision,
        decision_path,
        score_raw,
        score_calibrated,
        fallback_reason,
        reason_codes_json,
    )


async def insert_feature_row(
    connection: asyncpg.Connection,
    bank_id: str,
    payment_id: str,
    stage_times_ms: dict[str, float] | None,
    feature_values: list[Any] | None = None,
) -> None:
    """
    Seeds one feature_log row for a payment, with or without stage times.

    decision_time must fall inside an existing partition, so it uses the current day: the migrations create the
    partitions for today and the following week when the schema is built. The console joins on bank_id and
    payment_id only, so this time is not part of what the endpoint reports.
    """
    now = datetime.now(timezone.utc)
    stage_times_json = None if stage_times_ms is None else orjson.dumps(stage_times_ms).decode("utf-8")
    values_json = "[]" if feature_values is None else orjson.dumps(feature_values).decode("utf-8")
    await connection.execute(
        """
        INSERT INTO feature_log (
            bank_id, payment_id, run_id, account_id, decision_time, decided_at,
            arrival_cutoff, watermark_lag_ms, status, feature_set_version,
            feature_names_sha256, feature_values, missing_request_fields, registry_answers, stage_times_ms
        )
        VALUES ($1, $2, $3, $4, $5, $5, $5, 0, 'ok', 'm1', $6, $7::jsonb, '{}', '[]'::jsonb, $8::jsonb)
        """,
        bank_id,
        payment_id,
        "a1b2c3d4e5f60718",
        "acc_bank0_a",
        now,
        "sha256-not-checked-by-this-test",
        values_json,
        stage_times_json,
    )


async def insert_transaction(
    connection: asyncpg.Connection,
    bank_id: str,
    payment_id: str,
    account_id: str,
    side: str,
    event_time: datetime,
    amount_paise: int = 250000,
) -> None:
    """Seeds one payment side. amount_paise and amount must agree, as migrations/0006 checks."""
    await connection.execute(
        """
        INSERT INTO transactions (
            source, account_id, amount, bank_id, payment_id, side,
            counterparty_vpa, amount_paise, event_time, status
        )
        VALUES ('world', $1, $2, $3, $4, $5, 'shop@bank1', $6, $7, 'success')
        """,
        account_id,
        Decimal(amount_paise) / Decimal(100),
        bank_id,
        payment_id,
        side,
        amount_paise,
        event_time,
    )


async def insert_label(
    connection: asyncpg.Connection,
    bank_id: str,
    account_id: str,
    *,
    source: str = "complaint",
    label_id: str = "a1b2c3d4e5f60718-lbl-001",
    verdict: str = "fraud",
    arrival_time: datetime = NEWEST,
) -> None:
    """Seeds one label. label_id must start with "<run_id>-", as migrations/0015 checks."""
    await connection.execute(
        """
        INSERT INTO labels (run_id, bank_id, label_id, source, account_id, payment_ids, verdict, arrival_time)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
        """,
        "a1b2c3d4e5f60718",
        bank_id,
        label_id,
        source,
        account_id,
        ["pmt_labelled_001"],
        verdict,
        arrival_time,
    )


def error_code(response: httpx.Response) -> str:
    """The machine-readable code of the standard error envelope."""
    return response.json()["error"]["code"]


# --- (a) another bank's payment is a 404 ----------------------------------------------------------------------


async def test_bank_cannot_read_another_banks_decision(env: dict[str, Any]) -> None:
    """bank_0 asking for a bank_1 payment gets 404, while bank_1 reads the same payment normally."""
    await insert_decision(env["connection"], "bank_1", "pmt_bank1_only", sender_account_id="acc_bank1_a")

    refused = await get(env, "/v1/console/bank_0/decisions/pmt_bank1_only")
    missing = await get(env, "/v1/console/bank_0/decisions/pmt_does_not_exist")
    owner_view = await get(env, "/v1/console/bank_1/decisions/pmt_bank1_only")

    assert refused.status_code == 404
    assert error_code(refused) == "decision_not_found"
    # Another bank's payment answers exactly like a payment that does not exist.
    assert refused.json() == missing.json()
    assert owner_view.status_code == 200
    assert owner_view.json()["payment_id"] == "pmt_bank1_only"


# --- (b) list order and the before cursor -----------------------------------------------------------------------


async def test_list_is_newest_first_and_before_continues_it(env: dict[str, Any]) -> None:
    """The list is newest first, and "before" starts the next page at the first older decision."""
    await insert_decision(env["connection"], "bank_0", "pmt_three", event_time=NEWEST - timedelta(minutes=3))
    await insert_decision(env["connection"], "bank_0", "pmt_two", event_time=NEWEST - timedelta(minutes=2))
    await insert_decision(env["connection"], "bank_0", "pmt_one", event_time=NEWEST - timedelta(minutes=1))

    first_page = await get(env, "/v1/console/bank_0/decisions?limit=2")

    assert first_page.status_code == 200
    first_body = first_page.json()
    assert first_body["bank_id"] == "bank_0"
    assert first_body["limit"] == 2
    assert first_body["before"] is None
    assert [item["payment_id"] for item in first_body["decisions"]] == ["pmt_one", "pmt_two"]

    cursor = first_body["decisions"][1]["event_time"]
    # The cursor carries a "+05:30" offset; it must be percent-encoded on the wire or FastAPI reads a space.
    second_page = await get(env, "/v1/console/bank_0/decisions?limit=2&before=" + quote(cursor, safe=""))

    assert second_page.status_code == 200
    second_body = second_page.json()
    assert second_body["before"] == cursor
    assert [item["payment_id"] for item in second_body["decisions"]] == ["pmt_three"]


async def test_a_bad_cursor_is_422(env: dict[str, Any]) -> None:
    """A cursor that is not an ISO-8601 time with an offset is refused with 422, not a database error."""
    response = await get(env, "/v1/console/bank_0/decisions?before=not-a-time")

    assert response.status_code == 422
    assert error_code(response) == "invalid_cursor"


# --- (c) and (d) stage times with and without -------------------------------------------------------------------


async def test_decision_with_stage_times_returns_the_stored_values_and_their_sum(env: dict[str, Any]) -> None:
    """A decision whose feature row has stage times reports each stage, its group and their exact sum."""
    stored = {
        "decision.registry_wait": 2.0,
        "decision.feature_compute": 10.5,
        "decision.model_scoring": 30.25,
        "decision.action": 4.0,
    }
    await insert_decision(
        env["connection"],
        "bank_0",
        "pmt_with_spans",
        decision="allow",
        decision_path="model",
        score_calibrated=0.81,
        reason_codes=["payee_risk_high"],
        receiver_vpa="shop@bank0",
    )
    await insert_feature_row(env["connection"], "bank_0", "pmt_with_spans", stored)

    response = await get(env, "/v1/console/bank_0/decisions/pmt_with_spans")

    assert response.status_code == 200
    body = response.json()
    assert body["measured_stage_ms"] == 46.75
    assert body["decision"] == "allow"
    assert body["decision_path"] == "model"
    assert body["score_calibrated"] == 0.81
    assert body["reason_codes"] == ["payee_risk_high"]
    assert body["stage_times"] == [
        {"name": "decision.registry_wait", "group": "waiting_on_others", "ms": 2.0},
        {"name": "decision.feature_compute", "group": "own_code", "ms": 10.5},
        {"name": "decision.model_scoring", "group": "waiting_on_others", "ms": 30.25},
        {"name": "decision.action", "group": "own_code", "ms": 4.0},
    ]

    listed = await get(env, "/v1/console/bank_0/decisions")
    assert listed.json()["decisions"][0]["measured_stage_ms"] == 46.75


async def test_a_model_decision_returns_its_stored_raw_score_in_the_list_and_detail(env: dict[str, Any]) -> None:
    """A seeded model decision reports its exact stored score_raw in both answers; a rules decision reports null."""
    connection = env["connection"]
    await insert_decision(
        connection,
        "bank_0",
        "pmt_model_scored",
        event_time=NEWEST,
        decision="allow",
        decision_path="model",
        score_raw=0.7345,
        score_calibrated=0.62,
    )
    await insert_decision(
        connection,
        "bank_0",
        "pmt_rules_scored",
        event_time=NEWEST - timedelta(minutes=1),
        decision="warn",
        decision_path="rules",
        score_raw=None,
        score_calibrated=None,
    )

    detail = await get(env, "/v1/console/bank_0/decisions/pmt_model_scored")
    listed = await get(env, "/v1/console/bank_0/decisions?limit=10")
    rules_detail = await get(env, "/v1/console/bank_0/decisions/pmt_rules_scored")

    assert detail.status_code == 200
    assert detail.json()["score_raw"] == 0.7345
    by_id = {item["payment_id"]: item for item in listed.json()["decisions"]}
    assert by_id["pmt_model_scored"]["score_raw"] == 0.7345
    assert rules_detail.status_code == 200
    assert rules_detail.json()["score_raw"] is None
    assert by_id["pmt_rules_scored"]["score_raw"] is None


async def test_decision_without_stage_times_returns_null_for_both(env: dict[str, Any]) -> None:
    """A decision whose feature row has no stage times reports null, never 0, for the list and the detail."""
    await insert_decision(env["connection"], "bank_0", "pmt_no_spans")
    await insert_feature_row(env["connection"], "bank_0", "pmt_no_spans", None)

    detail = await get(env, "/v1/console/bank_0/decisions/pmt_no_spans")
    listed = await get(env, "/v1/console/bank_0/decisions")

    assert detail.status_code == 200
    assert detail.json()["stage_times"] is None
    assert detail.json()["measured_stage_ms"] is None
    assert listed.json()["decisions"][0]["measured_stage_ms"] is None


# --- (e) overview counts are exactly the seeded rows ------------------------------------------------------------


async def test_overview_counts_equal_the_seeded_rows(env: dict[str, Any]) -> None:
    """Within the window, each answer is counted once; a decision older than the window is not counted."""
    connection = env["connection"]
    await insert_decision(connection, "bank_0", "pmt_allow", event_time=NEWEST, decision="allow")
    await insert_decision(connection, "bank_0", "pmt_warn", event_time=NEWEST, decision="warn")
    await insert_decision(connection, "bank_0", "pmt_hold", event_time=NEWEST, decision="hold")
    await insert_decision(connection, "bank_0", "pmt_unscored", event_time=NEWEST, decision="unscored")
    # Outside a 30-minute window counted back from NEWEST.
    await insert_decision(connection, "bank_0", "pmt_old", event_time=OLD, decision="allow")
    # Another bank's rows must never be counted.
    await insert_decision(connection, "bank_1", "pmt_other_bank", event_time=NEWEST, decision="allow")

    # Exactly one of the in-window decisions has stage times, so both percentiles are that one measured value.
    await insert_feature_row(
        connection, "bank_0", "pmt_allow", {"decision.feature_compute": 12.0, "decision.action": 3.0}
    )
    await insert_feature_row(connection, "bank_0", "pmt_old", None)
    await insert_feature_row(connection, "bank_0", "pmt_unscored", None)

    response = await get(env, "/v1/console/bank_0/overview?minutes=30")

    assert response.status_code == 200
    assert response.json() == {
        "bank_id": "bank_0",
        "window_minutes": 30,
        "window_seconds": None,
        "total": 4,
        "allow": 1,
        "warn": 1,
        "hold": 1,
        "unscored": 1,
        "recorded": 1,
        "not_recorded": 3,
        "p50_measured_stage_ms": 15.0,
        "p95_measured_stage_ms": 15.0,
    }


async def test_overview_without_stage_times_has_null_percentiles(env: dict[str, Any]) -> None:
    """When no decision in the window has stage times, both percentiles are null and recorded is zero."""
    await insert_decision(env["connection"], "bank_0", "pmt_plain")

    response = await get(env, "/v1/console/bank_0/overview")

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert body["recorded"] == 0
    assert body["not_recorded"] == 1
    assert body["p50_measured_stage_ms"] is None
    assert body["p95_measured_stage_ms"] is None


async def test_overview_window_is_validated(env: dict[str, Any]) -> None:
    """minutes above 1440 or below 1 is refused by FastAPI with 422."""
    too_wide = await get(env, "/v1/console/bank_0/overview?minutes=1441")
    zero = await get(env, "/v1/console/bank_0/overview?minutes=0")

    assert too_wide.status_code == 422
    assert zero.status_code == 422


async def test_overview_window_seconds_counts_only_within_30_seconds(env: dict[str, Any]) -> None:
    """window_seconds=30 counts only decisions within 30 seconds of the newest; both params are 422."""
    connection = env["connection"]
    await insert_decision(connection, "bank_0", "pmt_recent", event_time=NEWEST, decision="allow")
    await insert_decision(
        connection, "bank_0", "pmt_just_outside", event_time=NEWEST - timedelta(seconds=31), decision="warn"
    )
    await insert_decision(connection, "bank_0", "pmt_old", event_time=OLD, decision="hold")

    response = await get(env, "/v1/console/bank_0/overview?window_seconds=30")

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    assert body["allow"] == 1
    assert body["window_minutes"] is None
    assert body["window_seconds"] == 30

    both = await get(env, "/v1/console/bank_0/overview?minutes=30&window_seconds=30")
    assert both.status_code == 422


# --- (f) unknown bank -------------------------------------------------------------------------------------------


async def test_unknown_bank_is_404_on_every_bank_route(env: dict[str, Any]) -> None:
    """A bank id that is not in config/bank_api.yaml answers 404 without touching the data."""
    for path in (
        "/v1/console/not_a_bank/overview",
        "/v1/console/not_a_bank/decisions",
        "/v1/console/not_a_bank/decisions/pmt_any",
        "/v1/console/not_a_bank/accounts/acc_any",
    ):
        response = await get(env, path)
        assert response.status_code == 404, path
        assert error_code(response) == "bank_not_found", path


# --- (g) another bank's account is a 404 ------------------------------------------------------------------------


async def test_bank_cannot_read_another_banks_account(env: dict[str, Any]) -> None:
    """bank_0 asking for an account that only bank_1 has a row for gets 404, like an account that does not exist."""
    connection = env["connection"]
    await insert_transaction(connection, "bank_1", "pmt_b1_credit", "acc_bank1_only", "credit", NEWEST)
    await insert_decision(connection, "bank_1", "pmt_b1_credit", sender_account_id="acc_bank1_sender")

    refused = await get(env, "/v1/console/bank_0/accounts/acc_bank1_only")
    missing = await get(env, "/v1/console/bank_0/accounts/acc_nobody_at_all")
    owner_view = await get(env, "/v1/console/bank_1/accounts/acc_bank1_only")

    assert refused.status_code == 404
    assert error_code(refused) == "account_not_found"
    assert refused.json() == missing.json()
    assert owner_view.status_code == 200


# --- (h) SENT and RECEIVED come from the right rows --------------------------------------------------------------


async def test_sent_and_received_come_from_the_right_rows(env: dict[str, Any]) -> None:
    """SENT is this bank's decisions for the account; RECEIVED is its own credit payments, joined to its decisions."""
    connection = env["connection"]
    account = "acc_page_01"

    # SENT: two decisions made by bank_0 for payments from this account.
    await insert_decision(connection, "bank_0", "pmt_sent_new", sender_account_id=account, event_time=NEWEST)
    await insert_decision(
        connection,
        "bank_0",
        "pmt_sent_old",
        sender_account_id=account,
        event_time=NEWEST - timedelta(minutes=10),
    )
    # A decision for somebody else must not appear.
    await insert_decision(connection, "bank_0", "pmt_elsewhere", sender_account_id="acc_someone_else")

    # RECEIVED: bank_0 booked this credit to the account and also decided the payment.
    await insert_transaction(connection, "bank_0", "pmt_received_b0", account, "credit", NEWEST)
    await insert_decision(connection, "bank_0", "pmt_received_b0", sender_account_id="acc_payer_01")

    # A debit from the account is not a received payment. Its decision is made for a payer, so it does not
    # appear as a SENT decision for this account either; only the credit-side join is being tested here.
    await insert_transaction(connection, "bank_0", "pmt_debit_side", account, "debit", NEWEST)
    await insert_decision(connection, "bank_0", "pmt_debit_side", sender_account_id="acc_payer_debit")

    # Another bank's credit to the same account is invisible here: its transaction row is hidden by RLS and its
    # decision belongs to bank_1, so it cannot join at all.
    await insert_transaction(connection, "bank_1", "pmt_received_b1", account, "credit", NEWEST)
    await insert_decision(connection, "bank_1", "pmt_received_b1", sender_account_id="acc_payer_02")

    response = await get(env, f"/v1/console/bank_0/accounts/{account}")

    assert response.status_code == 200
    body = response.json()
    assert body["account_id"] == account
    # Oldest first.
    assert [point["payment_id"] for point in body["sent"]] == ["pmt_sent_old", "pmt_sent_new"]
    assert [point["payment_id"] for point in body["received"]] == ["pmt_received_b0"]
    assert "pmt_received_b1" not in [point["payment_id"] for point in body["received"]]
    assert body["sent_truncated"] is False
    assert body["received_truncated"] is False
    # The latest 20 decisions involving the account, newest first, from both directions.
    recent_ids = [item["payment_id"] for item in body["recent_payments"]]
    # The three decisions involving this account (two sent, one received) are all in the latest 20; the one for
    # somebody else and the debit-side payment are not.
    assert set(recent_ids) == {"pmt_sent_new", "pmt_sent_old", "pmt_received_b0"}
    assert recent_ids[0] == "pmt_sent_new"
    assert "pmt_elsewhere" not in recent_ids
    assert "pmt_debit_side" not in recent_ids


# --- (i) no score is null, never 0 ------------------------------------------------------------------------------


async def test_a_rules_decision_has_a_null_calibrated_score(env: dict[str, Any]) -> None:
    """A decision the rules answered carries no calibrated score, so the point says null and never 0."""
    connection = env["connection"]
    account = "acc_rules_01"
    await insert_decision(
        connection,
        "bank_0",
        "pmt_rules_only",
        sender_account_id=account,
        decision="warn",
        decision_path="rules",
        score_calibrated=None,
        reason_codes=["payee_risk_high"],
        fallback_reason="model_timeout",
    )

    response = await get(env, f"/v1/console/bank_0/accounts/{account}")

    assert response.status_code == 200
    point = response.json()["sent"][0]
    assert point["payment_id"] == "pmt_rules_only"
    assert point["decision"] == "warn"
    assert point["decision_path"] == "rules"
    assert point["score_calibrated"] is None
    assert point["reason_codes"] == ["payee_risk_high"]


# --- (j) labels -------------------------------------------------------------------------------------------------


async def test_labels_come_back_with_arrival_time(env: dict[str, Any]) -> None:
    """The account page returns this bank's labels with arrival_time in IST, and no other bank's labels."""
    connection = env["connection"]
    account = "acc_labelled_01"
    await insert_decision(connection, "bank_0", "pmt_labelled_001", sender_account_id=account)
    await insert_label(connection, "bank_0", account, arrival_time=NEWEST)
    # Same run, a second label, written for bank_1: it must never appear on bank_0's page.
    await insert_label(
        connection,
        "bank_1",
        account,
        label_id="a1b2c3d4e5f60718-lbl-002",
        arrival_time=NEWEST,
    )

    response = await get(env, f"/v1/console/bank_0/accounts/{account}")

    assert response.status_code == 200
    labels = response.json()["labels"]
    assert len(labels) == 1
    assert labels[0]["label_id"] == "a1b2c3d4e5f60718-lbl-001"
    assert labels[0]["source"] == "complaint"
    assert labels[0]["verdict"] == "fraud"
    assert labels[0]["payment_ids"] == ["pmt_labelled_001"]
    assert labels[0]["arrival_time"] == NEWEST.isoformat()


# --- (k) and (l) model page -------------------------------------------------------------------------------------


async def test_model_page_returns_the_level_18_files_unchanged(env: dict[str, Any]) -> None:
    """Every returned section equals the saved file after parsing, and the modes are the decision path's own."""
    response = await get(env, "/v1/console/model")

    assert response.status_code == 200
    body = response.json()
    for name, file_name in console_service.CONSOLE_REPORT_FILES.items():
        saved = orjson.loads((console_service.CONSOLE_REPORT_DIR / file_name).read_bytes())
        assert body[name] == saved, file_name
    for name, file_name in console_service.MODEL_CARD_FILES.items():
        saved = orjson.loads((console_service.MODEL_CARD_DIR / file_name).read_bytes())
        assert body["model_cards"][name] == saved, file_name
    assert body["scoring_modes"] == DECISION_SCORING_MODES


async def test_a_missing_model_file_is_503_naming_it(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One missing console file answers 503 and the message names that file; nothing else is invented."""
    source = console_service.CONSOLE_REPORT_DIR
    for file_name in console_service.CONSOLE_REPORT_FILES.values():
        if file_name == "hidden_depth.json":
            continue
        (tmp_path / file_name).write_bytes((source / file_name).read_bytes())
    monkeypatch.setattr(console_service, "CONSOLE_REPORT_DIR", tmp_path)

    response = await get(env, "/v1/console/model")

    assert response.status_code == 503
    assert error_code(response) == "console_report_missing"
    assert "hidden_depth.json" in response.json()["error"]["message"]


# --- (l) the bank list ------------------------------------------------------------------------------------------


async def test_banks_are_the_configured_list_sorted(env: dict[str, Any]) -> None:
    """The banks route returns exactly the ids in config/bank_api.yaml, sorted, read through the real function."""
    response = await get(env, "/v1/console/banks")

    assert response.status_code == 200
    assert response.json() == {"banks": sorted(load_known_banks())}


# --- (m) console routes are off by default on the shared app ----------------------------------------------------


async def test_console_routes_are_off_by_default_on_the_shared_app() -> None:
    """With console_api_enabled at its default (False), the shared api.main.app does not mount the console routes."""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=shared_app), base_url="http://test") as client:
        response = await client.get("/v1/console/model")

    assert response.status_code == 404


# --- (n) decision filter and thresholds ------------------------------------------------------------------------


async def test_model_page_thresholds_equal_decision_thresholds(env: dict[str, Any]) -> None:
    response = await get(env, "/v1/console/model")
    assert response.status_code == 200
    body = response.json()
    assert body["thresholds"]["hold"] == DECISION_THRESHOLDS.hold
    assert body["thresholds"]["warn"] == DECISION_THRESHOLDS.warn
    assert body["thresholds"]["applies_to"] == "raw_score"
    assert body["thresholds"]["source"] == "config/decision_thresholds.yaml:hold.value, warn.value"


async def test_decision_filter_matches_direct_select_count(env: dict[str, Any]) -> None:
    connection = env["connection"]
    for index, verdict in enumerate(["allow", "warn", "hold", "unscored", "allow", "hold"]):
        await insert_decision(
            connection,
            "bank_0",
            f"pmt_filter_{index}",
            decision=verdict,
            decision_path="model" if verdict != "unscored" else "unscored",
        )

    for verdict in ["allow", "warn", "hold", "unscored"]:
        response = await get(env, f"/v1/console/bank_0/decisions?decision={verdict}&limit=500")
        assert response.status_code == 200
        body = response.json()
        direct = await connection.fetchval(
            "SELECT count(*) FROM bank_decision_requests WHERE bank_id = $1 AND decision = $2",
            "bank_0",
            verdict,
        )
        assert len(body["decisions"]) == direct, (verdict, len(body["decisions"]), direct)

    bad = await get(env, "/v1/console/bank_0/decisions?decision=bogus")
    assert bad.status_code == 422


# --- (o) actions, approvals and appeals (Level 21u) -------------------------------------------------------------

COSTS: DecisionCosts = load_decision_costs()
COSTS_SHA256: str = costs_file_sha256(DEFAULT_COSTS_PATH)


def account_case(
    case_id: str,
    bank_id: str,
    balance_paise: int,
    mule_probability: float,
    complaints: tuple[ComplaintRef, ...],
) -> ActionCase:
    """Builds one person account case decided at minute 100, the same shape as the action-store fixtures."""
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


def worked_example_case(case_id: str = "case-1") -> tuple[ActionCase, ActionChoice]:
    """Balance 2,000,000, p=0.7, one complaint of 500,000: the lien wins at 1,162,500 paise."""
    case = account_case(case_id, "bank_0", 2_000_000, 0.7, (ComplaintRef("c1", 500_000, False),))
    return case, choose_action(case, COSTS)


def freeze_case(case_id: str) -> tuple[ActionCase, ActionChoice]:
    """Three complaints, balance 5,000,000, p=0.97: the freeze wins and needs an analyst."""
    complaints = (
        ComplaintRef("c1", 100_000, False),
        ComplaintRef("c2", 150_000, False),
        ComplaintRef("c3", 50_000, False),
    )
    case = account_case(case_id, "bank_0", 5_000_000, 0.97, complaints)
    return case, choose_action(case, COSTS)


async def save_case(
    connection: asyncpg.Connection,
    run_id: str,
    case: ActionCase,
    choice: ActionChoice,
    decided_at: datetime = NEWEST,
) -> list[int]:
    """Saves the choice through the real store and returns the action row ids in insertion order."""
    decision_id = await save_action_choice(connection, run_id, case, choice, decided_at, COSTS_SHA256)
    rows = await connection.fetch("SELECT id FROM actions WHERE decision_id = $1 ORDER BY id", decision_id)
    return [row["id"] for row in rows]


#: The totals of a bank with no action rows.
NO_ACTIONS = {
    "active": 0,
    "pending_approval": 0,
    "released": 0,
    "rejected": 0,
    "expired": 0,
    "open_appeals": 0,
    "expiring_24h": 0,
}


async def test_actions_list_and_detail_show_the_worked_example(env: dict[str, Any]) -> None:
    """The worked example writes one active lien worth 1,162,500 expected harm; the list shows that one lien
    and the detail returns the stored decision snapshot with 8 candidates and the lien candidate's harm."""
    connection = env["connection"]
    case, choice = worked_example_case()
    assert choice.chosen_action == "lien_on_disputed_amount"
    assert choice.expected_harm_paise == 1_162_500
    assert choice.needs_approval is False
    [action_id] = await save_case(connection, "run-1", case, choice)

    listed = await get(env, "/v1/console/bank_0/actions")

    assert listed.status_code == 200
    body = listed.json()
    assert body["truncated"] is False
    assert len(body["items"]) == 1
    item = body["items"][0]
    assert item["action_id"] == action_id
    assert item["decision_id"] > 0
    assert item["run_id"] == "run-1"
    assert item["account_id"] == "acct-1"
    assert item["account_type"] == "person"
    assert item["action"] == "lien_on_disputed_amount"
    assert item["complaint_id"] == "c1"
    assert item["amount_paise"] == 500_000
    assert item["expected_harm_paise"] == 1_162_500
    assert item["status"] == "active"
    assert item["decided_at"] == NEWEST.isoformat()
    assert item["expires_at"] == (NEWEST + timedelta(days=30)).isoformat()
    assert item["released_at"] is None
    assert item["has_open_appeal"] is False

    detail = await get(env, f"/v1/console/bank_0/actions/{action_id}")

    assert detail.status_code == 200
    detail_body = detail.json()
    assert detail_body["action_id"] == action_id
    decision = detail_body["decision"]
    assert decision["case_id"] == "case-1"
    assert decision["case_kind"] == "account"
    assert decision["mule_probability"] == 0.7
    assert decision["balance_paise"] == 2_000_000
    assert decision["complaint_ids"] == ["c1"]
    assert decision["chosen_action"] == "lien_on_disputed_amount"
    assert decision["needs_approval"] is False
    assert decision["expected_harm_paise"] == 1_162_500
    assert decision["reasons"] == list(choice.reasons)
    assert len(decision["candidates"]) == 8
    lien = next(c for c in decision["candidates"] if c["action"] == "lien_on_disputed_amount")
    assert lien["expected_harm_paise"] == 1_162_500
    assert set(lien) == {
        "action",
        "precondition_met",
        "unmet_reason",
        "protected_paise",
        "fraud_harm_paise",
        "genuine_harm_paise",
        "review_cost_paise",
        "expected_harm_paise",
        "needs_approval",
        "formula",
    }
    assert [sibling["action_id"] for sibling in detail_body["sibling_actions"]] == [action_id]
    assert detail_body["appeals"] == []
    assert detail_body["approval_task"] is None


async def test_stacked_lien_detail_lists_sibling_actions_with_different_complaints(env: dict[str, Any]) -> None:
    """Two complaints on one lien decision write two action rows; the detail of one lists both siblings with
    their different complaint ids."""
    connection = env["connection"]
    complaints = (ComplaintRef("c1", 200_000, False), ComplaintRef("c2", 300_000, False))
    case = account_case("case-stacked", "bank_0", 400_000, 0.9, complaints)
    choice = choose_action(case, COSTS)
    assert choice.chosen_action == "lien_on_disputed_amount"
    assert choice.expected_harm_paise == 150_000
    action_ids = await save_case(connection, "run-stacked", case, choice)
    assert len(action_ids) == 2

    detail = await get(env, f"/v1/console/bank_0/actions/{action_ids[0]}")

    assert detail.status_code == 200
    siblings = detail.json()["sibling_actions"]
    assert len(siblings) == 2
    assert [sibling["action_id"] for sibling in siblings] == action_ids
    assert [sibling["complaint_id"] for sibling in siblings] == ["c1", "c2"]
    assert len({sibling["complaint_id"] for sibling in siblings}) == 2
    assert [sibling["amount_paise"] for sibling in siblings] == [200_000, 200_000]


async def test_approvals_list_the_freeze_with_suspend_as_next_best(env: dict[str, Any]) -> None:
    """The freeze case writes one open approval task; /approvals lists it once with the lowest-harm met
    candidate other than the chosen freeze as next_best_action, and the detail carries the open task."""
    connection = env["connection"]
    case, choice = freeze_case("case-freeze")
    assert choice.chosen_action == "full_account_freeze"
    assert choice.needs_approval is True
    [action_id] = await save_case(connection, "run-freeze", case, choice)
    suspend = next(c for c in choice.candidates if c.action == "suspend_digital_services")
    assert suspend.precondition_met is True

    response = await get(env, "/v1/console/bank_0/approvals")

    assert response.status_code == 200
    items = response.json()["items"]
    assert len(items) == 1
    item = items[0]
    assert item["action"]["action_id"] == action_id
    assert item["action"]["action"] == "full_account_freeze"
    assert item["action"]["status"] == "pending_approval"
    assert item["action"]["expected_harm_paise"] == choice.expected_harm_paise
    assert item["created_at"] == NEWEST.isoformat()
    assert item["mule_probability"] == 0.97
    assert item["complaint_count"] == 3
    assert item["next_best_action"] == "suspend_digital_services"
    assert item["next_best_expected_harm_paise"] == suspend.expected_harm_paise

    detail = await get(env, f"/v1/console/bank_0/actions/{action_id}")

    assert detail.status_code == 200
    task = detail.json()["approval_task"]
    assert task is not None
    assert task["task_id"] == item["task_id"]
    assert task["status"] == "open"
    assert task["created_at"] == NEWEST.isoformat()
    assert task["resolved_at"] is None


async def test_bank_1_never_sees_bank_0_actions(env: dict[str, Any]) -> None:
    """A bank_0 action is invisible to bank_1: its list is empty and its detail is 404 action_not_found,
    exactly like an action that does not exist."""
    connection = env["connection"]
    case, choice = worked_example_case()
    [action_id] = await save_case(connection, "run-1", case, choice)

    listed = await get(env, "/v1/console/bank_1/actions")
    refused = await get(env, f"/v1/console/bank_1/actions/{action_id}")
    missing = await get(env, "/v1/console/bank_1/actions/999999")
    owner_detail = await get(env, f"/v1/console/bank_0/actions/{action_id}")

    assert listed.status_code == 200
    assert listed.json() == {"items": [], "truncated": False, "totals": NO_ACTIONS}
    assert refused.status_code == 404
    assert error_code(refused) == "action_not_found"
    assert refused.json() == missing.json()
    assert owner_detail.status_code == 200


async def test_action_status_filter_limit_and_422(env: dict[str, Any]) -> None:
    """The status filter keeps only rows with that status; limit bounds the list and sets truncated; limit 0
    is 422; and the list is newest decided first."""
    connection = env["connection"]
    first_case, first_choice = worked_example_case("case-1")
    await save_case(connection, "run-1", first_case, first_choice, decided_at=NEWEST - timedelta(minutes=2))
    second_case, second_choice = worked_example_case("case-2")
    await save_case(connection, "run-2", second_case, second_choice, decided_at=NEWEST - timedelta(minutes=1))
    freeze, freeze_choice = freeze_case("case-3")
    await save_case(connection, "run-3", freeze, freeze_choice, decided_at=NEWEST)

    all_three = await get(env, "/v1/console/bank_0/actions")
    assert all_three.status_code == 200
    body = all_three.json()
    assert body["truncated"] is False
    assert [item["action"] for item in body["items"]] == [
        "full_account_freeze",
        "lien_on_disputed_amount",
        "lien_on_disputed_amount",
    ]
    assert [item["decided_at"] for item in body["items"]] == [
        NEWEST.isoformat(),
        (NEWEST - timedelta(minutes=1)).isoformat(),
        (NEWEST - timedelta(minutes=2)).isoformat(),
    ]

    active = await get(env, "/v1/console/bank_0/actions?status=active")
    assert active.status_code == 200
    assert len(active.json()["items"]) == 2
    assert {item["status"] for item in active.json()["items"]} == {"active"}

    pending = await get(env, "/v1/console/bank_0/actions?status=pending_approval")
    assert pending.status_code == 200
    assert [item["status"] for item in pending.json()["items"]] == ["pending_approval"]

    rejected = await get(env, "/v1/console/bank_0/actions?status=rejected")
    assert rejected.status_code == 200
    assert rejected.json()["items"] == []
    assert rejected.json()["truncated"] is False

    limited = await get(env, "/v1/console/bank_0/actions?limit=2")
    assert limited.status_code == 200
    assert limited.json()["truncated"] is True
    assert len(limited.json()["items"]) == 2

    exact = await get(env, "/v1/console/bank_0/actions?limit=3")
    assert exact.status_code == 200
    assert exact.json()["truncated"] is False

    zero_limit = await get(env, "/v1/console/bank_0/actions?limit=0")
    assert zero_limit.status_code == 422

    bad_status = await get(env, "/v1/console/bank_0/actions?status=bogus")
    assert bad_status.status_code == 422


# ---------------------------------------------------------------------------
# decision counts per time slice
# ---------------------------------------------------------------------------


def slice_totals(body: dict[str, Any]) -> list[tuple[int, int, int, int]]:
    """Each slice as (allow, warn, hold, unscored), oldest first."""
    return [(item["allow"], item["warn"], item["hold"], item["unscored"]) for item in body["slices"]]


async def seed_counted(connection: asyncpg.Connection, bank_id: str, payment_id: str, age_seconds: int,
                       decision: str) -> None:
    """Seeds one decision whose event time is age_seconds before NEWEST."""
    await insert_decision(
        connection, bank_id, payment_id, event_time=NEWEST - timedelta(seconds=age_seconds), decision=decision
    )


async def test_decision_counts_fall_in_their_slices(env: dict[str, Any]) -> None:
    """Counts land in the right slice, a slice edge belongs to the older slice, and older rows are left out."""
    connection = env["connection"]
    for payment_id, age, decision in (
        ("pay_now", 0, "hold"),
        ("pay_same_time", 0, "hold"),
        ("pay_59", 59, "allow"),
        ("pay_60", 60, "warn"),
        ("pay_last_inside", 299, "unscored"),
        ("pay_window_edge", 300, "allow"),
        ("pay_long_ago", 4000, "hold"),
    ):
        await seed_counted(connection, "bank_0", payment_id, age, decision)

    response = await get(env, "/v1/console/bank_0/decision-counts?window_minutes=5&slice_seconds=60")

    assert response.status_code == 200
    body = response.json()
    assert (body["bank_id"], body["window_minutes"], body["slice_seconds"]) == ("bank_0", 5, 60)
    assert slice_totals(body) == [(0, 0, 0, 1), (0, 0, 0, 0), (0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 2, 0)]
    assert [item["start"] for item in body["slices"]] == [
        (NEWEST - timedelta(seconds=seconds)).isoformat() for seconds in (300, 240, 180, 120, 60)
    ]


async def test_decision_counts_shorten_the_oldest_slice(env: dict[str, Any]) -> None:
    """A window that is not a whole number of slices keeps the newest slices whole and starts at the window."""
    await seed_counted(env["connection"], "bank_0", "pay_now", 0, "allow")
    await seed_counted(env["connection"], "bank_0", "pay_oldest", 299, "warn")

    response = await get(env, "/v1/console/bank_0/decision-counts?window_minutes=5&slice_seconds=120")

    body = response.json()
    assert slice_totals(body) == [(0, 1, 0, 0), (0, 0, 0, 0), (1, 0, 0, 0)]
    assert body["slices"][0]["start"] == (NEWEST - timedelta(seconds=300)).isoformat()


async def test_decision_counts_for_an_empty_bank_are_zeros(env: dict[str, Any]) -> None:
    """With no decisions there is no world time, so every slice is zero and has no start."""
    response = await get(env, "/v1/console/bank_0/decision-counts")

    assert response.status_code == 200
    body = response.json()
    assert (body["window_minutes"], body["slice_seconds"]) == (30, 60)
    assert slice_totals(body) == [(0, 0, 0, 0)] * 30
    assert {item["start"] for item in body["slices"]} == {None}


async def test_decision_counts_hide_another_banks_rows(env: dict[str, Any]) -> None:
    """A newer row of another bank neither counts nor moves the window."""
    connection = env["connection"]
    await seed_counted(connection, "bank_0", "pay_mine", 600, "allow")
    await seed_counted(connection, "bank_1", "pay_theirs", 0, "hold")
    assert await connection.fetchval("SELECT count(*) FROM bank_decision_requests") == 2

    response = await get(env, "/v1/console/bank_0/decision-counts?window_minutes=5&slice_seconds=300")

    body = response.json()
    assert slice_totals(body) == [(1, 0, 0, 0)]
    assert body["slices"][0]["start"] == (NEWEST - timedelta(seconds=900)).isoformat()


@pytest.mark.parametrize(
    "query",
    [
        "window_minutes=4",
        "window_minutes=181",
        "slice_seconds=9",
        "slice_seconds=601",
        "window_minutes=180&slice_seconds=29",
    ],
)
async def test_decision_counts_bad_parameters_are_refused(env: dict[str, Any], query: str) -> None:
    """Out-of-range values, and more than 360 slices, answer 422."""
    response = await get(env, f"/v1/console/bank_0/decision-counts?{query}")

    assert response.status_code == 422


async def test_actions_totals_count_every_row_not_the_page(env: dict[str, Any]) -> None:
    """Five active liens stay five with limit=2; every other status and an open appeal are counted; bank_1
    sees zeros."""
    connection = env["connection"]
    ids: list[int] = []
    for index in range(9):
        case, choice = worked_example_case(f"case-{index}")
        ids += await save_case(connection, f"run-{index}", case, choice)
    freeze, freeze_choice = freeze_case("case-freeze")
    await save_case(connection, "run-freeze", freeze, freeze_choice)
    for action_id, status in ((ids[5], "released"), (ids[6], "rejected"), (ids[7], "expired"), (ids[8], "expired")):
        await connection.execute(
            "UPDATE actions SET status = $2, released_at = $3 WHERE id = $1",
            action_id,
            status,
            NEWEST if status == "released" else None,
        )
    await connection.execute(
        "INSERT INTO appeals (action_id, run_id, bank_id, reason, status, opened_at)"
        " VALUES ($1, 'run-0', 'bank_0', 'my money', 'open', $2)",
        ids[0],
        NEWEST,
    )

    limited = await get(env, "/v1/console/bank_0/actions?limit=2&status=released")
    other = await get(env, "/v1/console/bank_1/actions")

    assert len(limited.json()["items"]) == 1
    assert limited.json()["totals"] == {
        "active": 5,
        "pending_approval": 1,
        "released": 1,
        "rejected": 1,
        "expired": 2,
        "open_appeals": 1,
        "expiring_24h": 0,
    }
    assert other.json()["totals"] == NO_ACTIONS


async def test_actions_expiring_24h_is_measured_from_the_newest_decision(env: dict[str, Any]) -> None:
    """A lien lives 30 days. One ending 10 hours after the newest decision counts, one ending 30 hours after
    does not. NEWEST is a simulated time, so a count made from the server clock would find neither."""
    connection = env["connection"]
    thirty_days = timedelta(days=30)
    for run_id, decided_at in (
        ("run-soon", NEWEST - thirty_days + timedelta(hours=10)),
        ("run-later", NEWEST - thirty_days + timedelta(hours=30)),
        ("run-newest", NEWEST),
    ):
        case, choice = worked_example_case(run_id)
        await save_case(connection, run_id, case, choice, decided_at=decided_at)

    totals = (await get(env, "/v1/console/bank_0/actions")).json()["totals"]

    assert totals["active"] == 3
    assert totals["expiring_24h"] == 1


async def test_action_detail_formula_recomputes_the_stored_lien_harm(env: dict[str, Any]) -> None:
    """The lien's formula inputs, put together by hand here, give the stored 1,162,500 paise."""
    case, choice = worked_example_case()
    [action_id] = await save_case(env["connection"], "run-1", case, choice)

    decision = (await get(env, f"/v1/console/bank_0/actions/{action_id}")).json()["decision"]

    assert decision["formula_note"] is None
    lien = next(c for c in decision["candidates"] if c["action"] == "lien_on_disputed_amount")
    formula = lien["formula"]
    assert formula["restriction_days"] == 30
    assert formula["share_restricted"] == 0.25
    assert formula["at_risk_paise"] == 2_000_000
    assert formula["protected_paise"] == 500_000
    assert formula["analyst_cost_paise"] is None
    fraud = round(formula["mule_probability"] * (formula["at_risk_paise"] - formula["protected_paise"]))
    genuine = round(
        (1 - formula["mule_probability"])
        * formula["restriction_days"]
        * formula["restriction_day_cost_paise"]
        * formula["segment_weight"]
        * formula["share_restricted"]
    )
    review = 0
    assert fraud + genuine + review == decision["expected_harm_paise"] == 1_162_500


async def test_action_detail_formula_is_null_when_the_costs_file_changed(
    env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A costs file with one more line has another sha256, so no formula is sent and the note says why."""
    case, choice = worked_example_case()
    [action_id] = await save_case(env["connection"], "run-1", case, choice)
    changed = tmp_path / "decision_costs.yaml"
    changed.write_bytes(DEFAULT_COSTS_PATH.read_bytes() + b"\n# changed\n")
    monkeypatch.setattr(console_service, "DEFAULT_COSTS_PATH", changed)

    decision = (await get(env, f"/v1/console/bank_0/actions/{action_id}")).json()["decision"]

    assert decision["formula_note"] == "costs changed since this decision"
    assert len(decision["candidates"]) == 8
    assert [candidate["formula"] for candidate in decision["candidates"]] == [None] * 8
    assert decision["expected_harm_paise"] == 1_162_500
