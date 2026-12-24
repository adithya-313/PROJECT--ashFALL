# File: tests/integration/test_bank_endpoints.py
# Purpose: Proves the /v1 bank endpoints through the real FastAPI app: contracts, authentication before parsing,
#          idempotency, bank isolation and input validation.
#
# The app is called through httpx.ASGITransport WITHOUT running its lifespan. Each test gives the app a pool on its
# own throwaway schema and a ManualClock for transport time, signs requests with the real signing code, and puts
# the app's state back afterwards.
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import asyncpg
import httpx
import orjson
import pytest
from pydantic import SecretStr

from api.main import app
from api.v1.bank_keys import issue_api_key
from api.v1.models import POLICY
from api.v1.signing import sign_outgoing
from core.config import config
from core.event_clock import IST, ManualClock
from tests.integration.conftest import get_test_database_url

pytestmark = pytest.mark.anyio

BANKS = ("bank_0", "bank_1", "bank_2")
START_TIME = datetime(2026, 10, 28, 12, 0, 0, tzinfo=IST)
OLD_EVENT_TIME = "2020-01-01T10:00:00+05:30"
RECENT_EVENT_TIME = "2026-10-28T11:30:00+05:30"


@dataclass
class EndpointEnv:
    """Everything a test needs: the owner connection, the transport clock and one API key per bank."""

    connection: asyncpg.Connection
    clock: ManualClock
    api_keys: dict[str, str]


@pytest.fixture
async def env(isolated_schema, monkeypatch: pytest.MonkeyPatch):
    """Gives the real app a pool on the isolated schema and a ManualClock, issues keys, and restores app.state."""
    connection, schema_name = isolated_schema
    pool = await asyncpg.create_pool(
        dsn=get_test_database_url(), min_size=1, max_size=3, server_settings={"search_path": schema_name}
    )
    assert pool is not None
    for bank_id in BANKS:
        secret_text = f"test_secret_for_{bank_id}_32_chars_min!"
        monkeypatch.setattr(config, f"bank_signing_secret_{bank_id}", SecretStr(secret_text))
    api_keys: dict[str, str] = {}
    for bank_id in BANKS:
        _, api_keys[bank_id] = await issue_api_key(connection, bank_id)

    clock = ManualClock(START_TIME)
    saved_state: dict[str, Any] = {}
    for name in ("db_pool", "transport_clock"):
        if hasattr(app.state, name):
            saved_state[name] = getattr(app.state, name)
    app.state.db_pool = pool
    app.state.transport_clock = clock
    try:
        yield EndpointEnv(connection=connection, clock=clock, api_keys=api_keys)
    finally:
        for name in ("db_pool", "transport_clock"):
            if name in saved_state:
                setattr(app.state, name, saved_state[name])
            else:
                delattr(app.state, name)
        await pool.close()


def signed_headers(
    env: EndpointEnv,
    bank_id: str,
    method: str,
    path: str,
    body: bytes,
    idempotency_key: str | None = None,
    signing_clock: ManualClock | None = None,
) -> dict[str, str]:
    """Signs a request with the real signing code, then swaps in the bank's issued API key for the key header."""
    nonce = uuid.uuid4().hex
    headers = sign_outgoing(bank_id, method, path, body, signing_clock or env.clock, nonce)
    headers["X-Ashfall-Key"] = env.api_keys[bank_id]
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key
    return headers


async def post_json(
    env: EndpointEnv,
    bank_id: str,
    path: str,
    payload: dict[str, Any],
    idempotency_key: str,
    signing_clock: ManualClock | None = None,
) -> httpx.Response:
    """Sends one signed POST with a JSON body to the real app."""
    body = orjson.dumps(payload)
    headers = signed_headers(env, bank_id, "POST", path, body, idempotency_key, signing_clock)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.post(path, content=body, headers=headers)


async def get_signed(env: EndpointEnv, bank_id: str, path: str) -> httpx.Response:
    """Sends one signed GET to the real app."""
    headers = signed_headers(env, bank_id, "GET", path, b"")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.get(path, headers=headers)


def transaction_payload(payment_id: str = "pmt_ep_001", **overrides: Any) -> dict[str, Any]:
    """A valid debit side from bank_0 to bank_1; tests change single fields through overrides."""
    payload: dict[str, Any] = {
        "payment_id": payment_id,
        "side": "debit",
        "account_id": "acc_bank0_a",
        "counterparty_vpa": "shop@bank1",
        "counterparty_bank_id": "bank_1",
        "sender_bank_id": "bank_0",
        "receiver_bank_id": "bank_1",
        "amount_paise": 150000,
        "event_time": RECENT_EVENT_TIME,
        "status": "success",
    }
    payload.update(overrides)
    return payload


def decision_payload(payment_id: str = "pmt_dec_001") -> dict[str, Any]:
    """A valid decision request."""
    return {
        "payment_id": payment_id,
        "sender_account_id": "acc_bank0_a",
        "receiver_bank_id": "bank_1",
        "receiver_vpa": "shop@bank1",
        "amount_paise": 250000,
        "event_time": RECENT_EVENT_TIME,
        "channel": "upi_app",
        "payee_type": "merchant",
    }


def account_event_payload(event_id: str = "evt_ep_001") -> dict[str, Any]:
    """A valid account event."""
    return {
        "event_id": event_id,
        "account_id": "acc_bank0_a",
        "kind": "sim_swap",
        "event_time": RECENT_EVENT_TIME,
        "details": {"carrier": "example"},
    }


async def test_decisions_contract(env: EndpointEnv) -> None:
    """POST /v1/decisions answers 200 with an unscored decision in shadow mode and stores one request row."""
    response = await post_json(env, "bank_0", "/v1/decisions", decision_payload(), "idem_decision_0001")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"payment_id", "decision", "mode", "reason"}
    assert body["payment_id"] == "pmt_dec_001"
    assert body["decision"] == "unscored"
    assert body["mode"] == "shadow"
    assert body["reason"] == "scoring is not enabled until Level 19"
    rows = await env.connection.fetch("SELECT bank_id, payment_id, decision, mode FROM bank_decision_requests")
    assert [tuple(row.values()) for row in rows] == [("bank_0", "pmt_dec_001", "unscored", "shadow")]


async def test_same_payment_under_a_different_key_is_already_decided(env: EndpointEnv) -> None:
    """The same payment id with a new idempotency key is a 409 payment_already_decided, with nothing extra stored."""
    first = await post_json(env, "bank_0", "/v1/decisions", decision_payload(), "idem_decision_0001")
    second = await post_json(env, "bank_0", "/v1/decisions", decision_payload(), "idem_decision_0002")

    assert first.status_code == 200
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "payment_already_decided"
    assert await env.connection.fetchval("SELECT count(*) FROM bank_decision_requests") == 1
    assert await env.connection.fetchval("SELECT count(*) FROM bank_idempotency_keys") == 1


async def test_transactions_contract(env: EndpointEnv) -> None:
    """POST /v1/transactions answers 201 with ids and was_replay false, and stores the row and its outbox event."""
    response = await post_json(env, "bank_0", "/v1/transactions", transaction_payload(), "idem_transaction_001")

    assert response.status_code == 201
    body = response.json()
    assert set(body) == {"transaction_id", "event_id", "was_replay"}
    assert body["was_replay"] is False
    row = await env.connection.fetchrow("SELECT bank_id, payment_id, side, amount_paise FROM transactions")
    stored = (row["bank_id"], row["payment_id"], row["side"], row["amount_paise"])
    assert stored == ("bank_0", "pmt_ep_001", "debit", 150000)
    assert await env.connection.fetchval("SELECT count(*) FROM outbox") == 1


async def test_account_events_contract(env: EndpointEnv) -> None:
    """POST /v1/account-events answers 201 once, and 200 duplicate true when the same event id comes under a new key."""
    first = await post_json(env, "bank_0", "/v1/account-events", account_event_payload(), "idem_event_0000001")
    second = await post_json(env, "bank_0", "/v1/account-events", account_event_payload(), "idem_event_0000002")

    assert first.status_code == 201
    assert first.json() == {"event_id": "evt_ep_001", "duplicate": False}
    assert second.status_code == 200
    assert second.json() == {"event_id": "evt_ep_001", "duplicate": True}
    assert await env.connection.fetchval("SELECT count(*) FROM bank_account_events") == 1


async def test_account_risk_contract(env: EndpointEnv) -> None:
    """GET /v1/accounts/{id}/risk answers 200 unscored for an account the bank has a transaction for."""
    await post_json(env, "bank_0", "/v1/transactions", transaction_payload(), "idem_transaction_001")

    response = await get_signed(env, "bank_0", "/v1/accounts/acc_bank0_a/risk")

    assert response.status_code == 200
    assert response.json() == {"account_id": "acc_bank0_a", "risk": "unscored", "mode": "shadow"}


async def test_account_risk_for_an_invalid_id_is_422(env: EndpointEnv) -> None:
    """An account id with characters outside the identifier alphabet is refused with 422 after authentication."""
    # The server checks the signature over the raw wire path (request.scope["raw_path"]), so the test signs the
    # encoded path with %20.
    response = await get_signed(env, "bank_0", "/v1/accounts/bad%20id/risk")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_account_id"


async def test_signature_for_encoded_path_does_not_verify_for_a_different_encoding(
    env: EndpointEnv,
) -> None:
    """A signature generated for one raw path encoding does not verify for a different encoding."""
    # 1. Signing the decoded path with literal space does not verify when sent as %20 on the wire
    headers_decoded = signed_headers(env, "bank_0", "GET", "/v1/accounts/bad id/risk", b"")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp_decoded = await client.get("/v1/accounts/bad%20id/risk", headers=headers_decoded)
    assert resp_decoded.status_code == 401
    assert resp_decoded.json()["error"]["code"] == "bad_signature"

    # 2. Signing the percent-encoded path does not verify if requested with a different raw form (e.g. +)
    headers_encoded = signed_headers(env, "bank_0", "GET", "/v1/accounts/bad%20id/risk", b"")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp_diff = await client.get("/v1/accounts/bad+id/risk", headers=headers_encoded)
    assert resp_diff.status_code == 401
    assert resp_diff.json()["error"]["code"] == "bad_signature"


async def test_same_key_same_body_creates_one_record(env: EndpointEnv) -> None:
    """Sending the same key and body twice stores one transaction and one outbox event, and replays the answer."""
    payload = transaction_payload()
    first = await post_json(env, "bank_0", "/v1/transactions", payload, "idem_transaction_001")
    second = await post_json(env, "bank_0", "/v1/transactions", payload, "idem_transaction_001")

    assert first.status_code == 201
    assert second.status_code == 201
    assert second.json() == first.json()
    assert "idempotent-replayed" not in first.headers
    assert second.headers["Idempotent-Replayed"] == "true"
    assert await env.connection.fetchval("SELECT count(*) FROM transactions") == 1
    assert await env.connection.fetchval("SELECT count(*) FROM outbox") == 1


async def test_same_key_different_body_returns_409(env: EndpointEnv) -> None:
    """Reusing an idempotency key with a different body is a 409 idempotency_key_reused and stores nothing new."""
    first = await post_json(env, "bank_0", "/v1/transactions", transaction_payload(), "idem_transaction_001")
    second = await post_json(
        env, "bank_0", "/v1/transactions", transaction_payload(amount_paise=999), "idem_transaction_001"
    )

    assert first.status_code == 201
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "idempotency_key_reused"
    assert await env.connection.fetchval("SELECT count(*) FROM transactions") == 1


async def test_fast_replay_old_event_time_fresh_signature_accepted(env: EndpointEnv) -> None:
    """A payment from 2020 is accepted when its signature is fresh: freshness is transport time, not event time."""
    response = await post_json(
        env, "bank_0", "/v1/transactions", transaction_payload(event_time=OLD_EVENT_TIME), "idem_transaction_001"
    )

    assert 200 <= response.status_code < 300


async def test_stale_signature_refused(env: EndpointEnv) -> None:
    """A signature whose timestamp is 301 seconds old is refused with 401 stale_signature."""
    stale_clock = ManualClock(START_TIME - timedelta(seconds=301))

    response = await post_json(
        env, "bank_0", "/v1/transactions", transaction_payload(), "idem_transaction_001", signing_clock=stale_clock
    )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "stale_signature"


async def test_unsigned_malformed_body_gets_401_not_422(env: EndpointEnv) -> None:
    """An unsigned request with a broken body is answered 401: authentication runs before the body is parsed."""
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/transactions", content=b"{this is not json", headers={})

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "missing_auth_headers"


async def test_bank_1_cannot_see_bank_2_account_risk(env: EndpointEnv) -> None:
    """Bank 1 gets the same 404 for bank 2's account as for an account that does not exist."""
    payload = transaction_payload(
        "pmt_bank2_001", account_id="acc_bank2_x", sender_bank_id="bank_2", receiver_bank_id="bank_1",
        counterparty_bank_id="bank_1",
    )
    stored = await post_json(env, "bank_2", "/v1/transactions", payload, "idem_bank2_00001")
    assert stored.status_code == 201

    other_banks_account = await get_signed(env, "bank_1", "/v1/accounts/acc_bank2_x/risk")
    no_such_account = await get_signed(env, "bank_1", "/v1/accounts/acc_nobody_at_all/risk")
    owner_view = await get_signed(env, "bank_2", "/v1/accounts/acc_bank2_x/risk")

    assert other_banks_account.status_code == 404
    assert no_such_account.status_code == 404
    assert other_banks_account.json() == no_such_account.json()
    assert other_banks_account.json()["error"]["code"] == "account_not_found"
    assert owner_view.status_code == 200


async def test_body_with_bank_id_field_is_rejected(env: EndpointEnv) -> None:
    """A body that names a bank_id is refused with 422 listing the field, because the bank comes from the key."""
    payload = transaction_payload()
    payload["bank_id"] = "bank_1"

    response = await post_json(env, "bank_0", "/v1/transactions", payload, "idem_transaction_001")

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_body"
    assert "bank_id" in error["message"]
    assert "bank_1" not in error["message"]
    assert await env.connection.fetchval("SELECT count(*) FROM transactions") == 0


async def test_transaction_side_bank_must_match_authenticated_bank(env: EndpointEnv) -> None:
    """With bank 1's key, a debit side whose sender bank is bank 2 is refused with 422 and stores nothing."""
    payload = transaction_payload(sender_bank_id="bank_2")

    response = await post_json(env, "bank_1", "/v1/transactions", payload, "idem_transaction_001")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_body"
    assert await env.connection.fetchval("SELECT count(*) FROM transactions") == 0


def complaint_payload(complaint_id: str = "cmp_ep_001", **overrides: Any) -> dict[str, Any]:
    """A valid complaint naming two payments; tests change single fields through overrides."""
    payload: dict[str, Any] = {
        "complaint_id": complaint_id,
        "complainant_account": "acc_victim_01",
        "reported_account": "acc_mule_01",
        "reported_bank_id": "bank_1",
        "payment_ids": ["pmt_ep_001", "pmt_ep_002"],
        "claimed_type": "investment",
        "received_at": RECENT_EVENT_TIME,
    }
    payload.update(overrides)
    return payload


def feedback_payload(feedback_id: str = "fb_ep_001") -> dict[str, Any]:
    """A valid feedback record."""
    return {
        "feedback_id": feedback_id,
        "payment_id": "pmt_ep_001",
        "outcome": "confirmed_fraud",
        "note": "Customer confirmed the payment was a scam",
        "event_time": RECENT_EVENT_TIME,
    }


async def test_complaints_contract(env: EndpointEnv) -> None:
    """POST /v1/complaints answers 201 with the complaint id and stores one row holding both payment ids."""
    response = await post_json(env, "bank_0", "/v1/complaints", complaint_payload(), "idem_complaint_00001")

    assert response.status_code == 201
    assert response.json() == {"complaint_id": "cmp_ep_001"}
    row = await env.connection.fetchrow("SELECT bank_id, complaint_id, payment_ids, claimed_type FROM bank_complaints")
    assert row["bank_id"] == "bank_0"
    assert row["complaint_id"] == "cmp_ep_001"
    assert list(row["payment_ids"]) == ["pmt_ep_001", "pmt_ep_002"]
    assert row["claimed_type"] == "investment"


async def test_feedback_contract(env: EndpointEnv) -> None:
    """POST /v1/feedback answers 201 with the feedback id and stores one row."""
    response = await post_json(env, "bank_0", "/v1/feedback", feedback_payload(), "idem_feedback_000001")

    assert response.status_code == 201
    assert response.json() == {"feedback_id": "fb_ep_001"}
    row = await env.connection.fetchrow("SELECT bank_id, feedback_id, outcome FROM bank_feedback")
    assert (row["bank_id"], row["feedback_id"], row["outcome"]) == ("bank_0", "fb_ep_001", "confirmed_fraud")


async def test_duplicate_business_id_under_a_new_key_returns_409(env: EndpointEnv) -> None:
    """The same complaint id, or feedback id, under a different idempotency key is a 409 duplicate_record."""
    first_complaint = await post_json(env, "bank_0", "/v1/complaints", complaint_payload(), "idem_complaint_00001")
    second_complaint = await post_json(env, "bank_0", "/v1/complaints", complaint_payload(), "idem_complaint_00002")
    first_feedback = await post_json(env, "bank_0", "/v1/feedback", feedback_payload(), "idem_feedback_000001")
    second_feedback = await post_json(env, "bank_0", "/v1/feedback", feedback_payload(), "idem_feedback_000002")

    assert first_complaint.status_code == 201
    assert second_complaint.status_code == 409
    assert second_complaint.json()["error"]["code"] == "duplicate_record"
    assert first_feedback.status_code == 201
    assert second_feedback.status_code == 409
    assert second_feedback.json()["error"]["code"] == "duplicate_record"
    assert await env.connection.fetchval("SELECT count(*) FROM bank_complaints") == 1
    assert await env.connection.fetchval("SELECT count(*) FROM bank_feedback") == 1


async def test_a_complaint_asks_for_a_trace_only_when_the_tracer_is_on(
    env: EndpointEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switched off, a complaint is stored as before. Switched on, it also writes one trace, and a retry adds none."""
    payments = ["a1b2c3d4e5f60718-1", "a1b2c3d4e5f60718-2"]
    first = complaint_payload("cmp_ep_off", payment_ids=payments)
    assert (await post_json(env, "bank_0", "/v1/complaints", first, "idem_complaint_00001")).status_code == 201
    assert await env.connection.fetchval("SELECT count(*) FROM traces") == 0

    monkeypatch.setattr(config, "money_tracer_enabled", True)
    second = complaint_payload("cmp_ep_on", payment_ids=payments)
    for _ in range(2):
        assert (await post_json(env, "bank_0", "/v1/complaints", second, "idem_complaint_00002")).status_code == 201
    [trace] = await env.connection.fetch("SELECT * FROM traces")
    assert (trace["bank_id"], trace["run_id"], trace["complaint_id"]) == ("bank_0", "a1b2c3d4e5f60718", "cmp_ep_on")
    assert (trace["status"], trace["as_of"]) == ("running", datetime.fromisoformat(second["received_at"]))
    seeds = orjson.loads(trace["seeds"])
    assert [seed["payment_id"] for seed in seeds] == payments
    assert [seed["traced"] for seed in seeds] == [None, None], "all of the victim's own payments is disputed"


async def test_complaint_with_empty_payment_ids_is_422(env: EndpointEnv) -> None:
    """A complaint that names no payment is refused with 422 naming payment_ids, and nothing is stored."""
    response = await post_json(
        env, "bank_0", "/v1/complaints", complaint_payload(payment_ids=[]), "idem_complaint_00001"
    )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_body"
    assert "payment_ids" in error["message"]
    assert await env.connection.fetchval("SELECT count(*) FROM bank_complaints") == 0


async def test_complaint_naming_too_many_payments_is_422(env: EndpointEnv) -> None:
    """A complaint with more payment ids than the policy allows (50) is refused with 422."""
    too_many = [f"pmt_many_{index:03d}" for index in range(51)]

    response = await post_json(
        env, "bank_0", "/v1/complaints", complaint_payload(payment_ids=too_many), "idem_complaint_00001"
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_body"


async def test_nul_character_in_body_is_422_not_500(env: EndpointEnv) -> None:
    """NUL character in top-level field, list item, or nested details is refused with 422, writing no rows."""
    # 1. Top-level string field (note in feedback)
    fb = feedback_payload()
    fb["note"] = "scam\x00note"
    resp_top = await post_json(env, "bank_0", "/v1/feedback", fb, "idem_nul_top_001")
    assert resp_top.status_code == 422
    assert resp_top.json()["error"]["code"] == "invalid_body"
    assert await env.connection.fetchval("SELECT count(*) FROM bank_feedback") == 0

    # 2. List item (payment_ids item in complaint)
    cmp_body = complaint_payload(payment_ids=["pmt_ep_001", "pmt_ep_\x00bad"])
    resp_list = await post_json(env, "bank_0", "/v1/complaints", cmp_body, "idem_nul_list_001")
    assert resp_list.status_code == 422
    assert resp_list.json()["error"]["code"] == "invalid_body"
    assert await env.connection.fetchval("SELECT count(*) FROM bank_complaints") == 0

    # 3. Nested details value (nested dict in account-events)
    evt = account_event_payload()
    evt["details"] = {"device": {"os_version": "android\x00build"}}
    resp_nested = await post_json(env, "bank_0", "/v1/account-events", evt, "idem_nul_nested_001")
    assert resp_nested.status_code == 422
    assert resp_nested.json()["error"]["code"] == "invalid_body"
    assert await env.connection.fetchval("SELECT count(*) FROM bank_account_events") == 0


async def test_nul_character_in_risk_path_is_422(env: EndpointEnv) -> None:
    """An account id in the risk path containing a NUL character (%00) is refused with 422 invalid_account_id."""
    response = await get_signed(env, "bank_0", "/v1/accounts/acc%00test/risk")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_account_id"


async def test_per_bank_mode_evaluation_and_storage(
    env: EndpointEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When bank_1 is set to live mode, decisions for bank_1 report and store 'live' while bank_0 reports 'shadow'."""
    # Patch the loaded policy bank_modes mapping for bank_1 to live, restoring automatically after test.
    monkeypatch.setitem(POLICY.bank_modes, "bank_1", "live")

    # 1. Request decision for bank_0 (remains shadow)
    b0_payload = decision_payload(payment_id="pmt_mode_b0")
    b0_resp = await post_json(env, "bank_0", "/v1/decisions", b0_payload, "idem_mode_b0")
    assert b0_resp.status_code == 200
    assert b0_resp.json()["mode"] == "shadow"

    b0_row = await env.connection.fetchrow(
        "SELECT mode FROM bank_decision_requests WHERE payment_id = 'pmt_mode_b0'"
    )
    assert b0_row is not None
    assert b0_row["mode"] == "shadow"

    # 2. Request decision for bank_1 (operating in live mode)
    b1_payload = decision_payload(payment_id="pmt_mode_b1")
    b1_payload["sender_account_id"] = "acc_bank1_a"
    b1_resp = await post_json(env, "bank_1", "/v1/decisions", b1_payload, "idem_mode_b1")
    assert b1_resp.status_code == 200
    assert b1_resp.json()["mode"] == "live"

    b1_row = await env.connection.fetchrow(
        "SELECT mode FROM bank_decision_requests WHERE payment_id = 'pmt_mode_b1'"
    )
    assert b1_row is not None
    assert b1_row["mode"] == "live"

