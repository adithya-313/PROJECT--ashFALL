# File: tests/unit/decisions/test_action_webhooks.py
# Purpose: Proves decisions.action_webhooks signs one webhook per action status with the agreed event name and
#          payload keys, and that the signed result verifies until one byte of the body changes.
"""
What these tests check
    decisions.action_webhooks.build_action_webhook turns a saved action row into a signed webhook. These tests
    prove four things:

    1. Each of the five action statuses maps to its own event name.
    2. The payload holds exactly the twelve agreed keys, with the row's values and ISO-8601 times with offset.
    3. verify_signed_webhook accepts the body and headers the function returns.
    4. Changing one byte of the body makes verification fail. An unknown status raises ValueError.

How to run
    py -3.12 -m pytest tests/unit/decisions/test_action_webhooks.py -q -p no:cacheprovider
"""

from datetime import datetime, timedelta

import orjson
import pytest
from pydantic import SecretStr

from api.v1.webhooks import verify_signed_webhook
from core.config import config
from core.event_clock import IST, ManualClock
from decisions.action_store import StoredAction
from decisions.action_webhooks import ACTION_EVENT_TYPES, build_action_webhook

NOW = datetime(2026, 10, 28, 12, 0, 0, tzinfo=IST)
MAX_AGE_SECONDS = 300
NONCE = "action_webhook_nonce_0123456789"
BANK_ID = "bank_0"
RUN_ID = "run-wh-001"
STARTS_AT = datetime(2026, 10, 28, 11, 0, 0, tzinfo=IST)
EXPIRES_AT = STARTS_AT + timedelta(days=30)
EXPECTED_PAYLOAD_KEYS = {
    "run_id",
    "bank_id",
    "action_id",
    "action",
    "account_id",
    "complaint_id",
    "encumbrance_id",
    "amount_paise",
    "status",
    "starts_at",
    "expires_at",
    "released_at",
}


@pytest.fixture(autouse=True)
def bank_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gives bank_0 a signing secret for every test in this file."""
    monkeypatch.setattr(config, "bank_signing_secret_bank_0", SecretStr("webhook_secret_bank_0_32_chars_min!"))


def _stored_action(status: str) -> StoredAction:
    """Builds one saved action row in the given status; a released row carries its released_at."""
    released_at = STARTS_AT + timedelta(hours=2) if status == "released" else None
    return StoredAction(
        id=42,
        action="lien_on_disputed_amount",
        account_id="acc_person_000003",
        complaint_id="c1",
        encumbrance_id="lien_c1",
        amount_paise=500_000,
        status=status,
        starts_at=STARTS_AT,
        expires_at=EXPIRES_AT,
        released_at=released_at,
    )


@pytest.mark.parametrize(
    ("status", "event_type"),
    [
        ("active", "action.applied"),
        ("pending_approval", "action.pending_approval"),
        ("released", "action.released"),
        ("rejected", "action.rejected"),
        ("expired", "action.expired"),
    ],
)
def test_each_status_maps_to_its_event_type(status: str, event_type: str) -> None:
    """Each action status produces a webhook whose event_type is the one agreed for that status."""
    clock = ManualClock(NOW)
    body, _headers = build_action_webhook(BANK_ID, RUN_ID, _stored_action(status), clock, NONCE)

    parsed = orjson.loads(body)
    assert parsed["event_type"] == event_type
    assert ACTION_EVENT_TYPES[status] == event_type
    assert parsed["payload"]["status"] == status


def test_payload_has_exactly_the_agreed_keys_and_values() -> None:
    """The payload holds exactly the twelve agreed keys, with the row's values and ISO-8601 times."""
    clock = ManualClock(NOW)
    body, _headers = build_action_webhook(BANK_ID, RUN_ID, _stored_action("released"), clock, NONCE)

    payload = orjson.loads(body)["payload"]
    assert set(payload) == EXPECTED_PAYLOAD_KEYS
    assert payload["run_id"] == RUN_ID
    assert payload["bank_id"] == BANK_ID
    assert payload["action_id"] == 42
    assert payload["action"] == "lien_on_disputed_amount"
    assert payload["account_id"] == "acc_person_000003"
    assert payload["complaint_id"] == "c1"
    assert payload["encumbrance_id"] == "lien_c1"
    assert payload["amount_paise"] == 500_000
    assert payload["status"] == "released"
    assert payload["starts_at"] == STARTS_AT.isoformat()
    assert payload["expires_at"] == EXPIRES_AT.isoformat()
    assert payload["released_at"] == (STARTS_AT + timedelta(hours=2)).isoformat()


def test_active_payload_has_null_released_at() -> None:
    """An active action row has no released_at, so the payload sends null for that key."""
    clock = ManualClock(NOW)
    body, _headers = build_action_webhook(BANK_ID, RUN_ID, _stored_action("active"), clock, NONCE)

    payload = orjson.loads(body)["payload"]
    assert payload["released_at"] is None
    assert "+05:30" in payload["starts_at"]


def test_signed_webhook_verifies() -> None:
    """verify_signed_webhook accepts the body and headers that build_action_webhook returns."""
    clock = ManualClock(NOW)
    body, headers = build_action_webhook(BANK_ID, RUN_ID, _stored_action("active"), clock, NONCE)

    assert verify_signed_webhook(BANK_ID, headers, body, clock, MAX_AGE_SECONDS) is True


def test_changing_one_byte_of_body_fails_verification() -> None:
    """Changing one byte of the signed body makes verify_signed_webhook reject the webhook."""
    clock = ManualClock(NOW)
    body, headers = build_action_webhook(BANK_ID, RUN_ID, _stored_action("active"), clock, NONCE)
    tampered = bytes([body[0] ^ 1]) + body[1:]

    assert tampered != body
    assert verify_signed_webhook(BANK_ID, headers, tampered, clock, MAX_AGE_SECONDS) is False


def test_unknown_status_raises_value_error() -> None:
    """A status outside the five allowed statuses raises ValueError naming it instead of being signed."""
    clock = ManualClock(NOW)

    with pytest.raises(ValueError, match="invented"):
        build_action_webhook(BANK_ID, RUN_ID, _stored_action("invented"), clock, NONCE)
