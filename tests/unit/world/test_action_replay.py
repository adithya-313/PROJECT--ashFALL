"""
tests/unit/world/test_action_replay.py

WHAT: Unit tests for world/action_replay.py. They prove the payload-to-event mapping row by row, the released
path, the deterministic (minute, encumbrance_id) order, the ValueError for a missing lien amount, an applied
lien in a tiny world, and that an empty payload list leaves the world run unchanged.
"""

from datetime import date
from typing import Any

import pytest

from core.event_clock import world_minute_to_ist
from showcase.level_12_support_b import get_showcase_b_settings
from world.action_replay import action_payloads_to_outside_events, run_action_replay
from world.fast_mode import FastRunSettings
from world.interactive_records import RunnerSettings
from world.interactive_runner import run_interactive_world

WORLD_START: date = date(2026, 9, 1)
TINY_SETTINGS: FastRunSettings = FastRunSettings(101, 60, 12, 61, "training")


def _payload(
    action: str,
    status: str,
    *,
    action_id: int | str = 7,
    account_id: str = "acc_person_000001",
    encumbrance_id: str | None = "enc-1",
    amount_paise: int | None = 50_000,
    minute: int = 100,
    released_minute: int | None = None,
) -> dict[str, Any]:
    """Builds one webhook payload dictionary in the agreed shape, with optional values for edge cases."""
    released_at = None if released_minute is None else world_minute_to_ist(released_minute, WORLD_START).isoformat()
    payload: dict[str, Any] = {
        "run_id": "run-1",
        "bank_id": "bank_0",
        "action_id": action_id,
        "action": action,
        "account_id": account_id,
        "complaint_id": "c1",
        "encumbrance_id": encumbrance_id,
        "status": status,
        "starts_at": world_minute_to_ist(minute, WORLD_START).isoformat(),
        "expires_at": world_minute_to_ist(minute + 1440, WORLD_START).isoformat(),
        "released_at": released_at,
    }
    if amount_paise is not None:
        payload["amount_paise"] = amount_paise
    return payload


@pytest.mark.parametrize(
    ("action", "status", "encumbrance_id", "expected_kinds", "expected_counts"),
    [
        ("lien_on_disputed_amount", "active", "lien_c1", ("lien",), {}),
        ("hold_reported_amount", "active", "hold_c1", ("lien",), {}),
        ("suspend_digital_services", "active", None, ("debit_hold",), {}),
        ("temporary_debit_hold_rbi_draft", "active", "enc-rbi", ("debit_hold",), {}),
        ("full_account_freeze", "active", "enc-freeze", ("debit_hold",), {}),
        ("pre_payment_warning", "active", "enc-warning", (), {"payment_level_not_in_world": 1}),
        ("short_payment_delay", "active", "enc-delay", (), {"payment_level_not_in_world": 1}),
        ("lien_on_disputed_amount", "pending_approval", "lien_c1", (), {"pending_approval_not_applied": 1}),
        ("lien_on_disputed_amount", "rejected", "lien_c1", (), {"rejected_not_applied": 1}),
        ("hold_reported_amount", "expired", "hold_c1", (), {"expired_not_applied": 1}),
    ],
)
def test_conversion_table_maps_each_row(
    action: str,
    status: str,
    encumbrance_id: str | None,
    expected_kinds: tuple[str, ...],
    expected_counts: dict[str, int],
) -> None:
    """Each row of the status-then-action mapping produces the expected event kind, amount, ids and counts."""
    released_minute = 250 if status in ("released",) else None
    payload = _payload(
        action,
        status,
        encumbrance_id=encumbrance_id,
        amount_paise=50_000,
        released_minute=released_minute,
    )

    events, counts = action_payloads_to_outside_events([payload], WORLD_START)

    assert tuple(event.kind for event in events) == expected_kinds
    assert counts == expected_counts
    if action in ("lien_on_disputed_amount", "hold_reported_amount") and status == "active":
        assert events[0].minute == 100
        assert events[0].account_id == "acc_person_000001"
        assert events[0].amount_paise == 50_000
        assert events[0].encumbrance_id == encumbrance_id
    elif (
        action
        in (
            "suspend_digital_services",
            "temporary_debit_hold_rbi_draft",
            "full_account_freeze",
        )
        and status == "active"
    ):
        expected_id = encumbrance_id if encumbrance_id is not None else "action_7"
        assert events[0].minute == 100
        assert events[0].account_id == "acc_person_000001"
        assert events[0].encumbrance_id == expected_id


def test_released_payload_produces_release_at_released_minute() -> None:
    """A released payload becomes a release event with the same encumbrance_id at the released_at minute."""
    payload = _payload(
        "lien_on_disputed_amount",
        "released",
        encumbrance_id="lien_c1",
        minute=100,
        released_minute=250,
    )

    events, counts = action_payloads_to_outside_events([payload], WORLD_START)

    assert counts == {}
    assert len(events) == 1
    assert events[0].kind == "release"
    assert events[0].encumbrance_id == "lien_c1"
    assert events[0].minute == 250


def test_events_are_sorted_by_minute_then_encumbrance_id() -> None:
    """Events come out in (minute, encumbrance_id) order even when the payloads arrive in another order."""
    payloads = [
        _payload("lien_on_disputed_amount", "active", encumbrance_id="enc-b", minute=100),
        _payload("lien_on_disputed_amount", "active", encumbrance_id="enc-a", minute=100),
        _payload("lien_on_disputed_amount", "active", encumbrance_id="enc-z", minute=50),
    ]

    events, _counts = action_payloads_to_outside_events(payloads, WORLD_START)

    assert [(event.minute, event.encumbrance_id) for event in events] == [
        (50, "enc-z"),
        (100, "enc-a"),
        (100, "enc-b"),
    ]


def test_missing_amount_paise_on_active_lien_raises() -> None:
    """An active lien payload without amount_paise raises ValueError naming that key."""
    payload = _payload("lien_on_disputed_amount", "active", amount_paise=None)
    assert "amount_paise" not in payload

    with pytest.raises(ValueError, match="amount_paise"):
        action_payloads_to_outside_events([payload], WORLD_START)


def test_unknown_action_raises_value_error() -> None:
    """An action name outside the mapping raises ValueError naming it."""
    payload = _payload("made_up_action", "active")

    with pytest.raises(ValueError, match="made_up_action"):
        action_payloads_to_outside_events([payload], WORLD_START)


def test_tiny_world_applies_lien_and_logs_it() -> None:
    """A lien payload on an account in the tiny world completes a run and appears in the encumbrance log."""
    settings, code_version = get_showcase_b_settings()
    payload = _payload(
        "lien_on_disputed_amount",
        "active",
        account_id="acc_person_000001",
        encumbrance_id="lien_action_test_01",
        amount_paise=1_000_000,
        minute=100,
    )

    output = run_action_replay(
        settings,
        [payload],
        runner_settings=RunnerSettings(fraud_enabled=True),
        code_version=code_version,
    )

    assert len(output.result.run_result.events) > 0
    assert (100, "place_lien", "lien_action_test_01") in output.result.encumbrance_log


def test_empty_payload_list_matches_plain_world_run() -> None:
    """An empty payload list gives the same run id and events as run_interactive_world with the same inputs."""
    baseline = run_interactive_world(TINY_SETTINGS, runner_settings=RunnerSettings(fraud_enabled=True))

    replay = run_action_replay(TINY_SETTINGS, [], runner_settings=RunnerSettings(fraud_enabled=True))

    assert replay.result.run_id == baseline.result.run_id
    assert replay.result.run_result.events == baseline.result.run_result.events
