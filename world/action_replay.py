"""
world/action_replay.py

WHAT: Turns the action-change webhook payloads that ashFALL sends to a bank into outside events the world can
apply, and runs a world with those events queued beside any outside events the caller already supplied.

WHY: A bank decision becomes real inside the world only when its action is applied to the account: a lien keeps
part of the balance back, a debit hold blocks outgoing payments, and a release ends one of them. The webhook
payload is the message between the decision side and the world side, so this module reads those messages and
builds the matching events. Actions that live at the payment level (a warning or a short delay) do not change an
account, and actions still waiting for approval or already rejected or expired do not apply; they are counted so
the caller can see how many payloads changed nothing.

TERM: outside event: something done to an account by a bank or authority, not by the account holder, e.g. a
      lien of Rs 500 placed at minute 1,440.
TERM: lien: a block on part of an account's money; the money stays in the account but cannot be spent.
TERM: debit hold: a block on every outgoing payment from an account, whatever its balance.
TERM: release: the end of one lien or debit hold, named by its encumbrance id.
TERM: encumbrance id: the name of one lien or debit hold, used later to release it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, datetime
from typing import Any

from core.event_clock import ist_to_world_minute
from world.clock import WORLD_START_DATE
from world.fast_mode import FastRunSettings
from world.gang_config import GangConfig
from world.interactive_records import FraudInputs, InteractiveWorldOutput, RunnerSettings
from world.interactive_runner import run_interactive_world
from world.outside_events import OutsideEvent, validate_outside_event

LIEN_ACTIONS: frozenset[str] = frozenset({"lien_on_disputed_amount", "hold_reported_amount"})
DEBIT_HOLD_ACTIONS: frozenset[str] = frozenset(
    {
        "suspend_digital_services",
        "temporary_debit_hold_rbi_draft",
        "full_account_freeze",
    }
)
PAYMENT_LEVEL_ACTIONS: frozenset[str] = frozenset({"pre_payment_warning", "short_payment_delay"})
KNOWN_ACTIONS: frozenset[str] = LIEN_ACTIONS | DEBIT_HOLD_ACTIONS | PAYMENT_LEVEL_ACTIONS
ACTIVE_STATUS: str = "active"
RELEASED_STATUS: str = "released"
NOT_APPLIED_STATUSES: frozenset[str] = frozenset({"pending_approval", "rejected", "expired"})
ALL_STATUSES: frozenset[str] = frozenset({ACTIVE_STATUS, RELEASED_STATUS}) | NOT_APPLIED_STATUSES
PAYMENT_LEVEL_COUNT_KEY: str = "payment_level_not_in_world"


def _payload_value(payload: Mapping[str, Any], key: str) -> Any:
    """
    Purpose:
        Reads one key from a webhook payload and raises ValueError naming the key when it is absent.

    Inputs:
        payload: One webhook payload mapping, as parsed from JSON.
        key: The payload key to read.

    Returns:
        The value stored under the key, which may be None for a nullable key.

    Side effects / errors:
        Raises ValueError when the key is missing, so a half-written payload never silently becomes an event.
    """
    if key not in payload:
        raise ValueError(f"action payload is missing required key '{key}'")
    return payload[key]


def _required_text(payload: Mapping[str, Any], key: str) -> str:
    """
    Purpose:
        Reads one payload key that must hold a non-empty string.

    Inputs:
        payload: One webhook payload mapping.
        key: The payload key to read.

    Returns:
        The non-empty string value.

    Side effects / errors:
        Raises ValueError naming the key when it is missing, null, empty, or not a string.
    """
    value = _payload_value(payload, key)
    if not isinstance(value, str) or value == "":
        raise ValueError(f"action payload key '{key}' must be a non-empty string, got {value!r}")
    return value


def _required_int(payload: Mapping[str, Any], key: str) -> int:
    """
    Purpose:
        Reads one payload key that must hold a whole number, refusing booleans, text and null.

    Inputs:
        payload: One webhook payload mapping.
        key: The payload key to read.

    Returns:
        The integer value.

    Side effects / errors:
        Raises ValueError naming the key when it is missing, null, a boolean, or not an integer.
    """
    value = _payload_value(payload, key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"action payload key '{key}' must be an integer, got {value!r}")
    return value


def _event_minute(payload: Mapping[str, Any], key: str, world_start: date) -> int:
    """
    Purpose:
        Reads one ISO-8601 timestamp from the payload and converts it to a world minute from world_start.

    Inputs:
        payload: One webhook payload mapping.
        key: The timestamp key, "starts_at" or "released_at".
        world_start: The calendar date the world starts on.

    Returns:
        The whole minute count since midnight of world_start.

    Side effects / errors:
        Raises ValueError naming the key when it is missing, not parseable ISO-8601 text, or has no UTC offset.
    """
    text = _required_text(payload, key)
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as error:
        raise ValueError(f"action payload key '{key}' is not an ISO-8601 timestamp: {text!r}") from error
    if moment.tzinfo is None:
        raise ValueError(f"action payload key '{key}' must include a UTC offset, got {text!r}")
    return ist_to_world_minute(moment, world_start)


def _hold_encumbrance_id(payload: Mapping[str, Any]) -> str:
    """
    Purpose:
        Names a debit-hold event: the payload's encumbrance_id when it has one, otherwise "action_" plus action_id.

    Inputs:
        payload: One webhook payload mapping.

    Returns:
        The encumbrance id string for the debit hold.

    Side effects / errors:
        Raises ValueError when encumbrance_id is neither null nor a non-empty string, or when it is null and
        action_id is missing or not a non-empty string or integer.
    """
    encumbrance_value = _payload_value(payload, "encumbrance_id")
    if encumbrance_value is None:
        action_id = _payload_value(payload, "action_id")
        if isinstance(action_id, bool) or not isinstance(action_id, (str, int)) or action_id == "":
            raise ValueError(
                f"action payload needs a non-empty action_id when encumbrance_id is null, got {action_id!r}"
            )
        return f"action_{action_id}"
    if not isinstance(encumbrance_value, str) or encumbrance_value == "":
        raise ValueError(
            f"action payload key 'encumbrance_id' must be a non-empty string or null, got {encumbrance_value!r}"
        )
    return encumbrance_value


def action_payloads_to_outside_events(
    payloads: Sequence[Mapping[str, Any]],
    world_start: date,
) -> tuple[tuple[OutsideEvent, ...], dict[str, int]]:
    """
    Purpose:
        Converts webhook payload dictionaries into validated outside events for the world, plus counts of the
        payloads that do not change an account.

    Inputs:
        payloads: The webhook payload mappings, already parsed from JSON by the caller.
        world_start: The calendar date the world starts on; timestamps become minutes from its midnight IST.

    Key logic:
        1. For each payload, read status and action. An unknown status or action raises ValueError naming it.
        2. Status "active":
           - lien_on_disputed_amount and hold_reported_amount become a "lien" event with the payload's
             account_id, amount_paise and encumbrance_id, at the starts_at minute.
           - suspend_digital_services, temporary_debit_hold_rbi_draft and full_account_freeze become a
             "debit_hold" event on the account, at the starts_at minute, named by the payload's encumbrance_id
             or "action_<action_id>" when that id is null.
           - pre_payment_warning and short_payment_delay change no account; each is counted under
             "payment_level_not_in_world".
        3. Status "released" becomes a "release" event with the same encumbrance_id, at the released_at minute.
        4. Status "pending_approval", "rejected" or "expired" changes no account; each is counted under
           "<status>_not_applied".
        5. Every built event passes validate_outside_event.
        6. Events are returned sorted by (minute, encumbrance_id), so equal-minute events have a fixed order.

    Returns:
        (events, counts): the events in sorted order as a tuple, and the per-category counts that changed nothing.

    Side effects / errors:
        Raises ValueError for a missing required key, an unknown action or status, a bad timestamp, or any event
        that validate_outside_event refuses.
    """
    events: list[OutsideEvent] = []
    counts: dict[str, int] = {}

    for payload in payloads:
        status = _required_text(payload, "status")
        if status not in ALL_STATUSES:
            raise ValueError(f"unknown action status '{status}', expected one of {', '.join(sorted(ALL_STATUSES))}")
        action = _required_text(payload, "action")
        if action not in KNOWN_ACTIONS:
            raise ValueError(f"unknown action '{action}', expected one of {', '.join(sorted(KNOWN_ACTIONS))}")

        if status == ACTIVE_STATUS and action in PAYMENT_LEVEL_ACTIONS:
            counts[PAYMENT_LEVEL_COUNT_KEY] = counts.get(PAYMENT_LEVEL_COUNT_KEY, 0) + 1
            continue
        if status in NOT_APPLIED_STATUSES:
            count_key = f"{status}_not_applied"
            counts[count_key] = counts.get(count_key, 0) + 1
            continue

        if status == ACTIVE_STATUS and action in LIEN_ACTIONS:
            event = OutsideEvent(
                minute=_event_minute(payload, "starts_at", world_start),
                kind="lien",
                account_id=_required_text(payload, "account_id"),
                amount_paise=_required_int(payload, "amount_paise"),
                encumbrance_id=_required_text(payload, "encumbrance_id"),
            )
        elif status == ACTIVE_STATUS:
            event = OutsideEvent(
                minute=_event_minute(payload, "starts_at", world_start),
                kind="debit_hold",
                account_id=_required_text(payload, "account_id"),
                encumbrance_id=_hold_encumbrance_id(payload),
            )
        else:
            event = OutsideEvent(
                minute=_event_minute(payload, "released_at", world_start),
                kind="release",
                encumbrance_id=_required_text(payload, "encumbrance_id"),
            )

        validate_outside_event(event)
        events.append(event)

    ordered_events = tuple(sorted(events, key=lambda event: (event.minute, event.encumbrance_id or "")))
    return ordered_events, counts


def run_action_replay(
    fast_settings: FastRunSettings,
    payloads: Sequence[Mapping[str, Any]],
    runner_settings: RunnerSettings | None = None,
    fraud_inputs: FraudInputs | None = None,
    gang_configs: Sequence[GangConfig] | None = None,
    code_version: str | None = None,
    configs: Any = None,
) -> InteractiveWorldOutput:
    """
    Purpose:
        Runs one interactive world with the action webhook payloads converted to outside events and queued
        beside any outside events the caller already supplied.

    Inputs:
        fast_settings: Sizing and calendar configuration for the world run.
        payloads: Webhook payload mappings to apply as outside events.
        runner_settings: Optional simulation feature flags; defaults to fraud_enabled=True, matching hold replay.
        fraud_inputs: Optional pre-built fraud inputs; its outside events stay in place and the action events
            are added after them.
        gang_configs: Optional sequence of gang configurations.
        code_version: Optional version identifier recorded on the run.
        configs: Optional layered world configurations, passed to run_interactive_world unchanged.

    Key logic:
        1. Resolve the default runner settings, fraud inputs and gang tuple the same way hold replay does.
        2. Convert the payloads with action_payloads_to_outside_events, using the fixed world start date that
           every world plan clock uses.
        3. Merge the converted events into a copy of fraud_inputs.outside_events with dataclasses.replace, the
           same way hold replay merges its liens.
        4. Run run_interactive_world with the merged inputs and return its output.

    Returns:
        The InteractiveWorldOutput of the run with the actions applied.

    Side effects / errors:
        Lets ValueError from the payload conversion or from run_interactive_world out unchanged.
    """
    active_runner_settings = runner_settings if runner_settings is not None else RunnerSettings(fraud_enabled=True)
    active_fraud_inputs = fraud_inputs if fraud_inputs is not None else FraudInputs()
    active_gangs = tuple(gang_configs) if gang_configs is not None else ()

    action_events, _counts = action_payloads_to_outside_events(payloads, WORLD_START_DATE)
    merged_outside_events = tuple(list(active_fraud_inputs.outside_events) + list(action_events))
    fraud_inputs_with_actions = replace(active_fraud_inputs, outside_events=merged_outside_events)

    return run_interactive_world(
        fast_settings,
        runner_settings=active_runner_settings,
        fraud_inputs=fraud_inputs_with_actions,
        gang_configs=active_gangs,
        configs=configs,
        code_version=code_version,
    )
