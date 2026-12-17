# File: decisions/action_webhooks.py
# Purpose: Builds the signed webhook that tells a bank an action row changed status.
"""
What this file does
    When the action store saves or changes an action row, the bank that owns the account must be told. This module
    turns one saved action row into a signed webhook: it picks the event name for the row's status, builds the
    agreed payload of twelve fields, and signs the body with the bank's shared secret through
    api.v1.webhooks.build_signed_webhook.

Why the payload is flat
    The receiver needs the whole action row in one message: which run and bank it belongs to, which action row,
    what action it is, the account, the complaint and encumbrance names, the amount, the status and the three
    action times. Times are sent as ISO-8601 text with their UTC offset, or null when the row has no such time,
    so a reader can compare them without guessing a timezone.

When the status is refused
    Only the five real statuses have an event name. Any other status raises ValueError, so a bad row is never
    signed and sent as a webhook.
"""

from typing import Any

from api.v1.webhooks import build_signed_webhook
from core.event_clock import Clock
from decisions.action_store import StoredAction

__all__ = [
    "ACTION_EVENT_TYPES",
    "build_action_webhook",
]

# Maps each action status the database allows to the event name sent to the bank.
ACTION_EVENT_TYPES: dict[str, str] = {
    "active": "action.applied",
    "pending_approval": "action.pending_approval",
    "released": "action.released",
    "rejected": "action.rejected",
    "expired": "action.expired",
}


def _iso_or_none(moment: Any) -> str | None:
    """
    Purpose:
        Formats one action time for the webhook payload: an aware datetime becomes ISO-8601 text with its offset,
        and None stays None.

    Inputs:
        moment: The datetime to format, or None when the action row has no such time.

    Returns:
        The ISO-8601 string with offset, or None.

    Side effects / errors:
        Lets AttributeError out if moment is neither None nor a datetime, because that is a programming mistake.
    """
    if moment is None:
        return None
    return str(moment.isoformat())


def build_action_webhook(
    bank_id: str,
    run_id: str,
    stored_action: StoredAction,
    clock: Clock,
    nonce: str,
) -> tuple[bytes, dict[str, str]]:
    """
    Purpose:
        Builds the body and signed headers of the webhook for one saved action row.

    Inputs:
        bank_id: The receiving bank; its signing secret signs the webhook.
        run_id: The run the action row belongs to.
        stored_action: The saved actions row, as decisions.action_store returns it.
        clock: Transport clock giving the signature timestamp.
        nonce: A value unique to this webhook.

    Key logic:
        1. Look up the event name for stored_action.status. An unknown status raises ValueError naming it.
        2. Build the payload with exactly the twelve agreed keys. The action row id is sent as action_id, and the
           three action times are ISO-8601 strings with offset, or null.
        3. Sign the payload with build_signed_webhook, which wraps it as {"event_type", "payload"}.

    Returns:
        (body_bytes, headers): the exact bytes to send and the headers to send them with.

    Side effects / errors:
        Raises ValueError for an unknown status. Lets UnknownBankError or SigningNotConfiguredError out from
        build_signed_webhook when the bank or its signing secret is not configured.
    """
    event_type = ACTION_EVENT_TYPES.get(stored_action.status)
    if event_type is None:
        raise ValueError(f"action status '{stored_action.status}' is not one of {', '.join(ACTION_EVENT_TYPES)}")

    payload: dict[str, Any] = {
        "run_id": run_id,
        "bank_id": bank_id,
        "action_id": stored_action.id,
        "action": stored_action.action,
        "account_id": stored_action.account_id,
        "complaint_id": stored_action.complaint_id,
        "encumbrance_id": stored_action.encumbrance_id,
        "amount_paise": stored_action.amount_paise,
        "status": stored_action.status,
        "starts_at": _iso_or_none(stored_action.starts_at),
        "expires_at": _iso_or_none(stored_action.expires_at),
        "released_at": _iso_or_none(stored_action.released_at),
    }
    return build_signed_webhook(bank_id, event_type, payload, clock, nonce)
