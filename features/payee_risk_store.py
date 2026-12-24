"""
File: features/payee_risk_store.py

Plain-English summary:
This module stores and looks up risk information for payment receivers (payees).
When money is sent, the fraud detection system needs to know if the receiving account
might be a mule account (an account used to funnel stolen money).
Because calculating account risk in real-time is too slow, the system pre-computes
the payee's risk at each daily bank cut-off and saves the score in Redis.
Redis acts as a fast cache holding the last two daily scores for each payee.
When a payment occurs, this module finds the most recent score calculated strictly
BEFORE the payment happened. If no earlier score exists, it reports that no prior
account-day is available (instead of guessing or returning zero).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from decisions.payee_visibility import REASON_NO_PRIOR_DAY
from features.account_keys import get_default_settings


def make_payee_risk_key(
    run_id: str,
    bank_id: str,
    account_id: str,
    key_prefix: str | None = None,
) -> str:
    """
    WHAT: Constructs the standardized Redis key for an account's payee-risk history.

    WHY: Follows the established namespacing convention {prefix}:{run}:{bank}:payee_risk:{account}
    so keys from different banks, simulation runs, or accounts never collide.

    Args:
        run_id: Simulation or production run identifier.
        bank_id: Tenant commercial bank identifier.
        account_id: Customer account identifier.
        key_prefix: Optional Redis namespace prefix; defaults to account_features key_prefix.

    Returns:
        Formatted Redis key string.
    """
    prefix = key_prefix if key_prefix is not None else get_default_settings().key_prefix
    return f"{prefix}:{run_id}:{bank_id}:payee_risk:{account_id}"


#: Which of the two stores a score was read from: the day close at midnight, or live account risk (A-079).
RiskSource = Literal["day_close", "live"]


@dataclass(frozen=True)
class AccountRisk:
    """
    Purpose:
        One stored score of one account.

    Fields:
        moment: The moment the account was looked at: midnight for a day close, any time for a live score.
        raw_score: The account model's probability before calibration, from 0 to 1.
        rules_fired: How many serving rules fired on the same feature values.
        source: The store it was read from, set by the reader. None for a score that has not been stored yet. It says
            where a score came from, not what it is, so it does not count when two scores are compared.
    """

    moment: datetime
    raw_score: float
    rules_fired: int
    source: RiskSource | None = field(default=None, compare=False)


def _parse_iso_datetime(value: str | datetime) -> datetime:
    """
    WHAT: Converts a string or datetime object into an aware UTC/IST datetime object.

    WHY: Comparing timestamps requires consistent datetime objects with timezone information.
    """
    if isinstance(value, datetime):
        if value.tzinfo is None:
            # Assume UTC if naive, to prevent comparison errors
            return value.replace(tzinfo=timezone.utc)
        return value
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed
    raise ValueError(f"Expected datetime or ISO string, got {type(value).__name__}")


def write_payee_risk(
    redis_client: Any,
    run_id: str,
    bank_id: str,
    account_id: str,
    snapshot_time: datetime | str,
    raw_score: float,
    rules_fired: int,
    key_prefix: str | None = None,
) -> None:
    """
    WHAT: Saves an account-day evaluation entry in Redis, retaining only the two newest entries.

    WHY: Under A-075, Redis holds the last two account-days for each payee. Keeping the last two
    allows decisions taken during day-close to see the previous day's score while today's snapshot
    is being written, avoiding race conditions. Writing the same snapshot_time twice replaces the
    prior entry, ensuring idempotent retries.

    Key Steps:
      1. Build the namespaced Redis key.
      2. Fetch existing entries from Redis (if any).
      3. Insert or update the entry for snapshot_time.
      4. Sort entries chronologically by snapshot_time.
      5. Truncate to the newest 2 entries.
      6. Write back to Redis.

    Args:
        redis_client: Redis client connection (sync redis-py or fakeredis).
        run_id: Run identifier.
        bank_id: Bank identifier.
        account_id: Account identifier.
        snapshot_time: Timestamp of the account snapshot (datetime or ISO-8601 string).
        raw_score: Uncalibrated account model score (float between 0.0 and 1.0).
        rules_fired: Count of serving rules that triggered on this account snapshot.
        key_prefix: Optional key namespace prefix override.
    """
    if not isinstance(run_id, str) or not run_id:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    if not isinstance(bank_id, str) or not bank_id:
        raise ValueError(f"Invalid bank_id: {bank_id!r}")
    if not isinstance(account_id, str) or not account_id:
        raise ValueError(f"Invalid account_id: {account_id!r}")

    # Validate score and count
    score_val = float(raw_score)
    if math.isnan(score_val) or score_val < 0.0 or score_val > 1.0:
        raise ValueError(f"raw_score must be a valid probability in [0, 1], got {raw_score}")

    rules_count = int(rules_fired)
    if rules_count < 0:
        raise ValueError(f"rules_fired must be non-negative, got {rules_fired}")

    # Canonicalize snapshot time to ISO format string and parsed datetime
    snap_dt = _parse_iso_datetime(snapshot_time)
    snap_iso = snap_dt.isoformat()

    key = make_payee_risk_key(run_id, bank_id, account_id, key_prefix=key_prefix)

    # Read existing entries
    existing_raw = redis_client.get(key)
    entries: list[dict[str, Any]] = []
    if existing_raw:
        if isinstance(existing_raw, bytes):
            existing_str = existing_raw.decode("utf-8")
        else:
            existing_str = str(existing_raw)
        try:
            parsed = json.loads(existing_str)
            if isinstance(parsed, list):
                entries = parsed
        except json.JSONDecodeError:
            entries = []

    # Replace existing entry with same snapshot_time or append new
    updated = False
    new_entries: list[dict[str, Any]] = []
    for item in entries:
        if isinstance(item, dict) and item.get("snapshot_time") == snap_iso:
            new_entries.append({
                "snapshot_time": snap_iso,
                "raw_score": score_val,
                "rules_fired": rules_count,
            })
            updated = True
        elif isinstance(item, dict) and "snapshot_time" in item:
            new_entries.append(item)

    if not updated:
        new_entries.append({
            "snapshot_time": snap_iso,
            "raw_score": score_val,
            "rules_fired": rules_count,
        })

    # Sort ascending by snapshot_time and keep newest two
    new_entries.sort(key=lambda x: _parse_iso_datetime(x["snapshot_time"]))
    trimmed = new_entries[-2:]

    # Save to Redis
    redis_client.set(key, json.dumps(trimmed))


def read_payee_risk(
    redis_client: Any,
    run_id: str,
    bank_id: str,
    account_id: str,
    decision_time: datetime | str,
    key_prefix: str | None = None,
) -> tuple[float, int | None, str | None]:
    """
    WHAT: Looks up the latest payee risk evaluation strictly earlier than decision_time.

    WHY: A-075 and Ground Rule 22 require strict temporal causality. A payment evaluated at
    decision_time must never observe an account snapshot evaluated at or after decision_time.
    If no strictly earlier evaluation exists or the key is absent, the system returns NaN
    with reason REASON_NO_PRIOR_DAY (never guessing 0.0).

    Args:
        redis_client: Redis client connection (sync redis-py or fakeredis).
        run_id: Run identifier.
        bank_id: Bank identifier.
        account_id: Account identifier.
        decision_time: Evaluation moment (datetime or ISO-8601 string).
        key_prefix: Optional key namespace prefix override.

    Returns:
        Tuple of (raw_score, rules_fired_count, reason_code).
        - When found: (float_score, int_rules_fired, None)
        - When missing / no prior day: (math.nan, None, REASON_NO_PRIOR_DAY)
    """
    newest = read_day_close_risk(redis_client, run_id, bank_id, account_id, decision_time, key_prefix)
    if newest is None:
        return (math.nan, None, REASON_NO_PRIOR_DAY)
    return (newest.raw_score, newest.rules_fired, None)


def read_day_close_risk(
    redis_client: Any,
    run_id: str,
    bank_id: str,
    account_id: str,
    decision_time: datetime | str,
    key_prefix: str | None = None,
) -> AccountRisk | None:
    """
    Purpose:
        Finds the newest day-close score strictly earlier than decision_time, together with its time. read_payee_risk
        gives the same score without the time.

    Inputs:
        redis_client: Redis client connection.
        run_id, bank_id, account_id: Which account, in which run and bank.
        decision_time: The moment of the decision. A score of exactly this moment is not used.
        key_prefix: Optional key namespace prefix override.

    Returns:
        The score, or None when the account has no earlier day-close score.

    Side effects / errors:
        One Redis read. Raises ValueError for an empty id or a stored entry that cannot be read.
    """
    if not isinstance(run_id, str) or not run_id:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    if not isinstance(bank_id, str) or not bank_id:
        raise ValueError(f"Invalid bank_id: {bank_id!r}")
    if not isinstance(account_id, str) or not account_id:
        raise ValueError(f"Invalid account_id: {account_id!r}")

    dec_dt = _parse_iso_datetime(decision_time)
    key = make_payee_risk_key(run_id, bank_id, account_id, key_prefix=key_prefix)

    raw_val = redis_client.get(key)
    if not raw_val:
        return None

    if isinstance(raw_val, bytes):
        raw_str = raw_val.decode("utf-8")
    else:
        raw_str = str(raw_val)

    try:
        entries = json.loads(raw_str)
    except json.JSONDecodeError:
        return None

    if not isinstance(entries, list):
        return None

    # Filter for entries strictly earlier than decision_time. A stored entry that is not a dict with a
    # snapshot_time cannot be interpreted, so it is refused by name instead of being skipped: skipping
    # would quietly make the payee look like it had no prior account-day.
    prior_entries: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict) or "snapshot_time" not in item:
            raise ValueError(
                f"Malformed payee-risk entry under Redis key {key!r}: "
                f"expected a dict with 'snapshot_time', got {item!r}"
            )
        item_dt = _parse_iso_datetime(item["snapshot_time"])
        if item_dt < dec_dt:
            prior_entries.append(item)

    if not prior_entries:
        return None

    # Newest strictly earlier entry
    prior_entries.sort(key=lambda x: _parse_iso_datetime(x["snapshot_time"]))
    newest = prior_entries[-1]

    return AccountRisk(
        _parse_iso_datetime(newest["snapshot_time"]), float(newest["raw_score"]), int(newest["rules_fired"]),
        source="day_close",
    )


def resolve_payee_risk_account_model(value: str) -> str:
    """
    WHAT: Validates and resolves the account-model switch for payee risk scoring.

    WHY: Level 19 A-075 allows only Run A to be served; Run B was not exported into Triton
    and payment v2 was trained on Run A scores. A request for 'run_b' must raise ValueError
    ("Run B is not served").

    Args:
        value: Model identifier string from config or caller.

    Returns:
        The string "run_a".

    Raises:
        ValueError: If value is 'run_b' or any unrecognized model name.
    """
    if not isinstance(value, str):
        raise ValueError(f"payee_risk_account_model must be a string, got {type(value).__name__}")
    normalized = value.strip().lower()
    if normalized == "run_a":
        return "run_a"
    if normalized == "run_b":
        raise ValueError("Run B is not served")
    raise ValueError(f"Unknown payee_risk_account_model: {value!r}; only 'run_a' is supported")
