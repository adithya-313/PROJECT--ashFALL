# File: features/live_risk_store.py
# Purpose: Keep the live scores of accounts in Redis, apart from the day-close scores (Level 23c, A-079 b, c).
"""
What this file does
    The day close leaves one score per account and day. With live account risk switched on, an account also gets a
    score every time one of its events has been taken in. This file writes those live scores and finds the right one
    again.

Why they have a key of their own
    The day-close key (features/payee_risk_store.py) holds two entries. A busy account would push its day-close scores
    out within minutes. And payment decisions read that key: their model was trained on daily scores, so live scores
    must not appear there.

How they are stored
    One Redis sorted set per account. Each member is one score as JSON, and the number it is sorted by is its moment in
    seconds. "The newest score before this moment" is then a single read.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any

from features.account_keys import get_default_settings
from features.payee_risk_store import AccountRisk, read_day_close_risk

__all__ = ["live_risk_key", "newest_live_moment", "read_live_risk", "read_newest_risk", "write_live_risk"]


def live_risk_key(run_id: str, bank_id: str, account_id: str, key_prefix: str | None = None) -> str:
    """
    The Redis key of one account's live scores. The run and the bank are part of it, so two runs or two banks never
    share a score (rule 32). Raises ValueError when one of the ids is empty.
    """
    for name, value in (("run_id", run_id), ("bank_id", bank_id), ("account_id", account_id)):
        if not value:
            raise ValueError(f"{name} must not be empty")
    prefix = get_default_settings().key_prefix if key_prefix is None else key_prefix
    return f"{prefix}:{run_id}:{bank_id}:live_account_risk:{account_id}"


def write_live_risk(
    redis_client: Any,
    run_id: str,
    bank_id: str,
    account_id: str,
    risk: AccountRisk,
    *,
    kept_scores: int,
    key_prefix: str | None = None,
) -> None:
    """
    Purpose:
        Stores one live score and forgets the oldest ones.

    Inputs:
        redis_client: Redis client connection.
        run_id, bank_id, account_id: Which account, in which run and bank.
        risk: The score with its moment, which must carry a timezone.
        kept_scores: How many scores the account keeps.

    Key logic:
        A second score of the same moment replaces the first, so scoring an account twice leaves one score. The three
        steps go to Redis as one transaction, so a reader never finds the account without its score in between.

    Side effects / errors:
        Writes one Redis key. Raises ValueError for a moment without a timezone or a score outside 0 to 1.
    """
    if risk.moment.utcoffset() is None:
        raise ValueError(f"the moment of a live score must include a timezone, got {risk.moment!r}")
    if not math.isfinite(risk.raw_score) or not 0.0 <= risk.raw_score <= 1.0:
        raise ValueError(f"raw_score must be from 0 to 1, got {risk.raw_score!r}")
    key = live_risk_key(run_id, bank_id, account_id, key_prefix)
    seconds = risk.moment.timestamp()
    member = json.dumps(
        {"moment": risk.moment.isoformat(), "raw_score": risk.raw_score, "rules_fired": risk.rules_fired}
    )
    with redis_client.pipeline(transaction=True) as steps:
        steps.zremrangebyscore(key, seconds, seconds)
        steps.zadd(key, {member: seconds})
        steps.zremrangebyrank(key, 0, -kept_scores - 1)
        steps.execute()


def _risk_from_member(member: bytes | str) -> AccountRisk:
    """Turns one stored member back into a score. A member that is not one raises, it is never passed over."""
    entry = json.loads(member)
    return AccountRisk(
        datetime.fromisoformat(entry["moment"]), float(entry["raw_score"]), int(entry["rules_fired"]), source="live"
    )


def newest_live_moment(
    redis_client: Any, run_id: str, bank_id: str, account_id: str, key_prefix: str | None = None
) -> datetime | None:
    """The moment of the account's newest live score, or None when it has none yet."""
    members = redis_client.zrevrange(live_risk_key(run_id, bank_id, account_id, key_prefix), 0, 0)
    return _risk_from_member(members[0]).moment if members else None


def read_live_risk(
    redis_client: Any,
    run_id: str,
    bank_id: str,
    account_id: str,
    before: datetime,
    key_prefix: str | None = None,
) -> AccountRisk | None:
    """
    Finds the newest live score strictly before a moment (rule 14), or None. "(" tells Redis to leave out a score of
    exactly that moment: it may already contain the complaint that is being judged.
    """
    key = live_risk_key(run_id, bank_id, account_id, key_prefix)
    members = redis_client.zrevrangebyscore(key, f"({before.timestamp()!r}", "-inf", start=0, num=1)
    return _risk_from_member(members[0]) if members else None


def read_newest_risk(
    redis_client: Any,
    run_id: str,
    bank_id: str,
    account_id: str,
    before: datetime,
    *,
    live_scores: bool,
    key_prefix: str | None = None,
) -> AccountRisk | None:
    """
    Purpose:
        Finds the newest score of an account strictly before a moment, live or day-close. Only liens and cases use
        this; payment decisions read the day-close scores alone (A-079 c).

    Inputs:
        before: The moment of the complaint, in event time.
        live_scores: The switch. False reads the day-close score only and does not touch the live key.

    Returns:
        The newer of the two, with its source. For the same moment both hold the same score, and the day-close one is
        returned. None when there is neither.
    """
    day_close = read_day_close_risk(redis_client, run_id, bank_id, account_id, before, key_prefix)
    if not live_scores:
        return day_close
    live = read_live_risk(redis_client, run_id, bank_id, account_id, before, key_prefix)
    if live is None or (day_close is not None and day_close.moment >= live.moment):
        return day_close
    return live
