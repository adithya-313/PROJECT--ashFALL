# File: features/account_risk_history.py
# Purpose: All scores of one account that are still stored, oldest first, each with where it came from (Level 24u).
"""
An account's risk score is made in two ways, and each has its own store in Redis:
    day_close   once per finished day, from the whole day      features/payee_risk_store.py, keeps the newest two
    live        some seconds after something happened to it     features/live_risk_store.py, keeps the newest 20
This file only reads. It asks the two stores through their own functions, so the format of a stored score is known in
one place each.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from features.live_risk_store import read_live_risk
from features.payee_risk_store import AccountRisk, read_day_close_risk

__all__ = ["MOST_SCORES_PER_STORE", "read_risk_history"]

#: Later than any stored score, so the first question finds the newest one.
FAR_FUTURE = datetime(9999, 1, 1, tzinfo=timezone.utc)

#: The stores keep far fewer. The limit only makes sure that a broken store cannot keep a page waiting for ever.
MOST_SCORES_PER_STORE = 200

ReadBefore = Callable[[Any, str, str, str, datetime], AccountRisk | None]


def _walk_back(
    read_before: ReadBefore, redis_client: Any, run_id: str, bank_id: str, account_id: str
) -> list[AccountRisk]:
    """
    Reads a whole store with a function that can only say "the newest score before this moment". The moment of each
    answer is the next question.
    Example: before the year 9999 -> 14:00; before 14:00 -> 09:30; before 09:30 -> none. So there are two.
    """
    found: list[AccountRisk] = []
    before = FAR_FUTURE
    while len(found) < MOST_SCORES_PER_STORE:
        risk = read_before(redis_client, run_id, bank_id, account_id, before)
        if risk is None:
            break
        found.append(risk)
        before = risk.moment
    return found


def read_risk_history(redis_client: Any, run_id: str, bank_id: str, account_id: str) -> list[AccountRisk]:
    """
    Every stored score of the account, oldest first. A day-close and a live score of the same moment are both listed.
    Raises redis.RedisError when Redis does not answer: "no scores" and "cannot say" are different answers.
    """
    scores = [
        *_walk_back(read_day_close_risk, redis_client, run_id, bank_id, account_id),
        *_walk_back(read_live_risk, redis_client, run_id, bank_id, account_id),
    ]
    return sorted(scores, key=lambda score: (score.moment, score.source))
