# File: api/v1/console_account_risk.py
# Purpose: The risk of an ACCOUNT over time, for the account page (Level 24u).
"""
Two different risks can be read on the account page, and mixing them up would be a serious mistake:
    payment risk   how likely ONE payment is a fraud. Made for every decision, stored with it.
    account risk   how likely the ACCOUNT belongs to a money mule. Made after a day and, with live account risk on,
                   some seconds after something happened to the account.
This file answers the second one, from the scores that are still stored (features/account_risk_history.py). Nothing is
scored here.
"""

from __future__ import annotations

import asyncio
from typing import Any

import asyncpg
import redis
from fastapi import Request

from api.v1.console_models import AccountRiskHistory, AccountRiskPoint
from api.v1.console_service import to_ist_iso
from core.config import config
from core.logging import get_logger
from features.account_keys import extract_run_id
from features.account_risk_history import read_risk_history

__all__ = ["find_account_run", "read_account_risk"]

logger = get_logger(__name__)


async def find_account_run(connection: asyncpg.Connection, bank_id: str, account_id: str) -> str | None:
    """
    The run that the account's newest payment belongs to, or None. A score is stored under its run, because the same
    account id can appear in two simulated worlds, and those are two different people.
    """
    payment_id = await connection.fetchval(
        """
        SELECT payment_id FROM (
            SELECT payment_id, event_time FROM transactions WHERE bank_id = $1 AND account_id = $2
            UNION ALL
            SELECT payment_id, (request->>'event_time')::timestamptz FROM bank_decision_requests
            WHERE bank_id = $1 AND request->>'sender_account_id' = $2
        ) payments
        WHERE payment_id IS NOT NULL
        ORDER BY event_time DESC, payment_id DESC
        LIMIT 1
        """,
        bank_id,
        account_id,
    )
    if payment_id is None:
        return None
    try:
        return extract_run_id(payment_id)
    except ValueError:
        return None  # An id without a run. No score can be stored for it.


async def read_account_risk(request: Request, run_id: str | None, bank_id: str, account_id: str) -> AccountRiskHistory:
    """
    The stored scores of the account, oldest first.

    state is "none" when nothing was ever stored, and "unavailable" when Redis did not answer. The page must tell the
    two apart: "no score" is a fact about the account, the other one is not.
    """
    if run_id is None:
        return AccountRiskHistory(state="none", points=[])
    client: Any = getattr(request.app.state, "redis_client", None)
    if client is None:
        # The console alone starts without one. from_url opens no connection yet; api/main.py closes it at the end.
        client = request.app.state.redis_client = redis.Redis.from_url(config.redis_url)
    try:
        # Redis is read with a blocking client, so it gets its own thread and the other requests go on.
        scores = await asyncio.to_thread(read_risk_history, client, run_id, bank_id, account_id)
    except redis.RedisError as error:
        logger.warning("account risk could not be read", account_id=account_id, error_type=type(error).__name__)
        return AccountRiskHistory(state="unavailable", points=[])
    return AccountRiskHistory(
        state="scored" if scores else "none",
        points=[
            AccountRiskPoint(
                moment=to_ist_iso(score.moment), source=score.source, raw_score=score.raw_score,
                rules_fired=score.rules_fired,
            )
            for score in scores
        ],
    )
