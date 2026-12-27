# File: decisions/case_reason_worker.py
# Purpose: A process of its own that stores the reasons of every new case, again and again, until it is stopped.
"""
What this file does
    Asks for every bank whether cases without reasons are waiting, and has decisions/case_reasons.py explain them. The
    list of open work is the database itself, so a restart simply goes on.

Why it is a process of its own
    Explaining needs the model in memory and processor time. The API answers payments and has no time to spare. When
    this process is off, everything else works as before; new cases just have no reasons yet.

Start it with
    python -m decisions.case_reason_worker
It needs DATABASE_URL, REDIS_URL, the model file of config/case_reasons.yaml and the account calibrator.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any

import asyncpg
import redis
import structlog

from api.v1.bank_scope import load_known_banks
from core.config import config
from decisions.account_calibration import load_account_calibrator
from decisions.case_reasons import AccountExplainer, explain_waiting_cases, load_case_reasons_config, load_explainer
from decisions.trace_store import CONNECTION_ERRORS, bank_session
from decisions.trace_worker import ACCOUNT_CALIBRATOR_PATH, ACCOUNT_CARD_PATH

__all__ = ["explain_all_banks", "main"]

logger = structlog.get_logger(__name__)

#: Lost connections to Postgres or Redis. They are normal while a service restarts.
LOST_CONNECTION: tuple[type[Exception], ...] = CONNECTION_ERRORS + (redis.ConnectionError, redis.TimeoutError)


async def explain_all_banks(
    pool: asyncpg.Pool, redis_client: Any, banks: Sequence[str], explainer: AccountExplainer
) -> int:
    """
    One round: explains the waiting cases of every bank until none is left, and returns how many it were.

    A lost connection is normal and is tried again in the next round. Any other error is logged with its stack. Both
    end the round of this one bank only, so a problem at one bank never stops the others.
    """
    explained = 0
    for bank_id in banks:
        try:
            while True:
                async with bank_session(pool, bank_id)() as connection:
                    stored = await explain_waiting_cases(connection, redis_client, bank_id, explainer)
                explained += stored
                if stored == 0:
                    break
        except LOST_CONNECTION as error:
            logger.warning("case_reasons_connection_lost", bank_id=bank_id, error=str(error))
        except Exception:
            logger.exception("case_reasons_round_failed", bank_id=bank_id)
    return explained


async def main() -> None:
    """Loads the model, then works until the process is stopped. A missing or wrong model file ends it at once."""
    settings = load_case_reasons_config()
    card = json.loads(ACCOUNT_CARD_PATH.read_text(encoding="utf-8"))
    calibrator = load_account_calibrator(ACCOUNT_CALIBRATOR_PATH, card["data"]["calibration"]["calibrator"]["sha256"])
    explainer = load_explainer(settings, calibrator)
    redis_client = redis.Redis.from_url(config.redis_url)
    async with asyncpg.create_pool(config.database_url, min_size=1, max_size=2) as pool:
        logger.info("case_reasons_started", model_sha256=settings.model_sha256)
        while True:
            explained = await explain_all_banks(pool, redis_client, load_known_banks(), explainer)
            if explained:
                logger.info("case_reasons_stored", cases=explained)
            await asyncio.sleep(settings.pause_seconds)


if __name__ == "__main__":
    asyncio.run(main())
