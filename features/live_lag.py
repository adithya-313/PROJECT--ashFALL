# File: features/live_lag.py
# Purpose: Measures how far the live pipeline is behind the world (Level 24a).
"""
The live pipeline takes in events and scores accounts. When it falls behind, decisions and liens are made on older
facts and nothing looks broken. These four numbers show it:

    ashfall_poller_rows_waiting        rows in a bank's table that its poller has not read yet
    ashfall_watermark_age_seconds      how old the facts are that a decision of this bank may use
    ashfall_accounts_awaiting_score    accounts with a new event and no new live score yet
    ashfall_live_score_delay_seconds   from an event's arrival at the bank to the score that includes it

The pipeline serves them on LIVE_PIPELINE_METRICS_PORT (core/config.py); Prometheus fetches them from there
(infra/docker/prometheus.yml).
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from datetime import datetime
from typing import Any

from prometheus_client import Gauge, Histogram

from features.ingest_watermark import get_bank_watermark
from features.live_account_risk import BankProgress, find_changed_accounts

__all__ = ["POLLER_TABLES", "PollerPositions", "measure_lag_once", "measure_lag_until_stopped", "note_score_delays"]

logger = logging.getLogger(__name__)

#: (bank, source) -> the highest row id its poller has applied. The pollers write it, this file reads it.
PollerPositions = dict[tuple[str, str], int]

#: The table behind each of the four pollers. The names of the sources are those of the watermarks.
POLLER_TABLES = {
    "events": "bank_account_events",
    "withdrawals": "bank_withdrawals",
    "feedback": "bank_feedback",
    "complaints": "bank_complaints",
}

ROWS_WAITING = Gauge(
    "ashfall_poller_rows_waiting", "Rows of a bank's table that its poller has not read yet", ["bank", "source"]
)
WATERMARK_AGE = Gauge(
    "ashfall_watermark_age_seconds",
    "How long ago the moment was up to which all facts of the bank are read; NaN before there is one",
    ["bank"],
)
ACCOUNTS_AWAITING_SCORE = Gauge(
    "ashfall_accounts_awaiting_score", "Accounts with a new event that no live score includes yet", ["bank"]
)
LIVE_SCORE_DELAY = Histogram(
    "ashfall_live_score_delay_seconds",
    "Time from an event's arrival to the live score that includes it",
    ["bank"],
    # The upper edges of the counting groups, in seconds. The grace period alone is 5, so finer steps start there.
    buckets=(5, 6, 7, 8, 10, 12, 15, 20, 30, 60, 120, 300, 900),
)


def note_score_delays(bank_id: str, scored_at: datetime, arrivals: Iterable[datetime]) -> None:
    """
    Adds one measurement per scored account.
    Example: an event arrived at 12:00:00 and the score was stored at 12:00:07 -> 7 seconds.
    Both times come from the database's clock, so two computers with different clocks cannot distort the result.
    """
    for arrival in arrivals:
        LIVE_SCORE_DELAY.labels(bank=bank_id).observe((scored_at - arrival).total_seconds())


async def measure_lag_once(
    connection: Any,
    redis_client: Any,
    *,
    run_id: str,
    banks: list[str],
    positions: PollerPositions,
    scoring_progress: dict[str, BankProgress] | None,
) -> None:
    """
    Reads the first three numbers for every bank and puts them into the metrics.

    In:
        positions: How far each poller has read. A poller that has not finished a pass yet counts from row 0.
        scoring_progress: How far each bank has been scored, or None when live scoring is off. Then nobody waits for a
            score and that number is not written at all, because a 0 would look like "all scored".
    Changes: metrics only. Database and Redis errors are passed on.
    """
    now: datetime = await connection.fetchval("SELECT now()")
    for bank_id in banks:
        for source, table in POLLER_TABLES.items():
            waiting = await connection.fetchval(
                f"SELECT count(*) FROM {table} WHERE bank_id = $1 AND id > $2",
                bank_id,
                positions.get((bank_id, source), 0),
            )
            ROWS_WAITING.labels(bank=bank_id, source=source).set(waiting)

        watermark = get_bank_watermark(redis_client, bank_id)
        # NaN ("not a number") is how a metric says "there is no value". 0 would claim the facts are fresh.
        age = float("nan") if watermark is None else (now - watermark).total_seconds()
        WATERMARK_AGE.labels(bank=bank_id).set(age)

        if scoring_progress is not None:
            # The same search the scoring job makes, but up to this very moment and not only up to the watermark.
            changed = await find_changed_accounts(connection, run_id, scoring_progress[bank_id], now)
            ACCOUNTS_AWAITING_SCORE.labels(bank=bank_id).set(len(changed))


async def measure_lag_until_stopped(
    measure: Callable[[], Awaitable[None]],
    pause_seconds: float,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Measures again and again until it is cancelled. An error stops the pipeline, like in its other jobs."""
    while True:
        await measure()
        await sleep(pause_seconds)
