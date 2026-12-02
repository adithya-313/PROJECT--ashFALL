# File: features/bank_pipeline.py
# Purpose: Level 19d live bank feature pipeline loop that closes finished IST days (A-075 d).
"""
WHAT:
    Drives the live bank feature pipeline: on a short poll interval it asks which IST days have finished
    for each bank, closes them through the same day-close step replay uses, and remembers how far each
    bank has been closed.

WHY:
    A-075 (d): in live mode a loop run by the live driver, never by the API, watches the world clock and
    closes each day as soon as it is complete, so a payment decision always has yesterday's payee risk.
    The poll interval is the configured live_pipeline_poll_interval_seconds: short enough that the
    payee-risk store is never stale for long, long enough that the loop does not busy-wait.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from features.account_keys import AccountFeaturesSettings, get_default_settings
from features.account_summaries import IST
from features.day_close import PayeeRiskScorer, close_bank_day

logger = logging.getLogger(__name__)

__all__ = [
    "days_to_close",
    "run_bank_feature_pipeline",
]


def _utc_now() -> datetime:
    """Returns the current wall-clock time as an aware UTC datetime."""
    return datetime.now(timezone.utc)


def _require_aware(moment: datetime, name: str) -> datetime:
    """
    WHAT: Returns the moment in IST, refusing a naive datetime.

    WHY: A naive timestamp would silently be read as local time, and the day boundaries would then be
    off by hours; refusing it is the only safe answer.
    """
    if moment.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware, got {moment!r}")
    return moment.astimezone(IST)


def days_to_close(
    clock_now: datetime,
    last_closed: datetime,
    allowed_lateness_seconds: int,
) -> list[datetime]:
    """
    WHAT: Lists the IST day boundaries that are finished and not yet closed, oldest first.

    WHY: A day may only be closed once its last events have had allowed_lateness_seconds to arrive, so
    the newest boundary considered is clock_now minus that lateness. Boundaries already closed are
    excluded, which makes calling this on every poll return only new work.

    Args:
        clock_now: Current world time (timezone-aware).
        last_closed: The last boundary already closed for this bank (timezone-aware).
        allowed_lateness_seconds: Seconds a day's events may still be arriving after midnight.

    Returns:
        The IST midnights b with last_closed < b <= clock_now - allowed_lateness_seconds, ascending.

    Raises:
        ValueError: If either datetime is naive or the lateness is negative.

    Example:
        days_to_close(now, last_closed=day1_midnight, allowed_lateness_seconds=120)
    """
    if allowed_lateness_seconds < 0:
        raise ValueError(
            f"allowed_lateness_seconds must be non-negative, got {allowed_lateness_seconds}"
        )
    ready_at = _require_aware(clock_now, "clock_now") - timedelta(
        seconds=allowed_lateness_seconds
    )
    closed = _require_aware(last_closed, "last_closed")

    boundary = datetime(closed.year, closed.month, closed.day, tzinfo=IST) + timedelta(days=1)
    due: list[datetime] = []
    while boundary <= ready_at:
        due.append(boundary)
        boundary += timedelta(days=1)
    return due


async def run_bank_feature_pipeline(
    pg: Any,
    redis_client: Any,
    *,
    run_id: str,
    banks: list[str],
    scorer: PayeeRiskScorer,
    closed_through: dict[str, datetime],
    settings: AccountFeaturesSettings | None = None,
    rules_config: Any = None,
    clock: Callable[[], datetime] = _utc_now,
    stop_event: Any = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    consumed_through: Callable[[str], datetime | None] | None = None,
    run_scoped_watermarks: bool = True,
) -> None:
    """
    WHAT: Runs the live feature pipeline until the stop event is set.

    Each tick reads the clock once, closes every day that is due for every bank, then sleeps for
    live_pipeline_poll_interval_seconds. A day is only remembered as closed when this call actually
    closed it; if another worker held the day's lock, the boundary is retried on the next tick.

    WHY: A-075 (d): the live driver, never the API, advances payee risk. Polling the clock, rather than
    waiting on a fixed schedule, keeps the store exactly one finished day behind the world and gives a
    bounded staleness of at most the poll interval plus the day's own processing time.

    Args:
        pg: PostgreSQL connection for the run.
        redis_client: Redis client holding account state and payee-risk keys.
        run_id: Run identifier.
        banks: Banks this pipeline serves.
        scorer: Account-model scorer passed to the day-close step.
        closed_through: Last closed boundary per bank; updated in place as days close.
        settings: Account feature settings; defaults to the repository configuration.
        rules_config: Serving rules for the rules-fired count; defaults to the frozen serving rules.
        clock: Time source, used once per tick.
        stop_event: Optional event with is_set(); the loop ends once it is set.
        sleep: Awaitable sleep used between ticks.
        consumed_through: For a live plant, returns the moment up to which a bank's data has been consumed
            (its ingestion watermark), or None before there is one. A day then closes only when this moment,
            not just the clock, has passed the day end plus the allowed lateness.
        run_scoped_watermarks: Passed to close_bank_day; False for a live plant.

    Raises:
        ValueError: If a bank has no starting boundary in closed_through.
    """
    acct_settings = get_default_settings() if settings is None else settings
    missing = sorted(bank for bank in banks if bank not in closed_through)
    if missing:
        raise ValueError(
            f"closed_through has no starting boundary for banks {missing}; "
            "the live driver must say where each bank's closing starts"
        )

    logger.info(
        "live bank feature pipeline started for run %s banks %s, poll interval %ss",
        run_id,
        banks,
        acct_settings.live_pipeline_poll_interval_seconds,
    )
    while stop_event is None or not stop_event.is_set():
        now = clock()
        for bank_id in banks:
            ready_now = now
            if consumed_through is not None:
                consumed = consumed_through(bank_id)
                if consumed is None:
                    # Nothing has been consumed yet, so no day can be complete.
                    continue
                ready_now = min(now, consumed)
            for boundary in days_to_close(
                ready_now, closed_through[bank_id], acct_settings.allowed_lateness_seconds
            ):
                result = await close_bank_day(
                    pg,
                    redis_client,
                    run_id=run_id,
                    bank_id=bank_id,
                    boundary=boundary,
                    scorer=scorer,
                    settings=acct_settings,
                    rules_config=rules_config,
                    run_scoped_watermarks=run_scoped_watermarks,
                )
                if result.lock_acquired:
                    closed_through[bank_id] = boundary
                else:
                    logger.info(
                        "live pipeline left run %s bank %s day %s to the worker holding its lock",
                        run_id,
                        bank_id,
                        boundary.isoformat(),
                    )
        await sleep(acct_settings.live_pipeline_poll_interval_seconds)
