# File: features/feature_partitions.py
# Purpose: Creates the daily parts of the table feature_log before they are needed (Level 24a).
"""
The table feature_log is split by day: each day's rows live in a table of their own, a partition. That keeps the big
table fast and makes an old day cheap to remove. But Postgres refuses a row whose day has no partition.

A bank's request runs with a role that may write rows and may not create tables. So the first decision of a day
without a partition ended in an error 500. This job creates the days ahead of time, with the database owner's rights.

Which days: from the first day the pipeline serves up to `days_ahead` days after today. The first day matters because
a simulated world can start in the past.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import date, timedelta
from typing import Any

__all__ = ["create_missing_partitions", "keep_partitions_ahead"]

logger = logging.getLogger(__name__)


async def _existing_partitions(connection: Any) -> set[str]:
    """The names of the partitions feature_log has now."""
    rows = await connection.fetch(
        "SELECT child.relname AS name FROM pg_inherits i JOIN pg_class child ON child.oid = i.inhrelid "
        "WHERE i.inhparent = 'feature_log'::regclass"
    )
    return {row["name"] for row in rows}


async def create_missing_partitions(connection: Any, first_day: date, days_ahead: int) -> list[date]:
    """
    Makes sure every day from first_day to today + days_ahead has a partition.

    In: the database owner's connection, the first day to serve, and how many days after today to prepare.
    Out: the days that were created now. A second call right after the first creates nothing and returns [].
    Raises ValueError for a negative days_ahead or a first_day beyond the last one.

    "Today" is the database's own date, in the time zone of its session, because the partitions are cut at midnight of
    that time zone (migration 0011). In our Docker that is UTC. In India a new day starts 5.5 hours earlier than in UTC,
    so days_ahead must be at least 1 to cover it. The config checks that.

    Only missing days are created. Creating a partition locks the whole table for a moment, which would hold up
    decisions if it happened for every day on every pass.
    """
    today: date = await connection.fetchval("SELECT CURRENT_DATE")
    last_day = today + timedelta(days=days_ahead)
    if days_ahead < 0 or first_day > last_day:
        raise ValueError(f"no day to prepare: first_day {first_day}, today {today}, days_ahead {days_ahead}")

    existing = await _existing_partitions(connection)
    created: list[date] = []
    day = first_day
    while day <= last_day:
        # The same name as in the SQL function of migration 0011: feature_log_20261226.
        if f"feature_log_{day:%Y%m%d}" not in existing:
            await connection.execute("SELECT create_feature_log_partition($1::date)", day)
            created.append(day)
        day += timedelta(days=1)
    return created


async def keep_partitions_ahead(
    connection: Any,
    first_day: date,
    days_ahead: int,
    pause_seconds: float,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """
    Runs create_missing_partitions again and again until it is cancelled. A database error is passed on and stops the
    pipeline: without partitions the decisions of a new day would fail, and nobody would know why.
    """
    while True:
        created = await create_missing_partitions(connection, first_day, days_ahead)
        if created:
            logger.info("created %d feature_log partitions, %s to %s", len(created), created[0], created[-1])
        await sleep(pause_seconds)
