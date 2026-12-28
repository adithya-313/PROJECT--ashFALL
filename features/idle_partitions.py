# File: features/idle_partitions.py
# Purpose: Lets time move on while a Kafka partition is quiet (Level 24a, issue 16-5).
"""
The problem
    Payments reach us through a Kafka topic that is split into partitions (separate queues). Each partition has a
    watermark: "every payment that arrived up to this moment has been read". A payment only counts once the watermark
    has passed it. Until now only the NEXT payment moved the watermark. On a quiet partition the last payment therefore
    stayed invisible, and its account got no live score, until somebody else paid.

The rule
    A payment travels:   bank -> table `outbox` in Postgres -> relay -> Kafka partition -> this consumer
    The watermark may move to "check time minus the grace period" only when both places before us are empty:
    1. No payment that old waits in the outbox. Kafka cannot know about those.
    2. The consumer has applied every message that is in the partition.

Why the order matters
    The outbox is read first and the end of the partition second. A payment that leaves the outbox in between is then
    already in the partition when we look there. The other way round it could slip through both checks.
    A payment that is stored after the check time is newer than the new watermark, so nothing false is said about it.

What it is not
    It is not a timeout. "Nothing came for a while" proves nothing, and is never used.

Switch: IDLE_PARTITION_ADVANCE_ENABLED (core/config.py), off by default. Replays have their own rule in
replay/runner.py. Where it runs: run_payment_updater in features/account_stream.py. Read that file next.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

from aiokafka.errors import IllegalStateError

from features.ingest_watermark import record_payment_watermark

__all__ = ["advance_idle_partitions", "read_check_time", "watermark_for_idle_partition"]

logger = logging.getLogger(__name__)


def watermark_for_idle_partition(
    check_time: datetime,
    oldest_unsent: datetime | None,
    applied_offset: int,
    end_offset: int,
    commit_grace_seconds: int,
) -> datetime | None:
    """
    Decides how far the watermark of one partition may move without a new message.

    In:
        check_time: The database's clock, read before anything else.
        oldest_unsent: When the oldest payment still in the outbox was stored, or None when the outbox is empty.
        applied_offset: The number of the next message this consumer will apply.
        end_offset: The number the partition's next message will get. Equal numbers mean that nothing is waiting.
        commit_grace_seconds: How long a bank's database transaction may take before others can see its rows.
    Out: the new watermark, or None when it has to stay where it is.

    Example with a grace period of 5 seconds and a check at 12:00:30:
        applied 7, end 7, outbox empty               -> 12:00:25
        applied 6, end 7                             -> None, one message is waiting
        applied 7, end 7, outbox holds one of 12:00:10 -> None, that payment has not reached Kafka yet
        applied 7, end 7, outbox holds one of 12:00:28 -> 12:00:25, that payment is newer than the watermark

    To change the grace period: commit_grace in config/account_features.yaml. The table pollers use the same number.
    """
    if applied_offset < end_offset:
        return None
    new_watermark = check_time - timedelta(seconds=commit_grace_seconds)
    if oldest_unsent is not None and oldest_unsent <= new_watermark:
        return None
    return new_watermark


async def read_check_time(connection: Any) -> tuple[datetime, datetime | None]:
    """
    Reads the database's clock and the oldest payment that has not reached Kafka yet.

    In: a connection that may read every bank's outbox rows.
    Out: (clock, when the oldest unsent payment was stored or None).

    Both come from one statement, so they belong to the same moment. Only messages of schema version 2 are payments for
    this topic. A message the relay gave up on (dead_lettered_at) will never come; waiting for it would stop time for
    good, and the relay reports it in a metric of its own.
    """
    row = await connection.fetchrow(
        """
        SELECT statement_timestamp() AS clock, min(created_at) AS oldest_unsent
        FROM outbox
        WHERE processed_at IS NULL AND dead_lettered_at IS NULL AND payload ->> 'schema_version' = '2'
        """
    )
    return row["clock"], row["oldest_unsent"]


async def advance_idle_partitions(
    consumer: Any, redis_client: Any, connection: Any, commit_grace_seconds: int
) -> int:
    """
    Moves the watermark of every partition that has nothing waiting. Called between two reads of the consumer, so
    every message the consumer has handed out has also been applied to Redis.

    In: the Kafka consumer, Redis, a Postgres connection, and the grace period.
    Out: how many partitions were moved.
    Changes: one Redis key per moved partition. A watermark never moves backwards (ingest_watermark.py).
    Can fail: Postgres, Redis and Kafka errors are passed on and stop the pipeline, like those of its other jobs.
    """
    # First the outbox, then Kafka: see "Why the order matters" at the top of this file.
    check_time, oldest_unsent = await read_check_time(connection)
    partitions = sorted(consumer.assignment())
    if not partitions:
        return 0
    end_offsets = await consumer.end_offsets(partitions)

    moved = 0
    for partition in partitions:
        try:
            applied_offset = await consumer.position(partition)
        except IllegalStateError:
            # Kafka gave the partition to another consumer meanwhile. Its watermark is no longer ours to move.
            logger.info("partition %s was taken away during the idle check, skipped", partition.partition)
            continue
        new_watermark = watermark_for_idle_partition(
            check_time, oldest_unsent, applied_offset, end_offsets[partition], commit_grace_seconds
        )
        if new_watermark is None:
            continue
        record_payment_watermark(redis_client, partition.partition, new_watermark, already_passed_is_normal=True)
        moved += 1
    return moved
