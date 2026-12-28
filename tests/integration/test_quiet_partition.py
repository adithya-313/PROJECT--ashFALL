# File: tests/integration/test_quiet_partition.py
# Purpose: Level 24a: the last payment before a silence is seen, and its account is scored, with no further message.
"""Real Postgres and a real Kafka broker. Redis is fakeredis, because the watermarks of a live plant are shared keys."""

import asyncio
import uuid
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from typing import Any

import fakeredis
import pytest
from aiokafka import AIOKafkaProducer

from api.services.outbox_relay import relay_one_batch
from api.v1.bank_service import record_transaction
from api.v1.models import TransactionSideRequest
from core.config import config
from features.account_keys import get_default_settings
from features.account_stream import run_payment_updater
from features.idle_partitions import read_check_time
from features.ingest_watermark import POLLER_SOURCES, get_payment_watermark, record_poller_watermark
from features.live_account_risk import BankProgress, rescore_changed_accounts
from features.live_risk_store import read_live_risk
from tests.integration.test_live_score_equals_day_close import WholeRowScorer

pytestmark = [pytest.mark.anyio, pytest.mark.needs_stack]

RUN = "66db9aa439b092ee"
BANK = "bank_0"
SETTINGS = get_default_settings()


async def pay(connection: Any, now: datetime) -> None:
    """One credit to the account "quiet", stored the way the API stores it: transaction and outbox together."""
    request = TransactionSideRequest(
        payment_id=f"{RUN}-{uuid.uuid4().hex}", side="credit", account_id="quiet", counterparty_bank_id="bank_1",
        sender_bank_id="bank_1", receiver_bank_id=BANK, amount_paise=5_000, event_time=now, status="success",
        payee_type="person", channel="upi_app", balance_after_paise=5_000,
    )
    async with connection.transaction():
        await record_transaction(connection, BANK, request)


async def wait_for_watermark(client: Any, moment: datetime, seconds: float) -> bool:
    """True once every known partition's watermark has passed the moment, False when the time is up."""
    deadline = asyncio.get_running_loop().time() + seconds
    while asyncio.get_running_loop().time() < deadline:
        partitions = client.smembers("acctwm:payments:partitions")
        marks = [get_payment_watermark(client, int(partition)) for partition in partitions]
        if marks and all(mark is not None and mark >= moment for mark in marks):
            return True
        await asyncio.sleep(0.2)
    return False


@pytest.mark.parametrize("idle_rule", [True, False])
async def test_one_payment_and_then_silence(isolated_schema: Any, idle_rule: bool) -> None:
    connection, _ = isolated_schema
    client = fakeredis.FakeRedis()
    topic = f"test.quiet.{uuid.uuid4().hex[:12]}"
    producer = AIOKafkaProducer(bootstrap_servers=config.kafka_bootstrap_servers, acks="all")
    await producer.start()
    now = await connection.fetchval("SELECT now()")
    await pay(connection, now)
    stored_at = await connection.fetchval("SELECT max(created_at) FROM transactions")
    result = await relay_one_batch(connection, producer, 10, topic)
    assert result.published == 1 and result.error is None

    updater = asyncio.create_task(
        run_payment_updater(
            client, settings=SETTINGS, group_id=topic, topic=topic,
            idle_rule_connection=connection if idle_rule else None, idle_rule_pause_seconds=0.2,
        )
    )
    try:
        # The grace period plus time for the consumer to join its group.
        passed = await wait_for_watermark(client, stored_at, SETTINGS.commit_grace + (25 if idle_rule else 5))
    finally:
        updater.cancel()
        with suppress(asyncio.CancelledError):
            await updater
        await producer.stop()
    assert passed is idle_rule, "without the rule the payment stays invisible: that is the behaviour before Level 24"
    if not idle_rule:
        return

    for source in POLLER_SOURCES:
        record_poller_watermark(client, BANK, source, datetime.now(timezone.utc))
    scored = await rescore_changed_accounts(
        connection, client, run_id=RUN, progress=BankProgress(BANK), scorer=WholeRowScorer(), settings=SETTINGS,
        kept_scores=5,
    )
    assert scored == 1
    assert read_live_risk(client, RUN, BANK, "quiet", now + timedelta(days=1)) is not None


async def test_the_outbox_check_sees_only_payments_that_can_still_reach_kafka(isolated_schema: Any) -> None:
    """The real query: a waiting payment counts; one that was sent, or that the relay gave up on, does not."""
    connection, _ = isolated_schema
    assert (await read_check_time(connection))[1] is None

    await pay(connection, await connection.fetchval("SELECT now()"))
    clock, oldest_unsent = await read_check_time(connection)
    assert oldest_unsent == await connection.fetchval("SELECT created_at FROM outbox") <= clock

    for column in ("processed_at", "dead_lettered_at"):
        await connection.execute(f"UPDATE outbox SET {column} = now()")
        assert (await read_check_time(connection))[1] is None, column
        await connection.execute(f"UPDATE outbox SET {column} = NULL")
