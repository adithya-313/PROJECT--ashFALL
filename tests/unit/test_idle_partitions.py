# File: tests/unit/test_idle_partitions.py
# Purpose: Level 24a: a quiet partition's watermark moves on, and never past a payment that has not been read (16-5).
"""
The world in these tests: payments are stored in the outbox, the relay carries them to Kafka, the consumer applies
them. The one rule that must always hold: when the watermark says "read up to T", every payment stored at or before T
has been applied, apart from those inside a bank transaction that is still open (the grace period covers them).
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import fakeredis
import pytest
from aiokafka import TopicPartition
from aiokafka.errors import IllegalStateError
from hypothesis import given
from hypothesis import strategies as st

from features.idle_partitions import advance_idle_partitions, watermark_for_idle_partition
from features.ingest_watermark import WATERMARK_REJECTED_MOVES_TOTAL, get_payment_watermark, record_payment_watermark

pytestmark = pytest.mark.anyio

NOON = datetime(2026, 9, 5, 12, 0, tzinfo=timezone.utc)
GRACE = 5
SECOND = timedelta(seconds=1)
PARTITION = TopicPartition("upi.payments", 0)


@pytest.mark.parametrize(
    ("oldest_unsent", "applied", "end", "expected"),
    [
        (None, 7, 7, NOON - 5 * SECOND),
        (None, 0, 0, NOON - 5 * SECOND),  # a partition that never had a message
        (None, 6, 7, None),
        (NOON - 20 * SECOND, 7, 7, None),
        (NOON - 5 * SECOND, 7, 7, None),  # exactly at the new watermark: it would be called read
        (NOON - 4 * SECOND, 7, 7, NOON - 5 * SECOND),
    ],
)
def test_the_watermark_moves_only_when_nothing_older_waits(
    oldest_unsent: datetime | None, applied: int, end: int, expected: datetime | None
) -> None:
    assert watermark_for_idle_partition(NOON, oldest_unsent, applied, end, GRACE) == expected


@dataclass
class Payment:
    stored_at: datetime
    in_kafka: bool = False
    applied: bool = False


@dataclass
class Plant:
    """Outbox, partition and consumer in one, with the time under the test's control."""

    now: datetime = NOON
    payments: list[Payment] = field(default_factory=list)
    before_end_offsets: Any = None
    before_position: Any = None
    after_first_read: Any = None

    def _one_read_done(self) -> None:
        """Runs after_first_read once, whichever of the two places the check looked at first."""
        action, self.after_first_read = self.after_first_read, None
        if action:
            action()

    # The Postgres side.
    async def fetchrow(self, _query: str) -> dict[str, Any]:
        unsent = [payment.stored_at for payment in self.payments if not payment.in_kafka]
        answer = {"clock": self.now, "oldest_unsent": min(unsent, default=None)}
        self._one_read_done()
        return answer

    # The Kafka side.
    def assignment(self) -> set[TopicPartition]:
        return {PARTITION}

    async def end_offsets(self, _partitions: Any) -> dict[TopicPartition, int]:
        if self.before_end_offsets:
            self.before_end_offsets()
        answer = {PARTITION: sum(payment.in_kafka for payment in self.payments)}
        self._one_read_done()
        return answer

    async def position(self, _partition: TopicPartition) -> int:
        if self.before_position:
            self.before_position()
        return sum(payment.applied for payment in self.payments)

    # What happens in the world.
    def store(self) -> None:
        self.payments.append(Payment(self.now))

    def relay(self) -> None:
        for payment in self.payments:
            payment.in_kafka = True

    def apply_one(self) -> None:
        waiting = [payment for payment in self.payments if payment.in_kafka and not payment.applied]
        if waiting:
            waiting[0].applied = True

    def wait(self) -> None:
        self.now += 4 * SECOND


async def check(plant: Plant, client: Any) -> datetime | None:
    """Runs one idle check and proves the rule that must always hold."""
    await advance_idle_partitions(plant, client, plant, GRACE)
    watermark = get_payment_watermark(client, 0)
    if watermark is not None:
        missed = [p for p in plant.payments if p.stored_at <= watermark and not p.applied]
        assert not missed, f"the watermark {watermark} passed an unread payment"
    return watermark


async def test_a_payment_stored_and_sent_during_the_check_is_never_passed() -> None:
    """The hard moment: the check has begun, then a payment is stored and reaches Kafka before the write."""
    for moment in ("before_end_offsets", "before_position"):
        plant, client = Plant(), fakeredis.FakeRedis()

        def pay_now(plant: Plant = plant) -> None:
            plant.store()
            plant.relay()

        setattr(plant, moment, pay_now)
        await check(plant, client)


async def test_a_payment_that_leaves_the_outbox_during_the_check_is_never_passed() -> None:
    """An old payment waits in the outbox and is relayed between the two reads. Reading Kafka first would miss it."""
    plant, client = Plant(), fakeredis.FakeRedis()
    plant.store()
    plant.now += 60 * SECOND
    plant.after_first_read = plant.relay
    assert await check(plant, client) is None


@given(st.lists(st.sampled_from(["store", "relay", "apply_one", "wait", "check"]), max_size=40))
def test_no_order_of_events_lets_the_watermark_pass_an_unread_payment(events: list[str]) -> None:
    """Many random histories: payments, relay, consumer, time and checks in any order."""
    import asyncio

    async def play() -> None:
        plant, client = Plant(), fakeredis.FakeRedis()
        for event in events:
            if event == "check":
                await check(plant, client)
            else:
                getattr(plant, event)()

    asyncio.run(play())


async def test_a_partition_that_was_taken_away_is_left_alone() -> None:
    plant, client = Plant(), fakeredis.FakeRedis()

    def taken_away() -> None:
        raise IllegalStateError("not assigned")

    plant.before_position = taken_away
    assert await advance_idle_partitions(plant, client, plant, GRACE) == 0
    assert get_payment_watermark(client, 0) is None


def test_a_message_behind_the_idle_watermark_is_normal_only_with_the_idle_rule() -> None:
    client = fakeredis.FakeRedis()
    refused = WATERMARK_REJECTED_MOVES_TOTAL.labels(source="payments")
    record_payment_watermark(client, 0, NOON)
    before = refused._value.get()

    assert record_payment_watermark(client, 0, NOON - SECOND, already_passed_is_normal=True) is False
    assert refused._value.get() == before
    assert record_payment_watermark(client, 0, NOON - SECOND) is False
    assert refused._value.get() == before + 1
    assert get_payment_watermark(client, 0) == NOON
