# File: tests/integration/test_live_score_equals_day_close.py
# Purpose: Level 23c: scoring accounts live gives exactly what the day close stores for the same moment (A-079 f, g).
"""
The day close reads its features back from Postgres, live scoring takes them straight from Redis. These tests run both
on the same real Redis and Postgres and hold that the answers are equal, bit for bit.

The scorer here is not the account model. It turns every number of a row into one score, so if any single feature
differed between the two paths, the scores would differ too. The real model would hide a small difference.
"""

import hashlib
import json
import os
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
import redis

from core.config import config
from features.account_keys import namespace_pattern
from features.account_records import AccountEventRecord, PaymentSideRecord
from features.account_summaries import IST
from features.account_updater import apply_account_event, apply_payment_side
from features.day_close import close_bank_day, load_triton_account_max_batch_size, score_accounts_at
from features.ingest_watermark import record_payment_watermark, record_poller_watermark
from features.payee_risk_store import make_payee_risk_key

pytestmark = [pytest.mark.anyio, pytest.mark.needs_stack]

BANK = "bank_0"
MIDNIGHT = datetime(2026, 9, 6, 0, 0, tzinfo=IST)
MIDDAY = datetime(2026, 9, 5, 13, 37, tzinfo=IST)
#: One more account than the model takes in a batch, so the day close needs two batches.
ACCOUNTS = [f"acc_{number:04d}" for number in range(load_triton_account_max_batch_size() + 1)]
LAST_ACCOUNT = ACCOUNTS[-1]


class WholeRowScorer:
    """Gives a score that changes when any value of the row changes, and remembers the batch sizes."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    async def score(self, rows: list[list[float]]) -> list[float]:
        self.batch_sizes.append(len(rows))
        digests = [hashlib.sha256(repr(row).encode()).hexdigest() for row in rows]
        return [int(digest[:12], 16) / 16**12 for digest in digests]


@pytest.fixture
def run_id() -> str:
    return uuid.uuid4().hex[:16]


@pytest.fixture
def redis_client(run_id: str) -> Iterator[redis.Redis]:
    """The real Redis; everything this run wrote is removed afterwards."""
    raw = os.environ.get("TEST_REDIS_URL") or config.redis_url
    client = redis.Redis.from_url(raw.replace("://redis:", "://localhost:").replace("@redis:", "@localhost:"))
    yield client
    for pattern in (namespace_pattern(run_id, BANK), f"acctwm:{run_id}:*"):
        for key in client.scan_iter(match=pattern):
            client.delete(key)
    client.close()


def set_watermarks(client: redis.Redis, run_id: str, moment: datetime) -> None:
    """Says that every source of the bank was read up to this moment."""
    seconds = int(moment.timestamp())
    record_payment_watermark(client, 0, seconds, run_id=run_id)
    for source in ("events", "withdrawals", "feedback", "complaints"):
        record_poller_watermark(client, BANK, source, seconds, run_id=run_id)


async def pay(
    connection: Any, client: redis.Redis, run_id: str, account: str, side: str, paise: int, at: datetime,
    balance: int, arrives: datetime | None = None,
) -> None:
    """Stores one side of a payment the way ingestion does: a row in Postgres and the account state in Redis."""
    payment_id = f"{run_id}-{uuid.uuid4().hex[:12]}"
    arrival = at if arrives is None else arrives
    other = f"person{paise % 7}@bank_1"
    await connection.execute(
        """
        INSERT INTO transactions (
            source, account_id, amount, payment_id, bank_id, side, counterparty_vpa, counterparty_bank_id,
            amount_paise, balance_after_paise, event_time, status, created_at, arrival_time
        ) VALUES ('world', $1, $2::bigint / 100.0, $3, $4, $5, $6, 'bank_1', $2, $7, $8, 'success', $9, $9)
        """,
        account, paise, payment_id, BANK, side, other, balance, at, arrival,
    )
    apply_payment_side(
        client,
        PaymentSideRecord(
            run_id=run_id, bank_id=BANK, account_id=account, payment_id=payment_id, side=side,
            counterparty_bank_id="bank_1", counterparty_vpa=other, amount_paise=paise, status="success",
            failure_domain=None, payee_type="person", channel="upi_app",
            sender_device_fingerprint=f"device_{account}" if side == "debit" else None,
            sender_os_generation=14 if side == "debit" else None,
            event_time=at, arrival_time=arrival, balance_after_paise=balance,
        ),
    )


async def seed(connection: Any, client: redis.Redis, run_id: str, moment: datetime) -> None:
    """
    Gives every account its own history before the moment. The first one behaves like a mule: a new account, many
    credits from strangers, and the money sent on within minutes.
    """
    day = moment.astimezone(timezone.utc).date()
    await connection.execute("SELECT create_account_snapshots_partition($1::date)", day)
    for number, account in enumerate(ACCOUNTS):
        opened = moment - timedelta(days=2 + number % 40)
        apply_account_event(
            client,
            AccountEventRecord(
                run_id=run_id, bank_id=BANK, account_id=account, event_id=f"{run_id}-open{number}",
                kind="account_opened", event_time=opened,
                details={"account_type": "savings", "home_region": "KL"}, arrival_time=opened,
            ),
        )
        start = moment - timedelta(hours=1 + number % 11)
        received = 12_345 + 101 * number
        await pay(connection, client, run_id, account, "credit", received, start, 50_000 + number)
        sent = start + timedelta(minutes=9)
        await pay(connection, client, run_id, account, "debit", 1_001 + 7 * number, sent, 40_000)
    for number in range(8):
        at = moment - timedelta(minutes=50 - 6 * number)
        await pay(connection, client, run_id, ACCOUNTS[0], "credit", 5_100_000 + number, at, 5_100_000)
        sent = at + timedelta(minutes=3)
        await pay(connection, client, run_id, ACCOUNTS[0], "debit", 5_095_000, sent, 9_000)


@pytest.mark.parametrize("moment", [MIDNIGHT, MIDDAY], ids=["midnight", "midday"])
async def test_a_live_score_equals_the_day_close_score(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str, moment: datetime
) -> None:
    """Same moment and same watermark: every account gets the same score and the same number of rules."""
    connection, _ = isolated_schema
    await seed(connection, redis_client, run_id, moment)
    set_watermarks(redis_client, run_id, moment)

    # Live first, one account at a time and in another order: neither may matter.
    live = {}
    for account in reversed(ACCOUNTS):
        [scored] = await score_accounts_at(
            redis_client, run_id=run_id, bank_id=BANK, account_ids=[account], moment=moment, arrival_cutoff=moment,
            scorer=WholeRowScorer(),
        )
        live[scored.account_id] = (scored.raw_score, scored.rules_fired)

    # The live path stored nothing: no snapshot row and no score.
    assert await connection.fetchval("SELECT count(*) FROM account_snapshots WHERE run_id = $1", run_id) == 0
    assert redis_client.get(make_payee_risk_key(run_id, BANK, ACCOUNTS[0])) is None

    scorer = WholeRowScorer()
    result = await close_bank_day(
        connection, redis_client, run_id=run_id, bank_id=BANK, boundary=moment, scorer=scorer
    )
    assert result.accounts_scored == len(ACCOUNTS)
    assert scorer.batch_sizes == [len(ACCOUNTS) - 1, 1]

    stored = {}
    for account in ACCOUNTS:
        raw = redis_client.get(make_payee_risk_key(run_id, BANK, account))
        assert raw is not None
        [entry] = json.loads(raw)
        stored[account] = (entry["raw_score"], entry["rules_fired"])
    assert live == stored
    # The test can see a difference: the accounts do not all look alike, and a rule fired for the mule.
    assert len({score for score, _ in live.values()}) == len(ACCOUNTS)
    assert live[ACCOUNTS[0]][1] > 0


async def test_a_live_score_does_not_see_the_future(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str
) -> None:
    """A payment after the moment, or one that arrived after the watermark, changes nothing. An earlier one does."""
    connection, _ = isolated_schema

    async def score() -> float:
        [scored] = await score_accounts_at(
            redis_client, run_id=run_id, bank_id=BANK, account_ids=[LAST_ACCOUNT], moment=MIDDAY,
            arrival_cutoff=MIDDAY, scorer=WholeRowScorer(),
        )
        return scored.raw_score

    minute = timedelta(minutes=1)
    await pay(connection, redis_client, run_id, LAST_ACCOUNT, "credit", 70_000, MIDDAY - 60 * minute, 80_000)
    before = await score()
    await pay(connection, redis_client, run_id, LAST_ACCOUNT, "credit", 90_000, MIDDAY + minute, 170_000, MIDDAY)
    assert await score() == before, "a payment made after the moment was used"
    late = MIDDAY + minute
    await pay(connection, redis_client, run_id, LAST_ACCOUNT, "credit", 90_000, MIDDAY - minute, 170_000, late)
    assert await score() == before, "a payment that arrived after the watermark was used"
    await pay(connection, redis_client, run_id, LAST_ACCOUNT, "credit", 90_000, MIDDAY - 2 * minute, 170_000)
    assert await score() != before
