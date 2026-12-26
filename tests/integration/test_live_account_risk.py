# File: tests/integration/test_live_account_risk.py
# Purpose: Level 23c: the live scoring job picks the right accounts at the right time, and survives an outage (A-079 d).
"""
Real Postgres, because the job finds its work with SQL. Redis is fakeredis, because a live plant uses one shared
watermark per bank and these tests must not move the watermark of anything else.
"""

import asyncio
from datetime import datetime, timedelta
from typing import Any

import fakeredis
import pytest

from features.account_keys import get_default_settings
from features.account_summaries import IST
from features.ingest_watermark import record_payment_watermark, record_poller_watermark
from features.live_account_risk import (
    BankProgress,
    find_changed_accounts,
    rescore_changed_accounts,
    run_live_account_risk,
)
from features.live_risk_store import read_live_risk
from tests.integration.test_live_score_equals_day_close import WholeRowScorer, pay

pytestmark = [pytest.mark.anyio, pytest.mark.needs_stack]

RUN = "66db9aa439b092ee"
OTHER_RUN = "0123456789abcdef"
BANK = "bank_0"
NOON = datetime(2026, 9, 5, 12, 0, tzinfo=IST)
SECOND = timedelta(seconds=1)
MINUTE = timedelta(minutes=1)
LATER = NOON + timedelta(days=30)


@pytest.fixture
def client() -> Any:
    return fakeredis.FakeRedis()


def set_watermark(client: Any, moment: datetime) -> None:
    """Says that every source of the bank was read up to this moment, in the shared keys of a live plant."""
    record_payment_watermark(client, 0, int(moment.timestamp()))
    for source in ("events", "withdrawals", "feedback", "complaints"):
        record_poller_watermark(client, BANK, source, int(moment.timestamp()))


async def rescore(connection: Any, client: Any, progress: BankProgress, scorer: Any = None) -> int:
    return await rescore_changed_accounts(
        connection, client, run_id=RUN, progress=progress, scorer=scorer or WholeRowScorer(),
        settings=get_default_settings(), kept_scores=5,
    )


async def test_every_feed_makes_its_account_due(isolated_schema: Any) -> None:
    """Payment, account event, withdrawal, confirmed fraud and complaint: each names one account and its time."""
    connection, _ = isolated_schema
    at = NOON - MINUTE
    for account, payment, side in (("paid", "p1", "credit"), ("fraud", "p2", "credit"), ("victim", "p2", "debit")):
        await connection.execute(
            """
            INSERT INTO transactions (source, account_id, amount, payment_id, bank_id, side, counterparty_vpa,
                counterparty_bank_id, amount_paise, event_time, status, arrival_time)
            VALUES ('world', $1, 1, $2, $3, $4, 'x@y', 'bank_1', 100, $5, 'success', $6)
            """,
            account, f"{RUN}-{payment}", BANK, side, at, at if account == "paid" else at - timedelta(days=1),
        )
    await connection.execute(
        "INSERT INTO bank_account_events (bank_id, event_id, account_id, kind, event_time, details, arrival_time) "
        "VALUES ($1, $2, 'swapped', 'sim_swap', $3, '{}'::jsonb, $3)", BANK, f"{RUN}-e", at,
    )
    await connection.execute(
        "INSERT INTO bank_withdrawals (bank_id, withdrawal_id, account_id, channel, amount_paise, status, event_time, "
        "arrival_time) VALUES ($1, $2, 'cash', 'atm', 5000, 'success', $3, $3)", BANK, f"{RUN}-w", at,
    )
    for number, outcome in enumerate(("confirmed_fraud", "not_fraud")):
        await connection.execute(
            "INSERT INTO bank_feedback (bank_id, feedback_id, payment_id, outcome, event_time, arrival_time) "
            "VALUES ($1, $2, $3, $4, $5, $5)", BANK, f"{RUN}-f{number}", f"{RUN}-p{2 - number}", outcome, at + SECOND,
        )
    for number, (account, bank) in enumerate((("reported", BANK), ("elsewhere", "bank_1"))):
        await connection.execute(
            "INSERT INTO bank_complaints (bank_id, complaint_id, complainant_account, reported_account, "
            "reported_bank_id, payment_ids, claimed_type, received_at, arrival_time) "
            "VALUES ($1, $2, 'victim', $3, $4, ARRAY['p'], 'person', $5, $5)",
            BANK, f"{RUN}-c{number}", account, bank, at + 2 * SECOND,
        )

    progress = BankProgress(BANK, scored_through=NOON - timedelta(hours=1))
    changed = await find_changed_accounts(connection, RUN, progress, NOON)
    assert {account: change.event_time for account, change in changed.items()} == {
        "paid": at, "swapped": at, "cash": at, "fraud": at + SECOND, "reported": at + 2 * SECOND,
    }
    assert await find_changed_accounts(connection, OTHER_RUN, progress, NOON) == {}
    assert await find_changed_accounts(connection, RUN, BankProgress("bank_1"), NOON) == {}


async def test_an_account_waits_for_the_watermark_and_is_scored_once(isolated_schema: Any, client: Any) -> None:
    connection, _ = isolated_schema
    progress = BankProgress(BANK)
    await pay(connection, client, RUN, "acc", "credit", 5_000, NOON, 5_000)
    assert await rescore(connection, client, progress) == 0, "scored without a watermark"

    set_watermark(client, NOON - SECOND)
    assert await rescore(connection, client, progress) == 0, "scored before the watermark passed the payment"
    assert read_live_risk(client, RUN, BANK, "acc", LATER) is None

    set_watermark(client, NOON)
    assert await rescore(connection, client, progress) == 1
    first = read_live_risk(client, RUN, BANK, "acc", LATER)
    assert first is not None and first.moment == NOON
    set_watermark(client, NOON + MINUTE)
    assert await rescore(connection, client, progress) == 0, "scored again although nothing happened"


async def test_a_late_event_reaches_the_newest_score(isolated_schema: Any, client: Any) -> None:
    """A payment made at 11:00 that only arrives after the 12:00 score changes the 12:00 score."""
    connection, _ = isolated_schema
    progress = BankProgress(BANK)
    await pay(connection, client, RUN, "acc", "credit", 5_000, NOON, 5_000)
    set_watermark(client, NOON)
    await rescore(connection, client, progress)
    before = read_live_risk(client, RUN, BANK, "acc", LATER)

    await pay(connection, client, RUN, "acc", "credit", 9_000, NOON - 60 * MINUTE, 9_000, NOON + MINUTE)
    set_watermark(client, NOON + MINUTE)
    assert await rescore(connection, client, progress) == 1
    after = read_live_risk(client, RUN, BANK, "acc", LATER)
    assert before is not None and after is not None
    assert after.moment == before.moment == NOON
    assert after.raw_score != before.raw_score


async def test_a_row_that_became_visible_late_is_not_missed(isolated_schema: Any, client: Any) -> None:
    """Its transaction was slow: the row has a lower id than rows the job has already dealt with."""
    connection, _ = isolated_schema
    progress = BankProgress(BANK)
    slow_id = await connection.fetchval("SELECT nextval(pg_get_serial_sequence('transactions', 'id'))")
    await pay(connection, client, RUN, "fast", "credit", 5_000, NOON - SECOND, 5_000)
    set_watermark(client, NOON)
    assert await rescore(connection, client, progress) == 1

    await pay(connection, client, RUN, "slow", "credit", 5_000, NOON + SECOND, 5_000)
    await connection.execute("ALTER TABLE transactions ALTER COLUMN id SET GENERATED BY DEFAULT")
    await connection.execute("UPDATE transactions SET id = $1 WHERE account_id = 'slow'", slow_id)
    set_watermark(client, NOON + 10 * SECOND)
    assert await rescore(connection, client, progress) == 1
    assert read_live_risk(client, RUN, BANK, "slow", LATER) is not None


async def test_old_rows_are_left_out_of_later_queries_and_a_restart_starts_over(
    isolated_schema: Any, client: Any
) -> None:
    connection, _ = isolated_schema
    progress = BankProgress(BANK)
    for number in range(3):
        await pay(connection, client, RUN, f"acc_{number}", "credit", 5_000, NOON + number * MINUTE, 5_000)
    set_watermark(client, NOON + 2 * MINUTE)
    assert await rescore(connection, client, progress) == 3
    # The last payment is younger than commit_grace, so the next query still starts before it.
    ids = await connection.fetch("SELECT id FROM transactions ORDER BY id")
    assert progress.finished_ids["transactions"] == ids[1]["id"]

    assert await rescore(connection, client, BankProgress(BANK)) == 3


class BrokenThenFine(WholeRowScorer):
    """A model server that is down for the first calls."""

    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures

    async def score(self, rows: list[list[float]]) -> list[float]:
        if self.failures > 0:
            self.failures -= 1
            raise ConnectionError("no answer")
        return await super().score(rows)


async def run_rounds(connection: Any, client: Any, scorer: Any, rounds: int) -> None:
    """Runs the loop and stops it after a number of rounds."""
    stop = asyncio.Event()
    waited: list[float] = []

    async def sleep(seconds: float) -> None:
        waited.append(seconds)
        if len(waited) == rounds:
            stop.set()

    await run_live_account_risk(
        connection, client, run_id=RUN, banks=[BANK], scorer=scorer, settings=get_default_settings(),
        pause_seconds=0.5, kept_scores=5, stop_event=stop, sleep=sleep,
    )
    assert waited == [0.5] * rounds


async def test_the_loop_outlives_a_model_server_outage(
    isolated_schema: Any, client: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """The failed round is said aloud, nothing is stored for it, and the same accounts are scored when it is back."""
    connection, _ = isolated_schema
    await pay(connection, client, RUN, "acc", "credit", 5_000, NOON, 5_000)
    set_watermark(client, NOON)

    await run_rounds(connection, client, BrokenThenFine(9), rounds=2)
    assert read_live_risk(client, RUN, BANK, "acc", LATER) is None
    assert caplog.text.count("no answer from the model server") == 2

    await run_rounds(connection, client, BrokenThenFine(2), rounds=3)
    assert read_live_risk(client, RUN, BANK, "acc", LATER) is not None


async def test_a_defect_stops_the_loop(isolated_schema: Any, client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the model server may fail quietly. A mistake in our own code must stop the pipeline."""
    connection, _ = isolated_schema
    await pay(connection, client, RUN, "acc", "credit", 5_000, NOON, 5_000)
    set_watermark(client, NOON)

    def broken(*_: Any, **__: Any) -> None:
        raise ValueError("defect")

    monkeypatch.setattr("features.day_close.evaluate_rules", broken)
    with pytest.raises(ValueError, match="defect"):
        await run_rounds(connection, client, WholeRowScorer(), rounds=2)
