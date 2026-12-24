# File: tests/integration/test_poller_backlog.py
# Purpose: Level 23d: while rows are waiting, no poller says they have been read, and nothing is decided as if they had.
"""
A poller reads at most one batch per pass. These tests give the pollers more rows than that, on real Postgres and with
the committed batch size and overlap, and watch the watermark and everything that trusts it.
"""

from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta
from typing import Any

import fakeredis
import pytest

from api.v1.bank_service import compute_decision_features
from api.v1.models import DecisionRequest
from core.event_clock import ManualClock
from features.account_keys import get_default_settings
from features.account_labels import apply_complaints_since, apply_feedback_since
from features.account_stream import apply_account_events_since, apply_withdrawals_since
from features.account_summaries import IST
from features.ingest_watermark import get_poller_watermark, record_payment_watermark
from features.live_account_risk import BankProgress, rescore_changed_accounts
from features.live_risk_store import read_live_risk
from tests.integration.test_live_score_equals_day_close import WholeRowScorer, pay

pytestmark = [pytest.mark.anyio, pytest.mark.needs_stack]

RUN = "66db9aa439b092ee"
BANK = "bank_0"
SETTINGS = get_default_settings()
BATCH = SETTINGS.account_event_batch_size
GRACE = timedelta(seconds=SETTINGS.commit_grace)
NOON = datetime(2026, 9, 5, 12, 0, tzinfo=IST)
MINUTE = timedelta(minutes=1)
LATER = NOON + timedelta(days=1)

Poller = Callable[..., Awaitable[int]]
POLLERS: dict[str, Poller] = {
    "events": apply_account_events_since,
    "withdrawals": apply_withdrawals_since,
    "feedback": apply_feedback_since,
    "complaints": apply_complaints_since,
}
INSERTS = {
    "events": "INSERT INTO bank_account_events (bank_id, event_id, account_id, kind, event_time, details, "
    "arrival_time) VALUES ($1, $2, $3, 'sim_swap', $4, '{}'::jsonb, $4)",
    "withdrawals": "INSERT INTO bank_withdrawals (bank_id, withdrawal_id, account_id, channel, amount_paise, status, "
    "event_time, arrival_time) VALUES ($1, $2, $3, 'atm', 5000, 'success', $4, $4)",
    "feedback": "INSERT INTO bank_feedback (bank_id, feedback_id, payment_id, outcome, event_time, arrival_time) "
    "VALUES ($1, $2, $3, 'not_fraud', $4, $4)",
    "complaints": "INSERT INTO bank_complaints (bank_id, complaint_id, complainant_account, reported_account, "
    "reported_bank_id, payment_ids, claimed_type, received_at, arrival_time) "
    "VALUES ($1, $2, 'victim', $3, $1, ARRAY['p'], 'person', $4, $4)",
}


@pytest.fixture
def client() -> Any:
    return fakeredis.FakeRedis()


async def add_rows(connection: Any, source: str, accounts: list[str], at: datetime) -> None:
    """Stores one row per account in the table of this source, all at the same moment."""
    first = await connection.fetchval("SELECT count(*) FROM bank_account_events")
    await connection.executemany(
        INSERTS[source], [(BANK, f"{RUN}-{source}-{first + n}", name, at) for n, name in enumerate(accounts)]
    )


async def one_pass(connection: Any, client: Any, source: str, after_id: int, now: datetime) -> int:
    """One pass of one poller, on a run's own clock."""
    return await POLLERS[source](
        connection, client, settings=SETTINGS, bank_id=BANK, after_id=after_id, clock=ManualClock(now), run_id=RUN
    )


async def catch_up(connection: Any, client: Any, now: datetime) -> None:
    """Runs every poller until its watermark has reached this moment."""
    for source in POLLERS:
        cursor = 0
        while get_poller_watermark(client, BANK, source, run_id=RUN) != now - GRACE:
            cursor = await one_pass(connection, client, source, cursor, now)
    record_payment_watermark(client, 0, int((now - GRACE).timestamp()), run_id=RUN)


@pytest.mark.parametrize("source", list(POLLERS))
async def test_the_watermark_waits_until_the_last_batch_is_read(
    isolated_schema: Any, client: Any, source: str
) -> None:
    """1,200 rows are waiting. The watermark stays where it was through every full pass, and moves with the last one."""
    connection, _ = isolated_schema
    await one_pass(connection, client, source, 0, NOON)
    before = get_poller_watermark(client, BANK, source, run_id=RUN)
    assert before == NOON - GRACE

    await add_rows(connection, source, [f"acc_{number}" for number in range(1200)], NOON + MINUTE)
    table_end = await connection.fetchval(f"SELECT max(id) FROM {INSERTS[source].split()[2]}")
    now, cursor, full_passes = NOON + 2 * MINUTE, 0, 0
    while cursor < table_end:
        assert get_poller_watermark(client, BANK, source, run_id=RUN) == before, f"moved with rows after id {cursor}"
        cursor = await one_pass(connection, client, source, cursor, now)
        full_passes += cursor < table_end
    assert full_passes == 3
    assert get_poller_watermark(client, BANK, source, run_id=RUN) == now - GRACE


@pytest.mark.parametrize("source", list(POLLERS))
async def test_exactly_one_batch_moves_the_watermark_on_the_next_pass(
    isolated_schema: Any, client: Any, source: str
) -> None:
    """A full pass cannot know that it was the last one. The next pass can, so the watermark never gets stuck."""
    connection, _ = isolated_schema
    await add_rows(connection, source, [f"acc_{number}" for number in range(BATCH)], NOON)
    now = NOON + MINUTE
    cursor = await one_pass(connection, client, source, 0, now)
    assert get_poller_watermark(client, BANK, source, run_id=RUN) is None
    assert await one_pass(connection, client, source, cursor, now) == cursor
    assert get_poller_watermark(client, BANK, source, run_id=RUN) == now - GRACE


async def test_a_decision_during_the_backlog_uses_only_what_the_watermark_covers(
    isolated_schema: Any, client: Any
) -> None:
    """
    The payer's SIM was swapped a minute ago. The poller has read that row, but 1,199 others are still waiting. The
    decision must see the world as it was at the watermark: before the swap.
    """
    connection, _ = isolated_schema
    await pay(connection, client, RUN, "payer", "credit", 70_000, NOON - 60 * MINUTE, 90_000)
    await catch_up(connection, client, NOON)
    now = NOON + 2 * MINUTE
    request = DecisionRequest(
        payment_id=f"{RUN}-new", sender_account_id="payer", receiver_bank_id="bank_1", receiver_vpa="x@bank_1",
        amount_paise=5_000, event_time=now, payee_type="person",
    )

    async def features() -> Any:
        row = await compute_decision_features(
            BANK, request, redis_client=client, decision_clock=ManualClock(now), run_scoped_watermarks=True,
            feature_logging_enabled=True,
        )
        assert row is not None and row.status != "error", row
        return row

    before = await features()
    await add_rows(connection, "events", ["payer", *(f"acc_{number}" for number in range(1199))], NOON + MINUTE)
    await one_pass(connection, client, "events", 0, now)
    record_payment_watermark(client, 0, int((now - GRACE).timestamp()), run_id=RUN)
    for source in ("withdrawals", "feedback", "complaints"):
        await one_pass(connection, client, source, 0, now)
    during = await features()
    assert during.arrival_cutoff == before.arrival_cutoff == NOON - GRACE
    assert during.feature_values == before.feature_values

    await catch_up(connection, client, now)
    after = await features()
    assert after.arrival_cutoff == now - GRACE
    assert after.feature_values != before.feature_values, "the swap is visible once everything has been read"


async def test_live_scoring_waits_for_the_backlog_and_then_gives_the_usual_score(isolated_schema: Any) -> None:
    """No score during the backlog. The one after it equals the score of the same history read in one go."""
    connection, _ = isolated_schema

    async def score(client: Any, progress: BankProgress) -> int:
        return await rescore_changed_accounts(
            connection, client, run_id=RUN, progress=progress, scorer=WholeRowScorer(), settings=SETTINGS,
            kept_scores=5, run_scoped_watermarks=True,
        )

    slow, progress = fakeredis.FakeRedis(), BankProgress(BANK)
    await catch_up(connection, slow, NOON)
    assert await score(slow, progress) == 0
    # The account's own row is the last of the backlog.
    await add_rows(connection, "events", [*(f"acc_{number}" for number in range(1199)), "mule"], NOON + MINUTE)
    now = NOON + 2 * MINUTE
    record_payment_watermark(slow, 0, int((now - GRACE).timestamp()), run_id=RUN)
    for source in ("withdrawals", "feedback", "complaints"):
        await one_pass(connection, slow, source, 0, now)
    cursor = 0
    for _ in range(3):
        cursor = await one_pass(connection, slow, "events", cursor, now)
        assert await score(slow, progress) == 0, f"scored while rows after id {cursor} were waiting"
    await one_pass(connection, slow, "events", cursor, now)
    assert await score(slow, progress) == 1200

    fresh = fakeredis.FakeRedis()
    await catch_up(connection, fresh, now)
    assert await score(fresh, BankProgress(BANK)) == 1200
    late, usual = (read_live_risk(client, RUN, BANK, "mule", LATER) for client in (slow, fresh))
    assert late is not None and late == usual
