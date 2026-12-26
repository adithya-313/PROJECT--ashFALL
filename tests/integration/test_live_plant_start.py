# File: tests/integration/test_live_plant_start.py
# Purpose: Level 24a: partitions exist before they are needed, an unmigrated database is refused, and lag is measured.

import asyncio
import math
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import fakeredis
import pytest
from prometheus_client import REGISTRY

import api.main as main
from api.services.outbox_relay import run_relay
from api.v1.bank_scope import bank_scoped_transaction
from benchmarks.in_process_mode import owner_transaction
from core.config import config
from core.schema_check import (
    MIGRATIONS_DIR,
    DatabaseNotMigratedError,
    missing_migrations,
    require_migrated_database,
)
from features.account_keys import get_default_settings
from features.feature_partitions import create_missing_partitions
from features.ingest_watermark import POLLER_SOURCES, record_payment_watermark, record_poller_watermark
from features.live_account_risk import BankProgress, rescore_changed_accounts
from features.live_lag import measure_analyst_work, measure_lag_once, note_score_delays
from tests.integration.conftest import get_test_database_url
from tests.integration.test_live_score_equals_day_close import WholeRowScorer, pay

pytestmark = [pytest.mark.anyio, pytest.mark.needs_stack]

RUN = "66db9aa439b092ee"
BANK = "bank_0"
SECOND = timedelta(seconds=1)


async def days_without_partition(connection: Any, first_day: date, last_day: date) -> list[date]:
    """Asks Postgres itself: tries to store one empty row per day and notes the days it refuses."""
    refused = []
    day = first_day
    while day <= last_day:
        partition = await connection.fetchval("SELECT to_regclass($1)", f"feature_log_{day:%Y%m%d}")
        if partition is None:
            refused.append(day)
        day += timedelta(days=1)
    return refused


async def test_no_day_is_without_a_partition_after_the_job(isolated_schema: Any) -> None:
    connection, _ = isolated_schema
    today = await connection.fetchval("SELECT CURRENT_DATE")
    first_day, last_day = today - timedelta(days=40), today + timedelta(days=9)
    assert await days_without_partition(connection, first_day, last_day), "the test needs missing days to begin with"

    created = await create_missing_partitions(connection, first_day, 9)
    assert created[0] == first_day and created[-1] == last_day
    assert await days_without_partition(connection, first_day, last_day) == []
    assert await create_missing_partitions(connection, first_day, 9) == [], "a second run has nothing to do"
    with pytest.raises(ValueError, match="no day to prepare"):
        await create_missing_partitions(connection, today + timedelta(days=10), 9)


async def test_a_database_that_lacks_a_migration_is_refused_by_name(empty_schema: Any, tmp_path: Path) -> None:
    connection, _ = empty_schema
    assert len(await missing_migrations(connection)) == len(list(MIGRATIONS_DIR.glob("*.sql"))), "a new database"
    with pytest.raises(DatabaseNotMigratedError, match="python scripts/run_migrations.py"):
        await require_migrated_database(connection)
    with pytest.raises(FileNotFoundError):
        await require_migrated_database(connection, tmp_path)


async def test_a_migrated_database_is_accepted_until_a_new_file_appears(isolated_schema: Any, tmp_path: Path) -> None:
    connection, _ = isolated_schema
    await require_migrated_database(connection)
    newer = tmp_path / "migrations"
    shutil.copytree(MIGRATIONS_DIR, newer)
    (newer / "9999_later.sql").write_text("SELECT 1;", encoding="utf-8")
    assert await missing_migrations(connection, newer) == ["9999_later.sql"]


async def test_the_api_and_the_relay_do_not_start_on_a_new_database(
    empty_schema: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both read DATABASE_URL. Here it points at a schema without tables, which is what a new database looks like."""
    _, schema_name = empty_schema
    joint = "&" if "?" in get_test_database_url() else "?"
    monkeypatch.setattr(config, "database_url", f"{get_test_database_url()}{joint}search_path={schema_name}")

    with pytest.raises(DatabaseNotMigratedError):
        async with main.lifespan(main.app):
            pytest.fail("the API started")
    # The relay retries every other error for ever, so the time limit turns "it did not stop" into a failure.
    with pytest.raises(DatabaseNotMigratedError):
        await asyncio.wait_for(run_relay(asyncio.Event()), timeout=20)


def metric(name: str, **labels: str) -> float | None:
    return REGISTRY.get_sample_value(name, labels)


async def test_the_lag_numbers_say_how_far_behind_the_pipeline_is(isolated_schema: Any) -> None:
    connection, _ = isolated_schema
    client = fakeredis.FakeRedis()
    now: datetime = await connection.fetchval("SELECT now()")
    for number in range(3):
        await connection.execute(
            "INSERT INTO bank_account_events (bank_id, event_id, account_id, kind, event_time, details) "
            "VALUES ($1, $2, $3, 'sim_swap', $4, '{}'::jsonb)", BANK, f"{RUN}-e{number}", f"acc{number}", now,
        )
    second_id = await connection.fetchval("SELECT id FROM bank_account_events ORDER BY id OFFSET 1 LIMIT 1")
    progress = {BANK: BankProgress(BANK)}

    async def measure(scoring: dict[str, BankProgress] | None) -> None:
        await measure_lag_once(
            connection, client, run_id=RUN, banks=[BANK], positions={(BANK, "events"): second_id},
            scoring_progress=scoring,
        )

    await measure(progress)
    assert metric("ashfall_poller_rows_waiting", bank=BANK, source="events") == 1
    assert metric("ashfall_poller_rows_waiting", bank=BANK, source="complaints") == 0
    assert metric("ashfall_accounts_awaiting_score", bank=BANK) == 3
    assert math.isnan(metric("ashfall_watermark_age_seconds", bank=BANK) or 0.0), "no watermark is not an age of 0"

    record_payment_watermark(client, 0, now - 30 * SECOND)
    for source in POLLER_SOURCES:
        record_poller_watermark(client, BANK, source, now)
    await measure(None)
    assert metric("ashfall_watermark_age_seconds", bank=BANK) == pytest.approx(30, abs=5)
    assert metric("ashfall_accounts_awaiting_score", bank=BANK) == 3, "with live scoring off the number stays unwritten"


async def test_the_delay_runs_from_the_first_unscored_arrival_and_skips_the_first_round(isolated_schema: Any) -> None:
    connection, _ = isolated_schema
    client = fakeredis.FakeRedis()
    now: datetime = await connection.fetchval("SELECT now()")
    progress = BankProgress(BANK)
    reported: list[tuple[datetime, list[datetime]]] = []

    async def round_at(moment: datetime) -> int:
        record_payment_watermark(client, 0, int(moment.timestamp()))
        for source in POLLER_SOURCES:
            record_poller_watermark(client, BANK, source, int(moment.timestamp()))
        return await rescore_changed_accounts(
            connection, client, run_id=RUN, progress=progress, scorer=WholeRowScorer(),
            settings=get_default_settings(), kept_scores=5,
            on_scores_stored=lambda stored_at, arrivals: reported.append((stored_at, arrivals)),
        )

    await pay(connection, client, RUN, "acc", "credit", 5_000, now - 100 * SECOND, 5_000)
    assert await round_at(now - 90 * SECOND) == 1
    assert reported == [], "after a start old events are scored again; that is not a delay"

    first, second = now - 60 * SECOND, now - 50 * SECOND
    await pay(connection, client, RUN, "acc", "credit", 5_000, first, 10_000)
    await pay(connection, client, RUN, "acc", "credit", 5_000, second, 15_000)
    assert await round_at(now - 40 * SECOND) == 1
    [(stored_at, arrivals)] = reported
    assert arrivals == [first]
    assert stored_at >= now

    before = metric("ashfall_live_score_delay_seconds_sum", bank="bank_2") or 0.0
    note_score_delays("bank_2", now, [now - 7 * SECOND])
    assert metric("ashfall_live_score_delay_seconds_sum", bank="bank_2") == before + 7


async def test_the_queue_and_the_labels_are_counted_per_bank_and_run(isolated_schema: Any) -> None:
    connection, _ = isolated_schema
    now = await connection.fetchval("SELECT now()")
    for run, count in ((RUN, 2), ("f" * 16, 1)):
        for number in range(count):
            await connection.execute(
                "INSERT INTO labels (run_id, bank_id, label_id, source, account_id, verdict, arrival_time) "
                "VALUES ($1, $2, $3, 'complaint', 'acc', 'fraud', $4)", run, BANK, f"{run}-l{number}", now,
            )
    await measure_analyst_work(connection, run_id=RUN, banks=[BANK], cases_per_day=30)
    assert metric("ashfall_labels_known", bank=BANK, source="complaint") == 2, "the other run is not counted"
    assert metric("ashfall_cases_open", bank=BANK) == 0
    assert metric("ashfall_cases_per_day", bank=BANK) == 30


async def test_the_comparison_without_isolation_really_runs_without_it(isolated_schema: Any) -> None:
    """
    benchmarks/in_process_mode.py names a price for row-level security. That is only true when one way is bound by it
    and the other is not. Here bank_0 has one payment; under the rules bank_1 sees none, as the owner it sees one.
    """
    connection, _ = isolated_schema
    now = datetime.now().astimezone()
    await pay(connection, fakeredis.FakeRedis(), RUN, "acc_1", "credit", 500, now, balance=500)
    seen = {}
    for name, transaction in (("bound", bank_scoped_transaction), ("free", owner_transaction)):
        async with transaction(connection, "bank_1") as scoped:
            seen[name] = await scoped.fetchval("SELECT count(*) FROM transactions")
    assert seen == {"bound": 0, "free": 1}
