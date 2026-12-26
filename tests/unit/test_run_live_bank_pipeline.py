# File: tests/unit/test_run_live_bank_pipeline.py
# Purpose: Proves the live pipeline script keeps polling every bank and stops everything when one task fails.
#          It uses fakes only: no PostgreSQL, Redis or Kafka is needed.

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any

import pytest

import scripts.run_live_bank_pipeline as pipeline
from features.account_keys import get_default_settings
from features.ingest_watermark import POLLER_SOURCES

pytestmark = pytest.mark.anyio

BANKS = ["bank_0", "bank_1"]


class FakePool:
    """Hands out a new object for every acquire, so the test can see that no two tasks share a connection."""

    def __init__(self) -> None:
        self.connections: list[object] = []

    @asynccontextmanager
    async def acquire(self):
        """Yields one fresh fake connection."""
        connection = object()
        self.connections.append(connection)
        yield connection


async def test_pollers_repeat_for_every_bank_and_a_failure_stops_all(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every bank is polled again from the returned cursor; one raising task cancels the rest and propagates."""
    calls: dict[tuple[str, str], list[int]] = {}

    def fake_apply(source: str) -> Any:
        async def apply(connection: Any, redis_client: Any, *, settings: Any, bank_id: str, after_id: int) -> int:
            calls.setdefault((source, bank_id), []).append(after_id)
            return after_id + 1

        return apply

    monkeypatch.setattr(pipeline, "apply_account_events_since", fake_apply("events"))
    monkeypatch.setattr(pipeline, "apply_withdrawals_since", fake_apply("withdrawals"))
    monkeypatch.setattr(pipeline, "apply_complaints_since", fake_apply("complaints"), raising=False)
    monkeypatch.setattr(pipeline, "apply_feedback_since", fake_apply("feedback"), raising=False)
    settings = replace(get_default_settings(), live_pipeline_poll_interval_seconds=0.001)
    pool = FakePool()
    stop_event = asyncio.Event()
    jobs = pipeline.build_poller_jobs(pool, object(), banks=BANKS, settings=settings, stop_event=stop_event)

    async def fail_after_every_poller_ran_twice() -> None:
        while len(calls) < len(POLLER_SOURCES) * len(BANKS) or min(len(cursors) for cursors in calls.values()) < 2:
            await asyncio.sleep(0.001)
        raise ValueError("broken task")

    jobs["failing"] = fail_after_every_poller_ran_twice()

    with pytest.raises(ValueError, match="broken task"):
        await pipeline.run_jobs_until_stopped(jobs, stop_event=stop_event, seconds=2)

    # The bank watermark needs every one of these sources, so each must be polled for each bank.
    assert set(calls) == {(source, bank) for source in POLLER_SOURCES for bank in BANKS}
    for cursors in calls.values():
        assert cursors[:2] == [0, 1]
    assert len(set(map(id, pool.connections))) == len(calls)
    assert stop_event.is_set()
    assert [task for task in asyncio.all_tasks() if task.get_name() in jobs] == []


async def test_a_task_that_returns_is_an_error() -> None:
    """None of the pipeline's tasks should end by itself, so a normal return is reported."""

    async def returns_at_once() -> None:
        return None

    with pytest.raises(RuntimeError, match="early returned unexpectedly"):
        await pipeline.run_jobs_until_stopped(
            {"early": returns_at_once()}, stop_event=asyncio.Event(), seconds=10
        )


@pytest.mark.parametrize(
    ("setting", "value", "extra"),
    [
        (None, None, set()),
        ("live_account_risk_enabled", True, {"live-risk"}),
        ("live_pipeline_metrics_port", 9109, {"lag"}),
        # The idle rule adds no job: it works inside the payment updater, which then needs a connection.
        ("idle_partition_advance_enabled", True, set()),
    ],
)
async def test_every_switch_adds_exactly_its_own_job_and_connection(
    monkeypatch: pytest.MonkeyPatch, setting: str | None, value: Any, extra: set[str]
) -> None:
    """Without a switch only the jobs that always run exist. Each switch adds what it needs and nothing else."""
    pools: list[int] = []
    started: list[set[str]] = []

    class ClosingPool(FakePool):
        async def close(self) -> None:
            return None

    async def create_pool(*, dsn: str, min_size: int, max_size: int) -> ClosingPool:
        pools.append(max_size)
        return ClosingPool()

    ports: list[int] = []

    async def nothing_to_prepare(pool: Any, first_day: Any) -> None:
        return None

    async def note_jobs(jobs: dict[str, Any], **_: Any) -> None:
        started.append(set(jobs))
        for job in jobs.values():
            job.close()

    monkeypatch.setattr(pipeline.asyncpg, "create_pool", create_pool)
    monkeypatch.setattr(pipeline, "TritonAccountScorer", lambda url: object())
    monkeypatch.setattr(pipeline, "run_jobs_until_stopped", note_jobs)
    monkeypatch.setattr(pipeline, "start_http_server", ports.append)
    monkeypatch.setattr(pipeline, "prepare_database", nothing_to_prepare)
    if setting is not None:
        monkeypatch.setattr(pipeline.config, setting, value)
    run_id = "66db9aa439b092ee"
    await pipeline.run(pipeline.parse_args(["--run-id", run_id, "--banks", *BANKS, "--closed-through", "2026-09-01"]))

    pollers = {f"{source}:{bank}" for source in ("account-events", "withdrawals", "complaints", "feedback")
               for bank in BANKS}
    assert started == [pollers | {"day-close", "payment-updater", "partitions"} | extra]
    assert pools == [2 + len(pollers) + (0 if setting is None else 1)]
    assert ports == ([9109] if setting == "live_pipeline_metrics_port" else [])


def test_the_new_behaviour_is_off_by_default() -> None:
    fields = type(pipeline.config).model_fields
    assert fields["live_account_risk_enabled"].default is False
    assert fields["idle_partition_advance_enabled"].default is False
    assert fields["live_pipeline_metrics_port"].default is None
