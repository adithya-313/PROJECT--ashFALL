# File: scripts/run_live_bank_pipeline.py
# Purpose: Keeps a live world's feature state fresh: closes finished days, applies payments from Kafka and polls
#          each bank's account events and cash withdrawals, until it is stopped.
#
# Run from the repo root, with PostgreSQL, Redis, Kafka and Triton up:
#     PYTHONPATH=. python scripts/run_live_bank_pipeline.py --run-id <16-hex run id> --closed-through 2026-10-27
# Add --seconds 120 to stop on its own after that many seconds; otherwise press Ctrl+C.
#
# The long-running tasks (none of their work is reimplemented here):
# - features.bank_pipeline.run_bank_feature_pipeline closes every finished IST day, which writes the payee-risk
#   keys a payment decision reads (A-075 (c), (d)).
# - features.account_stream.run_payment_updater applies the Kafka payment topic to Redis and advances the payment
#   watermark.
# - per bank, one poller each for account events, cash withdrawals, complaints and feedback. A feature row needs the
#   watermark of all four (features.ingest_watermark.POLLER_SOURCES); without one the row is "no_watermark".
# - with LIVE_ACCOUNT_RISK_ENABLED=true, features.live_account_risk.run_live_account_risk scores the accounts whose
#   events have just been taken in (A-079). Off by default; then no such job exists.
#
# Each task that reads PostgreSQL has its own pooled connection, because one asyncpg connection cannot run two
# queries at the same time.

import argparse
import asyncio
import logging
import sys
from collections.abc import Awaitable, Callable, Coroutine
from datetime import date, datetime
from pathlib import Path
from typing import Any

import asyncpg
import redis

# Make the repo root importable, so "from core.config import config" works when this file is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import config  # noqa: E402
from decisions.payment_scorer import load_decision_scoring_modes  # noqa: E402
from decisions.rules_config import load_serving_rules_config  # noqa: E402
from features.account_keys import AccountFeaturesSettings, get_default_settings  # noqa: E402
from features.account_labels import apply_complaints_since, apply_feedback_since  # noqa: E402
from features.account_stream import (  # noqa: E402
    apply_account_events_since,
    apply_withdrawals_since,
    run_payment_updater,
)
from features.account_summaries import IST  # noqa: E402
from features.bank_pipeline import run_bank_feature_pipeline  # noqa: E402
from features.day_close import PayeeRiskScorer, TritonAccountScorer  # noqa: E402
from features.ingest_watermark import get_bank_watermark  # noqa: E402
from features.live_account_risk import run_live_account_risk  # noqa: E402

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """WHAT: Reads the run id, banks, last closed IST day and optional time limit from the command line."""
    parser = argparse.ArgumentParser(
        description="Run the live bank feature pipeline beside the payment consumer for one live run."
    )
    parser.add_argument("--run-id", required=True, help="Run identifier the payment ids carry.")
    parser.add_argument(
        "--banks",
        nargs="+",
        default=None,
        help="Banks to serve; defaults to every bank configured in config/bank_api.yaml.",
    )
    parser.add_argument(
        "--closed-through",
        required=True,
        help="Last IST day already closed, YYYY-MM-DD; the pipeline closes the days after it.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="Stop cleanly after this many seconds; without it the pipeline runs until Ctrl+C.",
    )
    return parser.parse_args(argv)


def starting_boundary(day_text: str) -> datetime:
    """WHAT: Turns the last closed IST date into the midnight boundary the pipeline starts from."""
    day = date.fromisoformat(day_text)
    return datetime(day.year, day.month, day.day, tzinfo=IST)


async def poll_bank_source(
    pool: Any,
    redis_client: Any,
    *,
    apply_since: Callable[..., Awaitable[int]],
    bank_id: str,
    settings: AccountFeaturesSettings,
    stop_event: asyncio.Event,
) -> None:
    """
    WHAT: Polls one table of one bank into Redis again and again until the stop event is set.

    Args:
        pool: asyncpg pool; this task holds one connection from it for its whole life.
        redis_client: Redis client that receives the feature state and the poller watermark.
        apply_since: one of the four apply_*_since functions.
        bank_id: The bank whose rows are read.
        settings: Account feature settings; they give the poll interval.
        stop_event: The loop ends once this is set.

    Each pass starts after the highest row id the previous pass returned. A database or Redis error is not
    caught here, so it stops the whole pipeline.
    """
    last_id = 0
    async with pool.acquire() as connection:
        while not stop_event.is_set():
            # No clock and no run id: a live plant uses database time and the shared (not run-scoped)
            # watermarks, which are the ones the decision API reads.
            last_id = await apply_since(
                connection,
                redis_client,
                settings=settings,
                bank_id=bank_id,
                after_id=last_id,
            )
            await asyncio.sleep(settings.live_pipeline_poll_interval_seconds)


def build_poller_jobs(
    pool: Any,
    redis_client: Any,
    *,
    banks: list[str],
    settings: AccountFeaturesSettings,
    stop_event: asyncio.Event,
) -> dict[str, Coroutine[Any, Any, None]]:
    """WHAT: Returns one named polling coroutine for each bank and each of the four polled tables."""
    sources = {
        "account-events": apply_account_events_since,
        "withdrawals": apply_withdrawals_since,
        "complaints": apply_complaints_since,
        "feedback": apply_feedback_since,
    }
    jobs: dict[str, Coroutine[Any, Any, None]] = {}
    for bank_id in banks:
        for source_name, apply_since in sources.items():
            jobs[f"{source_name}:{bank_id}"] = poll_bank_source(
                pool,
                redis_client,
                apply_since=apply_since,
                bank_id=bank_id,
                settings=settings,
                stop_event=stop_event,
            )
    return jobs


async def run_jobs_until_stopped(
    jobs: dict[str, Coroutine[Any, Any, Any]],
    *,
    stop_event: asyncio.Event,
    seconds: float | None,
) -> None:
    """
    WHAT: Runs every job side by side until the time limit passes or one of them ends.

    Args:
        jobs: Named coroutines that are all meant to run forever.
        stop_event: Set during cleanup so that polling loops know to finish.
        seconds: Time limit, or None to run until cancelled (Ctrl+C).

    Raises:
        The error of a job that failed, after the other jobs have been cancelled.
        RuntimeError: If a job returned by itself, because none of them should.
    """
    tasks = [asyncio.create_task(job, name=name) for name, job in jobs.items()]
    try:
        done, _ = await asyncio.wait(tasks, timeout=seconds, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stop_event.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # An empty "done" set means the time limit passed, which is a normal stop.
    for task in done:
        task.result()  # re-raises the job's own error
        logger.error("live pipeline task %s returned although it should run forever", task.get_name())
        raise RuntimeError(f"live pipeline task {task.get_name()} returned unexpectedly")


async def score_live(
    pool: Any,
    redis_client: Any,
    *,
    run_id: str,
    banks: list[str],
    scorer: PayeeRiskScorer,
    settings: AccountFeaturesSettings,
    stop_event: asyncio.Event,
) -> None:
    """Runs live account risk on a connection of its own, with the pause and the number of kept scores from config."""
    async with pool.acquire() as connection:
        await run_live_account_risk(
            connection,
            redis_client,
            run_id=run_id,
            banks=banks,
            scorer=scorer,
            settings=settings,
            pause_seconds=config.live_account_risk_pause_seconds,
            kept_scores=config.live_account_risk_kept_scores,
            stop_event=stop_event,
            rules_config=load_serving_rules_config(),
        )


async def run(args: argparse.Namespace) -> None:
    """WHAT: Opens Redis and PostgreSQL, builds every long-running job and runs them until stopped."""
    settings = get_default_settings()
    banks = args.banks if args.banks else sorted(load_decision_scoring_modes())
    boundary = starting_boundary(args.closed_through)
    closed_through = {bank: boundary for bank in banks}

    redis_client = redis.Redis.from_url(config.redis_url)
    # One connection for the day close plus one for each poller (four per bank), and one for live scoring if it is on.
    connections_needed = 1 + 4 * len(banks) + int(config.live_account_risk_enabled)
    pool = await asyncpg.create_pool(dsn=config.database_url, min_size=1, max_size=connections_needed)
    stop_event = asyncio.Event()
    try:
        async with pool.acquire() as day_close_connection:
            jobs = build_poller_jobs(
                pool, redis_client, banks=banks, settings=settings, stop_event=stop_event
            )
            scorer = TritonAccountScorer(settings.payee_risk_triton_http_url)
            if config.live_account_risk_enabled:
                jobs["live-risk"] = score_live(
                    pool, redis_client, run_id=args.run_id, banks=banks, scorer=scorer, settings=settings,
                    stop_event=stop_event,
                )
            jobs["day-close"] = run_bank_feature_pipeline(
                day_close_connection,
                redis_client,
                run_id=args.run_id,
                banks=banks,
                scorer=scorer,
                closed_through=closed_through,
                settings=settings,
                rules_config=load_serving_rules_config(),
                stop_event=stop_event,
                # A day closes only once its data was consumed, and a live plant writes shared watermarks.
                consumed_through=lambda bank_id: get_bank_watermark(redis_client, bank_id),
                run_scoped_watermarks=False,
            )
            jobs["payment-updater"] = run_payment_updater(
                redis_client,
                settings=settings,
                group_id=f"{args.run_id}.account-feature-updater",
                topic=config.kafka_upi_topic,
            )
            logger.info(
                "live bank pipeline started for run %s, banks %s, days after %s",
                args.run_id,
                banks,
                args.closed_through,
            )
            await run_jobs_until_stopped(jobs, stop_event=stop_event, seconds=args.seconds)
    finally:
        await pool.close()
        redis_client.close()


def main(argv: list[str] | None = None) -> int:
    """WHAT: Runs the pipeline until it fails, times out or is interrupted, and returns the exit code."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    args = parse_args(argv)
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        logger.info("live bank pipeline stopped by the operator")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
