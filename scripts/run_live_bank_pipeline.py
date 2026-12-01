# File: scripts/run_live_bank_pipeline.py
# Purpose: Runs the Level 19d live bank feature pipeline beside the real consumer of payment events, so a live
#          world's payee-risk store and its ingestion watermark both advance.
#
# Run from the repo root, with PostgreSQL, Redis and Kafka up:
#     PYTHONPATH=. python scripts/run_live_bank_pipeline.py --run-id <16-hex run id> --closed-through 2026-10-27
#
# WHAT the two tasks are (both real, neither reimplemented here):
# - features.bank_pipeline.run_bank_feature_pipeline closes every finished IST day for each bank, which is the
#   day-close step that writes the payee-risk keys a payment decision reads (A-075 (c), A-075 (d)).
# - features.account_stream.run_payment_updater consumes the schema-2 payment topic and applies each side to
#   Redis, which is also what records the bank's ingestion watermark (record_watermark_for_side).
#
# WHY both: the day-close loop alone never touches the payment watermark, because the watermark is advanced only
# by an applied payment event. Running the real consumer beside the pipeline is what makes a live plant's
# watermark (and therefore its feature rows) advance.
#
# WHAT is run here: the account-event and cash-withdrawal pollers (apply_account_events_since,
# apply_withdrawals_since) alongside run_bank_feature_pipeline and run_payment_updater, so a live plant's
# Redis state and ingestion watermark advance from all sources.

import argparse
import asyncio
import logging
import sys
from datetime import date, datetime
from pathlib import Path

import asyncpg
import redis

# Make the repo root importable, so "from core.config import config" works when this file is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import config  # noqa: E402
from decisions.payment_scorer import load_decision_scoring_modes  # noqa: E402
from decisions.rules_config import load_serving_rules_config  # noqa: E402
from features.account_keys import get_default_settings  # noqa: E402
from features.account_stream import (  # noqa: E402
    apply_account_events_since,
    apply_withdrawals_since,
    run_payment_updater,
)
from features.account_summaries import IST  # noqa: E402
from features.bank_pipeline import run_bank_feature_pipeline  # noqa: E402
from features.day_close import TritonAccountScorer  # noqa: E402

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """WHAT: Reads the run id, the banks to serve and the last already-closed IST day from the command line."""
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
    return parser.parse_args(argv)


def starting_boundary(day_text: str) -> datetime:
    """WHAT: Turns the last closed IST date into the midnight boundary the pipeline starts from."""
    day = date.fromisoformat(day_text)
    return datetime(day.year, day.month, day.day, tzinfo=IST)


async def run(args: argparse.Namespace) -> None:
    """WHAT: Runs the day-close loop and the payment consumer together until either one stops."""
    settings = get_default_settings()
    banks = args.banks if args.banks else sorted(load_decision_scoring_modes())
    boundary = starting_boundary(args.closed_through)
    closed_through = {bank: boundary for bank in banks}

    redis_client = redis.Redis.from_url(config.redis_url)
    pool = await asyncpg.create_pool(dsn=config.database_url, min_size=1, max_size=2)
    stop_event = asyncio.Event()
    tasks: list[asyncio.Task[None]] = []
    try:
        async with pool.acquire() as pg:
            tasks = [
                asyncio.create_task(
                    run_bank_feature_pipeline(
                        pg,
                        redis_client,
                        run_id=args.run_id,
                        banks=banks,
                        scorer=TritonAccountScorer(settings.payee_risk_triton_http_url),
                        closed_through=closed_through,
                        settings=settings,
                        rules_config=load_serving_rules_config(),
                        stop_event=stop_event,
                    )
                ),
                asyncio.create_task(
                    run_payment_updater(
                        redis_client,
                        settings=settings,
                        group_id=f"{args.run_id}.account-feature-updater",
                        topic=config.kafka_upi_topic,
                    )
                ),
                asyncio.create_task(
                    apply_account_events_since(
                        pg,
                        redis_client,
                        settings=settings,
                        bank_id=banks[0] if banks else "bank_0",
                        after_id=0,
                        clock=None,
                        run_id=args.run_id,
                    )
                ),
                asyncio.create_task(
                    apply_withdrawals_since(
                        pg,
                        redis_client,
                        settings=settings,
                        bank_id=banks[0] if banks else "bank_0",
                        after_id=0,
                        clock=None,
                        run_id=args.run_id,
                    )
                ),
            ]
            logger.info(
                "live bank pipeline started for run %s, banks %s, days after %s",
                args.run_id,
                banks,
                args.closed_through,
            )
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stop_event.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await pool.close()
        redis_client.close()

    # Re-raise whatever stopped the first task (a Triton error, a bad Kafka message) instead of exiting quietly.
    for task in done:
        task.result()


def main(argv: list[str] | None = None) -> int:
    """WHAT: Runs the pipeline until it fails or is interrupted, and returns the process exit code."""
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
