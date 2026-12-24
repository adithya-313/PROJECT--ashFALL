# File: benchmarks/live_risk_load.py
# Purpose: Keep live account risk busy while the decision benchmark runs (Level 23c, A-079 h).
"""
What this file does
    It runs the real live scoring job, features.live_account_risk.rescore_changed_accounts, again and again on the
    Postgres, Redis and Triton that the decision benchmark uses. In every round each account of one full model batch
    gets a new payment, so the job has as much to do per round as one request to the model can hold.

Why it is a process of its own
    The live pipeline runs on the host beside the API, not inside it (scripts/run_live_bank_pipeline.py). So does this.
    What the two share is the database, Redis, the model server and the machine, and that is what is being measured.

What it leaves alone
    It works in a throwaway schema, under a run id of its own and with that run's own watermarks. The benchmark's
    account state and watermarks are not touched.

How it ends
    It says "ready" after the first round and stops when its standard input is closed. The numbers then go to the file
    named with --stats. A failed round ends it with an error, so a benchmark can never pass without the load.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import orjson
import redis

from benchmarks.latency_stats import compute_percentiles
from core.config import config
from features.account_keys import AccountFeaturesSettings, get_default_settings, namespace_pattern
from features.account_records import PaymentSideRecord
from features.account_updater import apply_payment_side
from features.day_close import PayeeRiskScorer, TritonAccountScorer, load_triton_account_max_batch_size
from features.ingest_watermark import record_payment_watermark, record_poller_watermark
from features.live_account_risk import BankProgress, rescore_changed_accounts
from showcase.isolation import cleanup_workspace, create_workspace
from showcase.level_16_support import host_side_redis_url

BANK = "bank_0"
READY = "ready"
#: The time of the first payment. Every round is ten seconds of this clock, whatever the real time does.
START = datetime(2026, 10, 25, 10, 0, tzinfo=timezone.utc)
ROUND = timedelta(seconds=10)


class LiveRiskLoad:
    """The accounts, their payments and the measured rounds."""

    def __init__(self, connection: Any, redis_client: Any, scorer: PayeeRiskScorer) -> None:
        """
        Args:
            connection: A connection into the throwaway schema.
            redis_client: The Redis the decision benchmark uses.
            scorer: The account model.
        """
        self.connection, self.redis, self.scorer = connection, redis_client, scorer
        self.settings: AccountFeaturesSettings = get_default_settings()
        self.run_id = uuid.uuid4().hex[:16]
        self.accounts = [f"acc_load_{number:04d}" for number in range(load_triton_account_max_batch_size())]
        self.progress = BankProgress(BANK)
        self.round_ms: list[float] = []
        self.scored = 0

    async def _pay_every_account(self, at: datetime) -> None:
        """Gives each account one payment at this moment, in Postgres and in Redis, as ingestion does."""
        paise = 10_000 + len(self.round_ms)
        rows = []
        for account in self.accounts:
            payment_id = f"{self.run_id}-{uuid.uuid4().hex}"
            rows.append((account, payment_id, BANK, paise, at))
            apply_payment_side(
                self.redis,
                PaymentSideRecord(
                    run_id=self.run_id, bank_id=BANK, account_id=account, payment_id=payment_id, side="credit",
                    counterparty_bank_id="bank_1", counterparty_vpa=f"payer{len(self.round_ms) % 40}@bank1",
                    amount_paise=paise, status="success", failure_domain=None, payee_type="person",
                    channel="upi_app", sender_device_fingerprint=None, sender_os_generation=None, event_time=at,
                    arrival_time=at, balance_after_paise=paise,
                ),
                self.settings,
            )
        await self.connection.executemany(
            """
            INSERT INTO transactions (source, account_id, amount, payment_id, bank_id, side, counterparty_vpa,
                counterparty_bank_id, amount_paise, event_time, status, arrival_time)
            VALUES ('world', $1, $4::bigint / 100.0, $2, $3, 'credit', 'payer@bank1', 'bank_1', $4, $5, 'success', $5)
            """,
            rows,
        )

    def _set_watermarks(self, moment: datetime) -> None:
        """Says, for this run only, that every source was read up to this moment."""
        seconds = int(moment.timestamp())
        record_payment_watermark(self.redis, 0, seconds, run_id=self.run_id)
        for source in ("events", "withdrawals", "feedback", "complaints"):
            record_poller_watermark(self.redis, BANK, source, seconds, run_id=self.run_id)

    async def one_round(self) -> None:
        """New payments for every account, then one timed round of live scoring. Raises when an account was missed."""
        at = START + len(self.round_ms) * ROUND
        await self._pay_every_account(at)
        self._set_watermarks(at)
        started = time.perf_counter()
        scored = await rescore_changed_accounts(
            self.connection, self.redis, run_id=self.run_id, progress=self.progress, scorer=self.scorer,
            settings=self.settings, kept_scores=config.live_account_risk_kept_scores, run_scoped_watermarks=True,
        )
        self.round_ms.append((time.perf_counter() - started) * 1000.0)
        if scored != len(self.accounts):
            raise RuntimeError(f"a round scored {scored} accounts, expected {len(self.accounts)}")
        self.scored += scored

    def stats(self, seconds: float) -> dict[str, Any]:
        """What the load did, for the report."""
        return {
            "accounts_per_round": len(self.accounts),
            "rounds": len(self.round_ms),
            "accounts_scored": self.scored,
            "accounts_scored_per_second": self.scored / seconds,
            "seconds": seconds,
            "pause_seconds": config.live_account_risk_pause_seconds,
            "round_ms": compute_percentiles(self.round_ms),
        }

    def forget(self) -> None:
        """Removes everything this run wrote to Redis."""
        for pattern in (namespace_pattern(self.run_id, BANK), f"acctwm:{self.run_id}:*"):
            for key in self.redis.scan_iter(match=pattern):
                self.redis.delete(key)


async def run_load(stop: threading.Event, stats_path: Path, scorer: PayeeRiskScorer | None = None) -> None:
    """
    Purpose:
        Runs the load until stop is set, then writes its numbers.

    Inputs:
        stop: Set by the caller, or when standard input closes.
        stats_path: Where the numbers go, as JSON.
        scorer: The account model; the served one when None.

    Side effects / errors:
        Builds and removes a schema and Redis keys of its own. Any error is passed on, and no numbers are written.
    """
    workspace = await create_workspace()
    redis_client = redis.Redis.from_url(host_side_redis_url())
    model = TritonAccountScorer(get_default_settings().payee_risk_triton_http_url) if scorer is None else scorer
    load = LiveRiskLoad(workspace.connection, redis_client, model)
    try:
        started = time.perf_counter()
        await load.one_round()
        print(READY, flush=True)
        while not stop.is_set():
            await asyncio.sleep(config.live_account_risk_pause_seconds)
            await load.one_round()
        stats_path.write_bytes(orjson.dumps(load.stats(time.perf_counter() - started), option=orjson.OPT_INDENT_2))
    finally:
        load.forget()
        redis_client.close()
        await cleanup_workspace(workspace)


def main() -> None:
    """Runs the load until standard input is closed."""
    parser = argparse.ArgumentParser(description="Keep live account risk busy during a latency benchmark.")
    parser.add_argument("--stats", type=Path, required=True, help="Where to write the numbers when it stops.")
    args = parser.parse_args()
    stop = threading.Event()

    def wait_for_the_end() -> None:
        """Reads standard input until the starting process closes it."""
        sys.stdin.read()
        stop.set()

    threading.Thread(target=wait_for_the_end, daemon=True).start()
    asyncio.run(run_load(stop, args.stats))


if __name__ == "__main__":
    main()
