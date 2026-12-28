# File: benchmarks/in_process_mode.py
# Purpose: How many payments per second go through the bank code with and without HTTP, and what row-level security
#          costs (Level 24b, issue X7).
"""
Two questions
    1. Replays and dataset builds do not send their payments over HTTP. They call the same functions directly, which
       is called "in-process". How much faster is that?
    2. Every database statement of a bank runs under row-level security: Postgres itself hides the rows of the other
       banks. What does that protection cost?

How
    The same payment is sent in three ways, one payment after the other, never two at once:
        over_http                     signed request, network, API process
        in_process                    the same functions, called directly
        in_process_without_isolation  as before, but the database statements run as the owner, whom the rules of
                                      row-level security do not bind. It exists only in this file, to have something
                                      to compare with, and it is never offered as a setting
    One payment is one decision and its two sides (debit and credit) afterwards.
    The ways take turns in short blocks. If the machine slows down for a while, it slows down all three.

Read this before quoting a number
    The result is a pace, not a waiting time (latency). In-process there is no network and no signature, the national
    registry answers from memory as in a replay, and the model is asked without a time limit. A customer never gets an
    answer that way. The waiting time of a customer is measured by benchmarks/load_run.py.

How it is started
    benchmarks/load_run.py starts it inside the API's own container image, next to the running API, with the same
    settings. The API key comes in the environment variable LOAD_API_KEY.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import sys
import time
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import asyncpg
import httpx
import orjson
import redis

from api.v1 import bank_service
from api.v1.bank_clients import SignedHttpBankClient
from api.v1.bank_service import InProcessBankClient
from core.config import config
from core.event_clock import WallClock
from decisions.payment_calibration import load_payment_calibrator
from decisions.payment_scorer import PaymentScorer, load_payment_serving_settings
from features.registry_screening import FakeRegistryScreener

__all__ = ["RESULT_MARK", "WAYS", "keep_pace", "main", "measure_ways", "summarise"]

BANK = "bank_0"
ACCOUNTS = 400
WAYS = ("over_http", "in_process", "in_process_without_isolation")

#: The last line of the output starts with this, so that the caller finds it among the log lines.
RESULT_MARK = "IN_PROCESS_RESULT "

#: Sends one payment, given its number.
SendPayment = Callable[[int], Awaitable[None]]


@asynccontextmanager
async def owner_transaction(connection: asyncpg.Connection, bank_id: str) -> AsyncIterator[asyncpg.Connection]:
    """
    Stands in for bank_scoped_transaction: a transaction as well, but the role is not changed, so the connection stays
    the owner of the tables and Postgres applies no row rules to it.
    """
    async with connection.transaction():
        yield connection


def _payment(run_id: str, number: int) -> tuple[bytes, bytes, bytes]:
    """The three request bodies of one payment: the decision, the debit side and the credit side."""
    sender, receiver = f"acc_load_{number % ACCOUNTS}", f"acc_load_{(number + 1) % ACCOUNTS}"
    now = datetime.now(timezone.utc).isoformat()
    amount = 1000 + number
    decision = {
        "payment_id": f"{run_id}-{uuid.uuid4().hex}", "sender_account_id": sender, "receiver_bank_id": BANK,
        "receiver_vpa": receiver, "amount_paise": amount, "event_time": now, "channel": "upi_app",
        "payee_type": "person",
    }
    both = {
        "payment_id": f"{run_id}-{uuid.uuid4().hex}", "event_time": now, "amount_paise": amount,
        "sender_bank_id": BANK, "receiver_bank_id": BANK, "counterparty_bank_id": BANK, "status": "success",
        "payee_type": "person", "channel": "upi_app", "balance_after_paise": 1_000_000,
    }
    return (
        orjson.dumps(decision), orjson.dumps({**both, "side": "debit", "account_id": sender}),
        orjson.dumps({**both, "side": "credit", "account_id": receiver}),
    )


@dataclass
class Answers:
    """Who decided the payments of one way: by_model counts the model, by_rules counts each reason the rules had."""

    by_model: int = 0
    by_rules: Counter[str] = field(default_factory=Counter)


def judge_answers(answers: dict[str, Answers], share: float) -> dict[str, dict[str, int]]:
    """
    Returns the answers by rules per way, and raises RuntimeError when the model made too few decisions of one way.

    The rules need no model and answer faster, so a way with many of them would look better than it is. A single one
    among hundreds changes no median: over HTTP the registry misses its time limit now and then. So the same share
    counts as in the load test (judgement.model_share_min in config/load_test.yaml).
    Example with a share of 0.99: 2 of 500 by rules are listed; 10 of 500 stop the comparison.
    """
    for way, given in answers.items():
        total = given.by_model + given.by_rules.total()
        if given.by_model < share * total:
            raise RuntimeError(
                f"{way}: the model made only {given.by_model} of {total} decisions; the rules' reasons: "
                f"{dict(given.by_rules)}"
            )
    return {way: dict(given.by_rules) for way, given in answers.items()}


def _sender(client: Any, run_id: str, answers: Answers) -> SendPayment:
    """
    A function that sends one whole payment through this client and notes in `answers` who decided it.
    Both clients raise when a request is refused.
    """

    async def send(number: int) -> None:
        decision, debit, credit = _payment(run_id, number)
        answer = await client.post("/v1/decisions", decision, uuid.uuid4().hex)
        body = answer.body if isinstance(answer.body, dict) else orjson.loads(answer.body)
        if body["decision_path"] == "model":
            answers.by_model += 1
        else:
            answers.by_rules[body["fallback_reason"]] += 1
        for side in (debit, credit):
            await client.post("/v1/transactions", side, uuid.uuid4().hex)

    return send


async def measure_ways(ways: dict[str, SendPayment], blocks: int, per_block: int) -> dict[str, list[float]]:
    """
    Sends blocks of payments, the ways taking turns, and returns the seconds of every block.
    Example with 2 blocks: over_http, in_process, without, over_http, in_process, without.
    """
    seconds: dict[str, list[float]] = {name: [] for name in ways}
    number = 0
    for _ in range(blocks):
        for name, send in ways.items():
            begin = time.perf_counter()
            for _ in range(per_block):
                await send(number)
                number += 1
            seconds[name].append(time.perf_counter() - begin)
    return seconds


async def keep_pace(send: SendPayment, per_second: int, seconds: int) -> dict[str, Any]:
    """
    Sends payments at a fixed pace, one after the other, and says whether the pace was kept.

    Payment n is due at n / per_second. When the one before took too long, the next starts late; `most_behind_s` is
    the worst delay. The pace counts as kept when that was never a whole second.
    """
    begin = time.perf_counter()
    most_behind = 0.0
    for number in range(per_second * seconds):
        ahead = begin + number / per_second - time.perf_counter()
        most_behind = max(most_behind, -ahead)
        await asyncio.sleep(max(ahead, 0))
        await send(number)
    return {"payments": per_second * seconds, "most_behind_s": round(most_behind, 3), "kept": most_behind < 1}


def summarise(seconds: dict[str, list[float]], per_block: int) -> dict[str, Any]:
    """
    Turns the block times into the answers. The middle block (median) counts, so one disturbed block changes nothing.

    Example: blocks of 50 payments took 2.0 s over HTTP, 1.0 s in-process and 0.9 s without isolation
        -> 25, 50 and 55.6 payments per second; in-process is 2 times as fast; isolation costs 2 ms per payment.
    """
    middle = {name: statistics.median(values) for name, values in seconds.items()}
    isolation_seconds = middle["in_process"] - middle["in_process_without_isolation"]
    return {
        "payments_per_second": {name: round(per_block / value, 1) for name, value in middle.items()},
        "in_process_times_as_fast": round(middle["over_http"] / middle["in_process"], 2),
        "isolation_cost_ms_per_payment": round(isolation_seconds / per_block * 1000, 2),
        "isolation_share_of_the_work": round(isolation_seconds / middle["in_process"], 3),
        "block_seconds": {name: [round(value, 3) for value in values] for name, values in seconds.items()},
    }


async def run(
    run_id: str, api_url: str, share: float, blocks: int, per_block: int, pace: int, pace_seconds: int
) -> dict[str, Any]:
    """Builds the clients, warms them up and measures. `share`: see judge_answers."""
    # The file names the address for programs on the laptop itself (localhost:8003). In this container localhost is
    # the container, so the address comes from TRITON_HTTP_URL, exactly as api/v1/decision_scoring.py does it.
    if config.triton_http_url is None:
        raise RuntimeError("TRITON_HTTP_URL is not set, so this container does not know where the model server is")
    settings = replace(load_payment_serving_settings(), triton_http_url=config.triton_http_url)
    scorer = PaymentScorer(settings, enforce_latency_limits=False)
    pool = await asyncpg.create_pool(dsn=config.database_url, min_size=1, max_size=2)
    redis_client = redis.Redis.from_url(config.redis_url)
    answers = {name: Answers() for name in WAYS}
    in_process_client = InProcessBankClient(
        pool, BANK, WallClock(), redis_client=redis_client, screener=FakeRegistryScreener(),
        payment_scorer=scorer, decision_feature_logging=True,
        payment_calibrator=load_payment_calibrator(Path(settings.calibrator_path), settings.calibrator_sha256),
    )
    in_process = _sender(in_process_client, run_id, answers[WAYS[1]])
    not_isolated = _sender(in_process_client, run_id, answers[WAYS[2]])

    async def without_isolation(number: int) -> None:
        """One payment while the bank code opens owner transactions. The patch ends with the payment."""
        with patch.object(bank_service, "bank_scoped_transaction", owner_transaction):
            await not_isolated(number)

    try:
        async with httpx.AsyncClient(base_url=api_url, timeout=30) as http:
            http_client = SignedHttpBankClient(http, BANK, os.environ["LOAD_API_KEY"], WallClock())
            over_http = _sender(http_client, run_id, answers[WAYS[0]])
            ways = dict(zip(WAYS, (over_http, in_process, without_isolation)))
            # One block that is not counted: connections are opened and the model is asked for the first time.
            await measure_ways(ways, 1, per_block)
            result = summarise(await measure_ways(ways, blocks, per_block), per_block)
            result["at_the_pace_of_the_festival"] = {
                "payments_per_second": pace, **await keep_pace(in_process, pace, pace_seconds)
            }
            result["decided_by_rules"] = judge_answers(answers, share)
    finally:
        await scorer.close()
        await pool.close()
        redis_client.close()
    return {"what_this_is": "a pace, never a waiting time; see the file's explanation", "blocks": blocks,
            "payments_per_block": per_block, **result}


def read_arguments(words: list[str]) -> argparse.Namespace:
    """The words behind "python -m benchmarks.in_process_mode", as named values."""
    parser = argparse.ArgumentParser(description="Payments per second with and without HTTP and row-level security")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--api-url", required=True)
    # Passed in, because config/load_test.yaml is not part of the API's image, in which this program runs.
    parser.add_argument("--model-share-min", type=float, required=True)
    parser.add_argument("--blocks", type=int, default=9)
    parser.add_argument("--per-block", type=int, default=50)
    parser.add_argument("--pace", type=int, default=4, help="payments per second of the paced part")
    parser.add_argument("--pace-seconds", type=int, default=30)
    return parser.parse_args(words)


def main() -> int:
    """Reads the command line, measures and prints the result as the last line."""
    given = read_arguments(sys.argv[1:])
    result = asyncio.run(
        run(
            given.run_id, given.api_url, given.model_share_min, given.blocks, given.per_block, given.pace,
            given.pace_seconds,
        )
    )
    print(RESULT_MARK + orjson.dumps(result).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
