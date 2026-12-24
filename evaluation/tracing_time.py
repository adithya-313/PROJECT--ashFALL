# File: scripts/measure_tracing_time.py
# Purpose: Measure how long the money tracer needs for one trace on this computer, with ten simulated worlds in
#          Postgres. The worlds are SIMULATED; the times are real and belong to the computer that ran the script.
"""
WHAT: Ten finished worlds of the training split are stored in one throwaway schema the way the bank feed stores them.
Random payments between people are then traced through the real path: start the trace, walk the ledger with queries
scoped to one bank, store the result. Each stored result is compared with the same walk over the feed in memory, so a
fast but wrong tracer cannot give a good number.

HOW:  python scripts/measure_tracing_time.py --computer "author's laptop" --out reports/level_23/tracing_time.json
      Postgres must run. Nothing outside the throwaway schema is touched.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import random
import sys
import time
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import asyncpg  # noqa: E402
import numpy as np  # noqa: E402

from decisions.money_trace import Amounts, TracePolicy, TraceSeed, load_trace_policy, walk_money  # noqa: E402
from decisions.trace_ledger import Disputed  # noqa: E402
from decisions.trace_store import bank_session, load_trace, run_trace, start_trace, trace_document  # noqa: E402
from evaluation.ledger_in_memory import MemoryLedger, ledgers_from_feed  # noqa: E402
from scripts.build_level_16_datasets import plan_blocks  # noqa: E402
from showcase.isolation import cleanup_workspace, create_workspace  # noqa: E402
from world.bank_feed import BankFeed, BankFeedPaymentSide, project_run  # noqa: E402
from world.label_builder import build_label_events  # noqa: E402
from world.sampled_world import run_sampled_world  # noqa: E402
from world.world_configs import read_world_configs  # noqa: E402
from world.world_sampler import load_sampler_config  # noqa: E402

PAYMENT_COLUMNS: tuple[str, ...] = (
    "source", "account_id", "amount", "payment_id", "bank_id", "side", "counterparty_bank_id", "amount_paise",
    "event_time", "status", "failure_domain", "payee_type", "balance_after_paise",
)
WITHDRAWAL_COLUMNS: tuple[str, ...] = (
    "bank_id", "withdrawal_id", "account_id", "channel", "amount_paise", "status", "failure_domain", "event_time",
    "balance_after_paise",
)
SAMPLE_SEED: int = 23


def make_worlds(count: int) -> list[BankFeed]:
    """The first training worlds of the Level 16 plan, as the banks see them."""
    sampler = load_sampler_config()
    specs = plan_blocks({"training": [0]}, 1, sampler, read_world_configs().world_ranges)["training"][:count]
    feeds = []
    for spec in specs:
        output = run_sampled_world(spec, "small", None, sampler, "level-23-timing")
        feeds.append(project_run(output, build_label_events(output)))
    return feeds


async def store_feeds(connection: asyncpg.Connection, feeds: list[BankFeed]) -> int:
    """Copies every row of every bank into the schema and returns the number of rows."""
    sides = [side for feed in feeds for rows in feed.payments_by_bank.values() for side in rows]
    withdrawals = [row for feed in feeds for rows in feed.withdrawals_by_bank.values() for row in rows]
    await connection.copy_records_to_table(
        "transactions", columns=PAYMENT_COLUMNS,
        records=[
            ("world", side.account_id, Decimal(side.amount_paise) / 100, side.payment_id, side.bank_id, side.side,
             side.counterparty_bank_id, side.amount_paise, side.event_time, side.status, side.failure_domain,
             side.payee_type, side.balance_after_paise)
            for side in sides
        ],
    )
    await connection.copy_records_to_table(
        "bank_withdrawals", columns=WITHDRAWAL_COLUMNS,
        records=[tuple(getattr(row, name) for name in WITHDRAWAL_COLUMNS) for row in withdrawals],
    )
    # Postgres plans its queries from statistics; a running bank has them, a table filled a second ago does not.
    await connection.execute("ANALYZE transactions")
    await connection.execute("ANALYZE bank_withdrawals")
    return len(sides) + len(withdrawals)


async def expected_document(
    ledgers: dict[str, MemoryLedger], payment: BankFeedPaymentSide, as_of: datetime, policy: TracePolicy
) -> dict[str, Any]:
    """The same trace over the feed in memory. The payer is the victim, and is known when it has the same bank."""
    rows = ledgers[payment.bank_id].rows[payment.account_id]
    payer = next(row.other_account for row in rows if row.ref == payment.payment_id)
    victims = frozenset() if payer is None else frozenset({payer})
    amounts = Amounts(payment.amount_paise, payment.amount_paise)
    seed = TraceSeed(payment.payment_id, payment.event_time, payment.amount_paise, amounts, payer, payment.account_id,
                     payment.bank_id)
    result = await walk_money(ledgers[payment.bank_id].at(as_of), payment.bank_id, [seed], policy, victims)
    return trace_document(result, policy)


def is_same_trace(stored: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Compares two traces in everything but the way times are written: Postgres gives UTC, the feed has IST."""

    def comparable(document: dict[str, Any]) -> dict[str, Any]:
        """The document with every time as a moment, so the zone it is written in does not matter."""
        times = {"at", "first_traced_at", "last_traced_at"}

        def rows(name: str) -> list[dict[str, Any]]:
            """The accounts or the hops with comparable times."""
            return [
                {key: datetime.fromisoformat(value) if key in times else value for key, value in row.items()}
                for row in document[name]
            ]

        return {**document, "accounts": rows("accounts"), "hops": rows("hops")}

    # The stored document also lists what was done about the money. This script asks for nothing to be done.
    return comparable({key: stored[key] for key in expected}) == comparable(expected)


async def measure(feeds: list[BankFeed], traces: int, days: int) -> dict[str, Any]:
    """Traces random payments, each as if the victim complained some days later, and returns the times."""
    policy = load_trace_policy()
    ledgers: dict[str, dict[str, MemoryLedger]] = {}
    payments: list[BankFeedPaymentSide] = []
    for feed in feeds:
        rows = [side for sides in feed.payments_by_bank.values() for side in sides]
        ledgers[rows[0].payment_id.split("-")[0]] = ledgers_from_feed(feed)
        last = max(side.event_time for side in rows)
        payments += [
            side for side in rows
            if side.side == "credit" and side.status == "success" and side.payee_type == "person"
            and side.event_time + timedelta(days=days) <= last
        ]
    chosen = random.Random(SAMPLE_SEED).sample(payments, min(traces, len(payments)))
    workspace = await create_workspace()
    milliseconds: list[float] = []
    hops: list[int] = []
    different = 0
    try:
        row_count = await store_feeds(workspace.connection, feeds)
        async with asyncpg.create_pool(
            workspace.dsn, min_size=1, max_size=1, server_settings={"search_path": workspace.schema_name}
        ) as pool:
            for number, payment in enumerate(chosen):
                run_id = payment.payment_id.split("-")[0]
                as_of = payment.event_time + timedelta(days=days)
                session = bank_session(pool, payment.bank_id)
                started = time.perf_counter()
                async with session() as connection:
                    trace_id = await start_trace(connection, run_id, payment.bank_id, f"{run_id}-t{number}",
                                                 [Disputed(payment.payment_id)], as_of)
                await run_trace(session, payment.bank_id, trace_id, policy)
                milliseconds.append((time.perf_counter() - started) * 1000)
                async with session() as connection:
                    stored = await load_trace(connection, payment.bank_id, trace_id)
                expected = await expected_document(ledgers[run_id], payment, as_of, policy)
                if stored is None or stored.result is None or not is_same_trace(stored.result, expected):
                    different += 1
                hops.append(len(expected["hops"]))
    finally:
        await cleanup_workspace(workspace)
    p50, p95 = (round(float(value), 1) for value in np.percentile(milliseconds, [50, 95]))
    return {
        "worlds": len(feeds),
        "ledger_rows": row_count,
        "traces": len(chosen),
        "days_between_payment_and_complaint": days,
        "p50_ms": p50,
        "p95_ms": p95,
        "max_ms": round(max(milliseconds), 1),
        "most_hops": max(hops),
        "traces_that_differ_from_the_feed": different,
    }


def main() -> int:
    """Measures, writes the JSON file, and fails when a stored trace is not the one the feed gives."""
    parser = argparse.ArgumentParser(description="Time the money tracer on SIMULATED worlds.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--computer", required=True, help="which computer this is, for example: author's laptop")
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--traces", type=int, default=500)
    parser.add_argument("--days", type=int, default=7)
    arguments = parser.parse_args()
    times = asyncio.run(measure(make_worlds(arguments.worlds), arguments.traces, arguments.days))
    document = {"simulated_worlds": True, "computer": arguments.computer, "system": platform.platform(), **times}
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(document))
    return 1 if times["traces_that_differ_from_the_feed"] else 0


if __name__ == "__main__":
    sys.exit(main())
