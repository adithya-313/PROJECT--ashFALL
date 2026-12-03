# File: api/v1/console_stream.py
# Purpose: The live decision stream (/v1/console/{bank}/stream) as Server-Sent Events.
#
# What this file is for, in plain English:
#   The console can watch a bank's decisions arrive in real time. This module holds the async generator that
#   polls the database for new decision rows and yields them as SSE events. It never holds a connection between
#   polls: each poll opens a short bank-scoped transaction, reads at most 200 new rows, yields them, and closes
#   the connection before sleeping. A stop event (set on client disconnect or app shutdown) ends the generator
#   within one poll.
#
# Event shape: "id: <row id>", "event: decision", "data: <JSON of the same item as the decisions list>".
# A comment line ": keep-alive" is emitted at most every 15 seconds so proxies keep the connection open.

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

import asyncpg
import orjson

from api.v1.bank_scope import bank_scoped_transaction
from api.v1.console_service import DECISION_COLUMNS, DECISION_FROM, decision_summary_from_row

#: How long the stream waits between polls. Twice a second is fast enough for a human watching the console,
#: and slow enough not to hammer the database on an idle screen.
POLL_SECONDS: float = 0.5

#: How long the stream may stay silent before it emits a ": keep-alive" comment. Proxies and browsers drop an idle
#: connection, so the comment proves the stream is still alive without sending a decision event.
KEEPALIVE_SECONDS: float = 15.0


async def decision_events(
    pool: asyncpg.Pool,
    bank_id: str,
    after_id: int | None,
    poll_seconds: float,
    stop: asyncio.Event,
) -> AsyncIterator[str]:
    """WHAT: Yields SSE-formatted decision events for one bank.

    WHY: The console needs to see decisions as they are stored. Polling with short transactions keeps the
    connection free between polls and lets PostgreSQL RLS do the bank isolation on every read.

    Args:
        pool: The connection pool to read from.
        bank_id: The bank whose decisions are streamed.
        after_id: Only decisions with an id greater than this are yielded. None (or 0) starts from the
            beginning; the route passes the newest id when the client asks for no history.
        poll_seconds: How long to wait between polls.
        stop: Set this to end the generator; it is checked between and during polls.

    Yields:
        SSE-formatted strings: one event per decision, plus an occasional ": keep-alive" comment.
    """
    current_after: int | None = after_id
    last_keepalive: float = time.monotonic()
    while not stop.is_set():
        rows: list[asyncpg.Record] = []
        async with pool.acquire() as connection:
            async with bank_scoped_transaction(connection, bank_id) as scoped:
                rows = await scoped.fetch(
                    "SELECT d.id, " + DECISION_COLUMNS + DECISION_FROM
                    + " WHERE d.bank_id = $1 AND d.id > $2 ORDER BY d.id ASC LIMIT 200",
                    bank_id,
                    current_after if current_after is not None else 0,
                )
        for row in rows:
            item = decision_summary_from_row(row)
            data = orjson.dumps(item.model_dump(mode="json")).decode("utf-8")
            yield f"id: {row['id']}\nevent: decision\ndata: {data}\n\n"
            current_after = row["id"]
        now = time.monotonic()
        if now - last_keepalive >= KEEPALIVE_SECONDS:
            yield ": keep-alive\n\n"
            last_keepalive = now
        try:
            await asyncio.wait_for(stop.wait(), timeout=poll_seconds)
        except asyncio.TimeoutError:
            pass
