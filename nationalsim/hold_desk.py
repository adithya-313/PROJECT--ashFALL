"""
nationalsim/hold_desk.py

The part of the mock national system that carries hold requests between banks for the money tracer (Level 23), and
carries the answers back.

What crosses between two banks: the complaint, the payment that brought the money, how much of that payment is the
victim's, and later how much was held. No account number crosses. The sending bank does not know the receiver's
account anyway, only a UPI name, and the receiving bank finds its own account from the payment.

Both kinds of message are rows of national_outbox under the topic hold.requests. A row is staged by a bank in the
same transaction as the trace it belongs to, so a request exists if and only if its trace does. Each message has an
event id made from the payment. write_event would otherwise use the complaint, and a trace that sends several
requests for one complaint would lose all but the first.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta
from typing import Any

import asyncpg

from core.event_clock import IST
from nationalsim.national_outbox import write_event

__all__ = ["ANSWER", "REQUEST", "Deliver", "Latency", "carry_messages", "stage_message"]

HOLD_TOPIC: str = "hold.requests"
REQUEST: str = "request"
ANSWER: str = "answer"
MISSED: str = "missed"

#: Hands one message to a bank: (bank_id, run_id, message, the moment it arrives).
Deliver = Callable[[str, str, dict[str, Any], datetime], Awaitable[None]]
#: How many minutes a request takes, or None when the receiving bank never acts on it (Level 13, issue N3).
Latency = Callable[[dict[str, Any]], int | None]


async def stage_message(
    connection: asyncpg.Connection, run_id: str, kind: str, message: dict[str, Any], sent_at: datetime
) -> uuid.UUID:
    """
    Stages one message for the bank named in message["to_bank_id"].

    Args:
        connection: The bank's open transaction.
        run_id: The simulation run.
        kind: REQUEST or ANSWER.
        message: from_bank_id, to_bank_id, complaint_id, payment_id and the amounts of this kind of message.
        sent_at: Event time of sending, in any timezone. The message carries it in IST, as the contract asks.

    Returns:
        The event id. Staging the same request or answer again returns the same id and adds no row.
    """
    if kind not in (REQUEST, ANSWER):
        raise ValueError(f"unknown hold message kind {kind!r}")
    name = ":".join((run_id, kind, message["from_bank_id"], message["complaint_id"], message["payment_id"]))
    event_id = uuid.uuid5(uuid.NAMESPACE_DNS, name)
    sent_at_ist = sent_at.astimezone(IST).isoformat()
    envelope = {
        "event_id": str(event_id),
        "occurred_at": sent_at_ist,
        "data": {"message": kind, "sent_at": sent_at_ist, **message},
    }
    return await write_event(connection, HOLD_TOPIC, run_id, message["to_bank_id"], envelope)


async def carry_messages(
    connection: asyncpg.Connection, deliver: Deliver, latency: Latency, batch_size: int = 100
) -> int:
    """
    Carries the waiting messages, oldest first, and marks each one as done after its bank has taken it.

    A request takes latency(message) minutes. When latency says the bank never acts, the sender gets the answer
    "missed" and nothing reaches the other bank. An answer needs no time. When this process stops after a delivery
    but before the mark, the message is delivered again; both banks ignore a message they already have.

    Args:
        connection: A connection with the national system's own rights, not a bank's.
        deliver: Hands a message to its bank. An error it raises stops the batch, and that message stays waiting.
        latency: The delay of one request.
        batch_size: The most messages carried in one call.

    Returns:
        How many messages were carried. Rows of the topic that are not tracer messages (Level 13) are not touched.
    """
    async with connection.transaction():
        rows = await connection.fetch(
            """
            SELECT id, run_id, payload FROM national_outbox
            WHERE processed_at IS NULL AND topic = $1 AND payload->'data'->>'message' = ANY($2::text[])
            ORDER BY id LIMIT $3
            FOR UPDATE SKIP LOCKED
            """,
            HOLD_TOPIC,
            [REQUEST, ANSWER],
            batch_size,
        )
        for row in rows:
            message = json.loads(row["payload"])["data"]
            await _carry_one(connection, row["run_id"], message, deliver, latency)
            await connection.execute("UPDATE national_outbox SET processed_at = now() WHERE id = $1", row["id"])
    return len(rows)


async def _carry_one(
    connection: asyncpg.Connection, run_id: str, message: dict[str, Any], deliver: Deliver, latency: Latency
) -> None:
    """Delivers one message, or answers "missed" in the place of a bank that never acts."""
    sent_at = datetime.fromisoformat(message["sent_at"])
    if message["message"] == ANSWER:
        await deliver(message["to_bank_id"], run_id, message, sent_at)
        return
    minutes = latency(message)
    if minutes is not None:
        await deliver(message["to_bank_id"], run_id, message, sent_at + timedelta(minutes=minutes))
        return
    answer = {
        "from_bank_id": message["to_bank_id"],
        "to_bank_id": message["from_bank_id"],
        "complaint_id": message["complaint_id"],
        "payment_id": message["payment_id"],
        "outcome": MISSED,
        "held_paise": 0,
    }
    await stage_message(connection, run_id, ANSWER, answer, sent_at)
