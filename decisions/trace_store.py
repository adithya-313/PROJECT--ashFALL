# File: decisions/trace_store.py
# Purpose: Start, run, resume and read the money traces of one bank (tables traces and trace_holds, migration 0027).
"""
What this file does
    start_trace writes down what has to be traced. run_trace walks the ledger and stores the answer. They are two
    steps on purpose: the first is quick and happens with the complaint itself, so a complaint can never be accepted
    and then forgotten; the second may take longer, may lose its connection, and may simply be run again.

What happens when the connection drops
    The walk only reads. Its result, the hold requests and the lien proposals are written in ONE transaction at the
    end, while the trace row is locked. So after a dropped connection either everything of a trace is stored or
    nothing is, and a second run finds either a finished trace, which it leaves alone, or an unfinished one, which it
    walks again at the same moment as before. No hold can be sent twice.

The four states
    running       written down, not finished
    interrupted   an attempt lost its connection; resume_traces will run it again
    complete      the result is final
    failed        the bank's rows did not add up, with the reason. It is only run again when asked (retry_failed),
                  because nothing changes until the bank sends the missing row
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import asyncpg
import orjson

from api.v1.bank_scope import bank_scoped_transaction
from decisions.money_trace import Amounts, LedgerGap, TracePolicy, TraceResult, walk_money
from decisions.trace_ledger import Disputed, StoredLedger

__all__ = [
    "BankSession",
    "COMPLETE",
    "FAILED",
    "FROM_COMPLAINT",
    "FROM_HOLD_REQUEST",
    "INTERRUPTED",
    "RUNNING",
    "StoredTrace",
    "TraceFollowUp",
    "bank_session",
    "load_trace",
    "resume_traces",
    "run_trace",
    "start_trace",
    "trace_document",
]

FROM_COMPLAINT: str = "complaint"
FROM_HOLD_REQUEST: str = "hold_request"

RUNNING: str = "running"
INTERRUPTED: str = "interrupted"
COMPLETE: str = "complete"
FAILED: str = "failed"
UNFINISHED: tuple[str, ...] = (RUNNING, INTERRUPTED)

#: What asyncpg and the network raise when a connection is lost, as opposed to a wrong query. InternalClientError is
#: what asyncpg raises when the connection ends in the moment a query starts.
CONNECTION_ERRORS: tuple[type[Exception], ...] = (
    asyncpg.PostgresConnectionError,
    asyncpg.InterfaceError,
    asyncpg.InternalClientError,
    asyncpg.AdminShutdownError,
    OSError,
    asyncio.TimeoutError,
)

#: Opens one transaction scoped to the bank; bank_session makes one from a pool.
BankSession = Callable[[], AbstractAsyncContextManager[asyncpg.Connection]]


def bank_session(pool: asyncpg.Pool, bank_id: str) -> BankSession:
    """Opens transactions with the rights of one bank on connections of the pool."""

    @asynccontextmanager
    async def session() -> AsyncIterator[asyncpg.Connection]:
        """One transaction; a broken connection is dropped by the pool, so the next one is fresh."""
        async with pool.acquire() as connection, bank_scoped_transaction(connection, bank_id) as scoped:
            yield scoped

    return session


@dataclass(frozen=True)
class StoredTrace:
    """One row of traces, with its JSON already read. result is None until the trace is complete."""

    trace_id: int
    run_id: str
    bank_id: str
    complaint_id: str
    origin: str
    origin_ref: str
    from_bank_id: str | None
    disputed: tuple[Disputed, ...]
    as_of: datetime
    status: str
    attempts: int
    failure_reason: str | None
    result: dict[str, Any] | None


#: Work that belongs to a finished trace: it runs inside the transaction that stores the result, and what it returns
#: is stored as the result's "actions" entry.
TraceFollowUp = Callable[[asyncpg.Connection, StoredTrace, TraceResult], Awaitable[dict[str, Any]]]


def _amounts_document(amounts: Amounts) -> dict[str, int]:
    """One amount as it is stored: always both rules."""
    return {"fifo_paise": amounts.fifo, "proportional_paise": amounts.proportional}


def _amounts_from(document: dict[str, int]) -> Amounts:
    """The opposite of _amounts_document."""
    return Amounts(document["fifo_paise"], document["proportional_paise"])


def trace_document(result: TraceResult, policy: TracePolicy) -> dict[str, Any]:
    """
    Purpose:
        The JSON document of a finished trace. Every amount is kept under both rules, so a reader who switches rules
        only picks other stored numbers and never calculates one.
    """
    return {
        "hold_rule": policy.hold_rule,
        "disputed": _amounts_document(result.disputed),
        "present": _amounts_document(result.present),
        "stopped": {kind: _amounts_document(amounts) for kind, amounts in result.stopped.items()},
        "accounts": [
            {
                "rank": rank,
                "account_id": account.account_id,
                "account_type": account.account_type,
                "depth": account.depth,
                "received": _amounts_document(account.received),
                "present": _amounts_document(account.present),
                "balance_paise": account.balance_paise,
                "first_traced_at": account.first_traced_at.isoformat(),
                "last_traced_at": account.last_traced_at.isoformat(),
            }
            for rank, account in enumerate(result.accounts, start=1)
        ],
        "hops": [
            {
                "ref": hop.ref,
                "at": hop.at.isoformat(),
                "depth": hop.depth,
                "kind": hop.kind,
                "from_account": hop.from_account,
                "to_account": hop.to_account,
                "to_bank_id": hop.to_bank_id,
                "amount_paise": hop.amount_paise,
                "traced": _amounts_document(hop.traced),
                "note": hop.note,
            }
            for hop in result.hops
        ],
    }


async def start_trace(
    connection: asyncpg.Connection,
    run_id: str,
    bank_id: str,
    complaint_id: str,
    disputed: Sequence[Disputed],
    as_of: datetime,
    from_bank_id: str | None = None,
) -> int:
    """
    Purpose:
        Writes down that a complaint has to be traced, and returns the trace's id.

    Inputs:
        connection: An open connection, scoped to the bank by the caller.
        run_id, bank_id, complaint_id: Which complaint, of which bank and run.
        disputed: The payments the walk starts from.
        as_of: The moment the trace looks at: when the complaint or the hold request arrived, in event time.
        from_bank_id: The bank whose hold request this is, or None for the bank's own complaint. A hold request
            names exactly one payment.

    Returns:
        The new id, or the id of the trace that already exists for the same origin; that one is not changed.

    Side effects / errors:
        Writes at most one row. Raises ValueError without a payment, for a hold request with more than one, or for a
        time without a timezone.
    """
    if not disputed:
        raise ValueError("a trace needs at least one disputed payment")
    if from_bank_id is not None and len(disputed) != 1:
        raise ValueError(f"a hold request names one payment, got {len(disputed)}")
    if as_of.utcoffset() is None:
        raise ValueError(f"as_of must include a timezone, got {as_of!r}")
    seeds = [
        {
            "payment_id": payment.payment_id,
            "traced": None if payment.traced is None else _amounts_document(payment.traced),
            "depth": payment.depth,
        }
        for payment in disputed
    ]
    origin = FROM_COMPLAINT if from_bank_id is None else FROM_HOLD_REQUEST
    origin_ref = "" if from_bank_id is None else disputed[0].payment_id
    key = (run_id, bank_id, complaint_id, origin, origin_ref)
    await connection.execute(
        """
        INSERT INTO traces (run_id, bank_id, complaint_id, origin, origin_ref, seeds, as_of, from_bank_id)
        VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8)
        ON CONFLICT (run_id, bank_id, complaint_id, origin, origin_ref) DO NOTHING
        """,
        *key,
        orjson.dumps(seeds).decode(),
        as_of,
        from_bank_id,
    )
    trace_id: int = await connection.fetchval(
        """
        SELECT id FROM traces
        WHERE run_id = $1 AND bank_id = $2 AND complaint_id = $3 AND origin = $4 AND origin_ref = $5
        """,
        *key,
    )
    return trace_id


async def load_trace(
    connection: asyncpg.Connection, bank_id: str, trace_id: int, lock: bool = False
) -> StoredTrace | None:
    """Reads one trace of the bank, or None. With lock the row stays locked until the transaction ends."""
    row = await connection.fetchrow(
        "SELECT * FROM traces WHERE bank_id = $1 AND id = $2" + (" FOR UPDATE" if lock else ""), bank_id, trace_id
    )
    if row is None:
        return None
    disputed = tuple(
        Disputed(
            payment_id=seed["payment_id"],
            traced=None if seed["traced"] is None else _amounts_from(seed["traced"]),
            depth=seed["depth"],
        )
        for seed in orjson.loads(row["seeds"])
    )
    return StoredTrace(
        trace_id=row["id"],
        run_id=row["run_id"],
        bank_id=row["bank_id"],
        complaint_id=row["complaint_id"],
        origin=row["origin"],
        origin_ref=row["origin_ref"],
        from_bank_id=row["from_bank_id"],
        disputed=disputed,
        as_of=row["as_of"],
        status=row["status"],
        attempts=row["attempts"],
        failure_reason=row["failure_reason"],
        result=None if row["result"] is None else orjson.loads(row["result"]),
    )


async def run_trace(
    session: BankSession,
    bank_id: str,
    trace_id: int,
    policy: TracePolicy,
    follow_up: TraceFollowUp | None = None,
    retry_failed: bool = False,
) -> str:
    """
    Purpose:
        Walks one trace and stores its result. Safe to call again at any time.

    Inputs:
        session: Opens a transaction scoped to the bank.
        bank_id, trace_id: The trace.
        policy: The hold rule and the limits.
        follow_up: Work to do in the same transaction as the result, for example to send the hold requests.
        retry_failed: Also run a failed trace, for example after the bank sent a row that was missing.

    Key logic:
        1. Count the attempt, so a trace that never ends can be seen.
        2. Walk the ledger as it stood at the trace's moment. Nothing is written meanwhile.
        3. In one transaction: lock the row, look again whether somebody else finished it, run follow_up, and store
           the result.

    Returns:
        The state the trace is in now.

    Side effects / errors:
        Raises LookupError for an unknown trace. Rows that do not add up make the trace "failed". A lost connection
        makes it "interrupted", or leaves it "running" when even that cannot be written; both are resumed. Any other
        error is a defect: the trace is marked as failed, so it cannot stop the ones behind it, and the error is
        raised.
    """
    try:
        async with session() as connection:
            trace = await load_trace(connection, bank_id, trace_id)
            if trace is None:
                raise LookupError(f"bank {bank_id} has no trace {trace_id}")
            if trace.status not in UNFINISHED and not (retry_failed and trace.status == FAILED):
                return trace.status
            await connection.execute(
                "UPDATE traces SET attempts = attempts + 1, status = $2, failure_reason = NULL WHERE id = $1",
                trace_id, RUNNING,
            )
        async with session() as connection:
            ledger = StoredLedger(connection, bank_id, trace.run_id, trace.as_of)
            victims = await ledger.victims(trace.complaint_id)
            result = await walk_money(ledger, bank_id, await ledger.seeds(trace.disputed), policy, victims)
        return await _store_result(session, trace, result, policy, follow_up)
    except LedgerGap as gap:
        await _mark_failed(session, trace_id, str(gap))
        return FAILED
    except CONNECTION_ERRORS:
        return await _mark_interrupted(session, trace_id)
    except LookupError:
        raise
    except Exception as error:
        await _mark_failed(session, trace_id, f"internal error: {type(error).__name__}")
        raise


async def _store_result(
    session: BankSession,
    trace: StoredTrace,
    result: TraceResult,
    policy: TracePolicy,
    follow_up: TraceFollowUp | None,
) -> str:
    """Writes the result and everything that follows from it, unless another worker finished the trace meanwhile."""
    document = trace_document(result, policy)
    async with session() as connection:
        current = await load_trace(connection, trace.bank_id, trace.trace_id, lock=True)
        assert current is not None, "traces are never deleted"
        if current.status not in UNFINISHED:
            return current.status
        document["actions"] = {} if follow_up is None else await follow_up(connection, trace, result)
        await connection.execute(
            "UPDATE traces SET status = $2, result = $3::jsonb WHERE id = $1",
            trace.trace_id, COMPLETE, orjson.dumps(document).decode(),
        )
    return COMPLETE


async def _mark_failed(session: BankSession, trace_id: int, reason: str) -> None:
    """Ends an attempt that cannot succeed by being repeated, with the reason."""
    async with session() as connection:
        await connection.execute(
            "UPDATE traces SET status = $2, failure_reason = $3 WHERE id = $1 AND status = $4",
            trace_id, FAILED, reason, RUNNING,
        )


async def _mark_interrupted(session: BankSession, trace_id: int) -> str:
    """Says that an attempt lost its connection. When the database is still away the row simply stays "running"."""
    try:
        async with session() as connection:
            await connection.execute(
                "UPDATE traces SET status = $2 WHERE id = $1 AND status = $3", trace_id, INTERRUPTED, RUNNING
            )
        return INTERRUPTED
    except CONNECTION_ERRORS:
        return RUNNING


async def resume_traces(
    session: BankSession, bank_id: str, policy: TracePolicy, follow_up: TraceFollowUp | None = None
) -> dict[int, str]:
    """
    Purpose:
        Runs every unfinished trace of the bank again, oldest first: after a restart, or after the database was away.

    Returns:
        The state of each trace that was run. A trace that loses its connection again is left for the next call.
    """
    async with session() as connection:
        rows = await connection.fetch(
            "SELECT id FROM traces WHERE bank_id = $1 AND status = ANY($2::text[]) ORDER BY id",
            bank_id, list(UNFINISHED),
        )
    return {row["id"]: await run_trace(session, bank_id, row["id"], policy, follow_up) for row in rows}
