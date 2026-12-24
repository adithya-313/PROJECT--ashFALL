# File: api/v1/console_trace_router.py
# Purpose: The console routes for money traces: the list, one trace, and the recovery curve. All of them only read.
#
# Rules shared with the other console routes: nobody logs in, the bank is chosen in the URL and checked against
# config/bank_api.yaml, and every query runs inside bank_scoped_transaction(), so PostgreSQL row-level security
# decides what that bank may see.

import asyncpg
from fastapi import APIRouter, Query, Request

from api.v1.bank_scope import bank_scoped_transaction
from api.v1.console_service import require_known_bank
from api.v1.console_trace_models import RecoveryCurve, TraceDetail, TraceList, TraceStatus
from api.v1.console_traces import get_recovery_curve, get_trace_detail, get_trace_list

router = APIRouter(prefix="/v1/console", tags=["console"])


@router.get("/recovery", response_model=RecoveryCurve)
async def read_recovery() -> RecoveryCurve:
    """
    Returns the committed SIMULATED result: money held against how long the victim waited, for the tracer and for the
    one-hop baseline. No bank is involved. A missing file answers 503 naming it.
    """
    return get_recovery_curve()


@router.get("/{bank_id}/traces", response_model=TraceList)
async def read_traces(
    bank_id: str,
    request: Request,
    status: TraceStatus | None = Query(None, description="Only traces in this state."),
    complaint_id: str | None = Query(None, description="Only traces of this complaint."),
    run_id: str | None = Query(None, description="Only traces of this run."),
    account_id: str | None = Query(None, description="Only traces whose money reached this account."),
    limit: int = Query(50, ge=1, le=200, description="How many traces to list at most."),
) -> TraceList:
    """
    Returns the bank's money traces, newest first, with the number of all that match. Unknown bank -> 404.
    """
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await get_trace_list(scoped, bank_id, status, complaint_id, run_id, account_id, limit)


@router.get("/{bank_id}/traces/{trace_id}", response_model=TraceDetail)
async def read_trace(bank_id: str, trace_id: int, request: Request) -> TraceDetail:
    """
    Returns one trace: every step with its amounts under both rules, the accounts that still hold money, the liens
    proposed for them with every action that was compared, and the hold requests with their answers.

    A trace of another bank, or one that does not exist, is a 404 trace_not_found.
    """
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await get_trace_detail(scoped, bank_id, trace_id)
