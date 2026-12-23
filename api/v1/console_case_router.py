# File: api/v1/console_case_router.py
# Purpose: The console routes for review cases: the queue, the case page, the shadow log and the two writes.
#
# What this file is for, in plain English:
#   api/v1/console_router.py holds the routes that only read what the engine decided. The routes here belong to a
#   person's review work. Three of them read; two change stored data: a verdict on a case, and the answer to an
#   approval task. Keeping them in a file of their own leaves the other router read-only.
#
# Rules shared with the other console routes: nobody logs in, the bank is chosen in the URL and checked against
# config/bank_api.yaml, and every query runs inside bank_scoped_transaction(), so PostgreSQL row-level security
# decides what that bank may see. Because nobody logs in, both writes are refused unless
# config.console_writes_enabled is on (api/v1/console_cases.py, require_writes_allowed).

from typing import Literal

import asyncpg
from fastapi import APIRouter, Query, Request

from api.v1 import console_cases
from api.v1.bank_scope import bank_scoped_transaction
from api.v1.console_models import (
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    CaseDecisionRequest,
    CaseDetail,
    CaseQueueResponse,
    ShadowLogResponse,
)
from api.v1.console_service import require_known_bank
from api.v1.console_shadow_log import get_shadow_log

router = APIRouter(prefix="/v1/console", tags=["console"])


@router.post("/{bank_id}/approvals/{task_id}/decision", response_model=ApprovalDecisionResponse)
async def decide_approval(
    bank_id: str,
    task_id: int,
    body: ApprovalDecisionRequest,
    request: Request,
) -> ApprovalDecisionResponse:
    """
    Approves or rejects one open approval task, which makes its action active or rejected. Writes no label.

    Writes switched off -> 403; not sent as JSON -> 415; no such task for this bank -> 404; already answered -> 409;
    a blank reason -> 422.
    """
    console_cases.require_writes_allowed(request)
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await console_cases.answer_approval_task(scoped, bank_id, task_id, body)


@router.get("/{bank_id}/cases", response_model=CaseQueueResponse)
async def read_cases(
    bank_id: str,
    request: Request,
    run_id: str | None = Query(None, description="The run to show; the run of the bank's newest case by default."),
    limit: int = Query(50, ge=1, le=200, description="How many cases to list at most."),
) -> CaseQueueResponse:
    """
    Returns the bank's open cases in review order: the case leaving the most harm waiting comes first.

    Cases ranked beyond the daily capacity are marked, and the overflow totals cover the whole queue, not only the
    listed cases. A bank without cases answers a null run and zero totals. Unknown bank -> 404.
    """
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await console_cases.get_case_queue(scoped, bank_id, run_id, limit)


@router.get("/{bank_id}/cases/{case_id}", response_model=CaseDetail)
async def read_case(bank_id: str, case_id: int, request: Request) -> CaseDetail:
    """
    Returns one case with its stored decision, the actions and approval tasks of that decision, the labels the bank
    holds for the account, and whether it can be decided now.

    A case of another bank, or one that does not exist, is a 404 case_not_found.
    """
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await console_cases.get_case_detail(scoped, bank_id, case_id)


@router.post("/{bank_id}/cases/{case_id}/decision", response_model=CaseDetail)
async def decide_case(bank_id: str, case_id: int, body: CaseDecisionRequest, request: Request) -> CaseDetail:
    """
    Records a person's verdict: closes the case and writes exactly one label. No action changes.

    Writes switched off -> 403; not sent as JSON -> 415; no such case for this bank -> 404; already decided, or a
    run whose id cannot name a label -> 409; a blank reason -> 422. Returns the closed case.
    """
    console_cases.require_writes_allowed(request)
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await console_cases.record_person_verdict(scoped, bank_id, case_id, body)


@router.get("/{bank_id}/shadow-log", response_model=ShadowLogResponse)
async def read_shadow_log(
    bank_id: str,
    request: Request,
    kind: Literal["payment", "account"] | None = Query(None, description="Only payment or only account decisions."),
    has_outcome: bool | None = Query(None, description="Only decisions with, or only without, a known outcome."),
    limit: int = Query(100, ge=1, le=500, description="How many decisions to list at most."),
) -> ShadowLogResponse:
    """
    Returns the bank's decisions newest first, each with the outcome the bank has learned since (null until then).

    The totals count every decision that matches the filters. The outcome of a payment whose receiving account is at
    another bank stays null, because a bank cannot see another bank's labels. Unknown bank -> 404.
    """
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await get_shadow_log(scoped, bank_id, kind, has_outcome, limit)
