# File: api/v1/console_router.py
# Purpose: The demo console routes (/v1/console/...).
#
# What this file is for, in plain English:
#   These routes are what the local console screens call. All but two only read. The bank is chosen in the URL path and
#   is checked against config/bank_api.yaml before anything else happens; every bank data read then runs inside
#   bank_scoped_transaction(), so PostgreSQL row-level security decides what that bank may see. A bank asking for
#   another bank's payment or account therefore gets a 404, exactly like asking for one that does not exist.
#
# What is deliberately NOT here:
#   - No account risk: the account model is not live, so the account page is "payment risk over time" only.
#   - No SHAP or recomputed reasons: the console shows the reason codes stored at decision time.
#   - No authentication headers: this is a local demo whose host picks the bank in the URL.
#
# The two writes are a verdict on a case and the answer to an approval task (api/v1/console_cases.py). Because nobody
# logs in, both are refused unless config.console_writes_enabled is on.
#
# Every list is bounded: /decisions takes limit (default 100, max 500) and a "before" cursor on event time, and
# the account page returns at most 2000 points per series, 200 labels and 20 recent payments.

import asyncio
from datetime import datetime
from typing import Literal

import asyncpg
from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse

from api.v1 import console_cases, console_explain
from api.v1.bank_scope import bank_scoped_transaction, load_known_banks
from api.v1.console_models import (
    AccountResponse,
    ActionDetail,
    ActionList,
    ActionStatus,
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ApprovalList,
    BanksResponse,
    CaseDecisionRequest,
    CaseDetail,
    CaseQueueResponse,
    DecisionCountsResponse,
    DecisionDetail,
    DecisionList,
    ExplainResponse,
    ModelResponse,
    OverviewResponse,
    ShadowLogResponse,
    WhatIfRequest,
    WhatIfResponse,
)
from api.v1.console_service import (
    get_account_page,
    get_action_detail,
    get_decision,
    get_decision_counts,
    get_model_page,
    get_overview,
    list_actions,
    list_approvals,
    list_decisions,
    require_known_bank,
)
from api.v1.console_shadow_log import get_shadow_log
from api.v1.console_stream import POLL_SECONDS, decision_events
from api.v1.console_what_if import check_rate_limit, execute_what_if
from api.v1.errors import ApiError

#: The most slices one decision-counts answer may carry.
MAX_COUNT_SLICES = 360

router = APIRouter(prefix="/v1/console", tags=["console"])


@router.get("/model", response_model=ModelResponse)
async def read_model_page() -> ModelResponse:
    """
    Returns the Level 18 saved files (comparison, calibration, hidden depth, reason codes and the two model
    cards) exactly as stored, plus the per-bank scoring modes the decision path is using.

    No bank is involved, so no database read happens. A missing file answers 503 naming that file.
    """
    return get_model_page()


@router.get("/banks", response_model=BanksResponse)
async def read_banks() -> BanksResponse:
    """
    Returns every bank identifier listed in config/bank_api.yaml, sorted, so the console can offer them without
    hard-coding a list. Reading the file is the only work: no bank is selected and no database read happens.
    """
    return BanksResponse(banks=sorted(load_known_banks()))


@router.get("/{bank_id}/overview", response_model=OverviewResponse)
async def read_overview(
    bank_id: str,
    request: Request,
    minutes: int | None = Query(
        None, ge=1, le=1440, description="How far back from the newest decision to count, in minutes."
    ),
    window_seconds: int | None = Query(
        None, ge=10, le=86400, description="How far back from the newest decision to count, in seconds."
    ),
) -> OverviewResponse:
    """
    Returns counts of the bank's decisions by answer inside a window, how many of them have stage times
    recorded, and the p50/p95 of measured_stage_ms over those recorded ones (null when none are recorded).

    The window is counted back from the bank's newest stored decision, so the demo shows its recorded run; see
    get_overview() for why the wall clock is not used. Unknown bank -> 404.
    """
    if minutes is not None and window_seconds is not None:
        raise ApiError(422, "invalid_window", "Pass either minutes or window_seconds, not both")
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await get_overview(scoped, bank_id, minutes, window_seconds)


@router.get("/{bank_id}/decision-counts", response_model=DecisionCountsResponse)
async def read_decision_counts(
    bank_id: str,
    request: Request,
    window_minutes: int = Query(30, ge=5, le=180, description="How far back from the newest decision to count."),
    slice_seconds: int = Query(60, ge=10, le=600, description="The length of one time slice."),
) -> DecisionCountsResponse:
    """
    Returns the bank's decision counts (allow, warn, hold, unscored) for each time slice of a window ending at
    its newest stored event time.

    A window of more than 360 slices -> 422. Unknown bank -> 404.
    """
    if window_minutes * 60 > slice_seconds * MAX_COUNT_SLICES:
        raise ApiError(422, "invalid_window", f"The window holds more than {MAX_COUNT_SLICES} slices")
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await get_decision_counts(scoped, bank_id, window_minutes, slice_seconds)


@router.get("/{bank_id}/decisions", response_model=DecisionList)
async def read_decisions(
    bank_id: str,
    request: Request,
    limit: int = Query(100, ge=1, le=500, description="How many decisions this page returns at most."),
    before: str | None = Query(
        None,
        description="ISO-8601 event time; the page starts at the first decision older than it.",
    ),
    decision: Literal["allow", "warn", "hold", "unscored"] | None = Query(
        None,
        description="Filter decisions by their answer.",
    ),
) -> DecisionList:
    """
    Returns the bank's decisions newest first: payment id, event time in IST, amount, sender, receiver VPA,
    answer, path, calibrated score and measured stage total.

    Bounded by limit (1..500, default 100) and by the exclusive "before" cursor on event time. Unknown bank -> 404.
    """
    require_known_bank(bank_id)
    parsed_before = _parse_cursor(before)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await list_decisions(scoped, bank_id, limit, parsed_before, decision)


@router.get("/{bank_id}/decisions/{payment_id}", response_model=DecisionDetail)
async def read_decision(bank_id: str, payment_id: str, request: Request) -> DecisionDetail:
    """
    Returns one decision with its stored reason codes, fallback reason, mode and stage breakdown.

    stage_times lists each stored stage with its bucket and milliseconds, in the order the decision ran, or is
    null when the decision has no stage times. A payment this bank did not decide, or one that does not exist,
    is a 404; an unknown bank is a 404 too.
    """
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await get_decision(scoped, bank_id, payment_id, request)


@router.get("/{bank_id}/actions", response_model=ActionList)
async def read_actions(
    bank_id: str,
    request: Request,
    status: ActionStatus | None = Query(
        None,
        description="Return only actions with this stored status.",
    ),
    limit: int = Query(50, ge=1, le=200, description="How many action rows this page returns at most."),
) -> ActionList:
    """
    Returns the bank's action rows newest decided first: action, complaint, amount and status, plus the
    decision's expected harm, the times in IST and whether an appeal is open.

    Bounded by limit (1..200, default 50); truncated says whether older rows were left out. The optional status
    filter keeps one of the five stored action statuses. totals counts every action row of the bank, ignoring the
    limit and the filter. Unknown bank -> 404.
    """
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await list_actions(scoped, bank_id, status, limit)


@router.get("/{bank_id}/actions/{action_id}", response_model=ActionDetail)
async def read_action_detail(bank_id: str, action_id: int, request: Request) -> ActionDetail:
    """
    Returns one action row with its stored decision snapshot, the sibling actions of the same decision, its
    appeals and its approval task (null when the action needs no analyst).

    Everything is copied from the stored rows; no harm is recomputed. Each candidate also carries the inputs it was
    priced from, or formula_note says why they are left out. An action this bank did not write, or one
    that does not exist, is a 404 action_not_found; an unknown bank is a 404 too.
    """
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await get_action_detail(scoped, bank_id, action_id)


@router.get("/{bank_id}/approvals", response_model=ApprovalList)
async def read_approvals(bank_id: str, request: Request) -> ApprovalList:
    """
    Returns the bank's open approval tasks oldest first, each with its action summary, the case's mule
    probability and complaint count, and the lowest-harm usable alternative to the chosen action (null when
    there is none).

    Unknown bank -> 404.
    """
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await list_approvals(scoped, bank_id)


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


@router.get("/{bank_id}/accounts/{account_id}", response_model=AccountResponse)
async def read_account_page(bank_id: str, account_id: str, request: Request) -> AccountResponse:
    """
    Returns "payment risk over time" for one account: the SENT series (this bank's decisions for payments from
    the account), the RECEIVED series (this bank's credit payments to the account, with the decision behind
    each), the labels the bank holds, and the latest 20 decisions involving it.

    Each series is the latest 2000 points, oldest first, with a truncation flag. An account with no row in this
    bank answers 404; an unknown bank answers 404 too.
    """
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await get_account_page(scoped, bank_id, account_id)


@router.post("/{bank_id}/decisions/{payment_id}/explain", response_model=ExplainResponse)
async def explain_decision(
    bank_id: str,
    payment_id: str,
    request: Request,
) -> ExplainResponse:
    """Explain one model decision with XGBoost TreeSHAP on the logged features."""
    require_known_bank(bank_id)
    check_rate_limit(bank_id)

    pool: asyncpg.Pool = request.app.state.db_pool
    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            return await console_explain.explain_with_connection(scoped, bank_id, payment_id, request)


@router.post("/{bank_id}/decisions/{payment_id}/what-if", response_model=WhatIfResponse)
async def what_if_decision(
    bank_id: str,
    payment_id: str,
    body: WhatIfRequest,
    request: Request,
) -> WhatIfResponse:
    """
    Replays one logged decision with a few feature values changed (or the model switched off) and returns both
    the logged answer and the replayed answer. Read-only: nothing is written and the stored feature row is
    left untouched. Unknown bank -> 404; a payment with no logged feature row -> 409; an unreadable payee store
    -> 503; an invalid change -> 422; over the per-bank replay allowance -> 429.
    """
    require_known_bank(bank_id)
    return await execute_what_if(bank_id, payment_id, body, request)


@router.get("/{bank_id}/stream")
async def stream_decisions(bank_id: str, request: Request) -> StreamingResponse:
    """
    Streams the bank's decisions as Server-Sent Events. Unknown bank -> 404. Without a Last-Event-ID header the
    stream starts after the newest stored decision (no history replay); with one it resumes after that id.
    """
    require_known_bank(bank_id)
    pool: asyncpg.Pool = request.app.state.db_pool
    last_event_id = request.headers.get("last-event-id")
    after_id: int | None = None
    if last_event_id is not None:
        try:
            after_id = int(last_event_id)
        except ValueError as error:
            raise ApiError(422, "invalid_last_event_id", "Last-Event-ID must be an integer") from error
    else:
        async with pool.acquire() as connection:
            async with bank_scoped_transaction(connection, bank_id) as scoped:
                after_id = await scoped.fetchval(
                    "SELECT max(id) FROM bank_decision_requests WHERE bank_id = $1", bank_id
                )
    stop = asyncio.Event()

    async def watch_disconnect() -> None:
        """WHAT: Polls the client connection so a closed tab stops the stream within one poll interval.

        WHY: decision_events only wakes when it is between polls or yielding an event; a client that disconnects
        while it is idle would otherwise keep polling until the next event. Checking request.is_disconnected()
        on its own timer sets stop promptly even when no decision arrives.
        """
        while not stop.is_set():
            if await request.is_disconnected():
                stop.set()
                return
            await asyncio.sleep(POLL_SECONDS)

    watcher = asyncio.create_task(watch_disconnect())

    async def generator():
        try:
            async for chunk in decision_events(pool, bank_id, after_id, POLL_SECONDS, stop):
                yield chunk
        finally:
            stop.set()
            watcher.cancel()
            try:
                await watcher
            except asyncio.CancelledError:
                pass

    return StreamingResponse(generator(), media_type="text/event-stream")


def _parse_cursor(before: str | None) -> datetime | None:
    """
    WHAT: Reads the "before" query parameter into a timezone-aware datetime.

    WHY: The cursor is a time, so it must be parsed in one place and refused with a clear 422 instead of a
    database error when it is not an ISO-8601 time or carries no offset.

    Args:
        before: The raw query value, or None for the newest page.

    Returns:
        A timezone-aware datetime, or None.

    Raises:
        ApiError: 422 "invalid_cursor" when the value is not an ISO-8601 time with an offset.
    """
    if before is None:
        return None
    try:
        parsed = datetime.fromisoformat(before)
    except ValueError as error:
        raise ApiError(422, "invalid_cursor", "The before cursor must be an ISO-8601 time") from error
    if parsed.tzinfo is None:
        raise ApiError(422, "invalid_cursor", "The before cursor must carry a timezone offset")
    return parsed
