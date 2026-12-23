# File: api/v1/console_cases.py
# Purpose: The database work behind the case queue, the case page and the two console writes.
#
# What this file is for, in plain English:
#   A reviewer opens the queue, picks a case, looks at its evidence and gives a verdict, or answers an approval
#   task. This file reads those pages and records those two answers. The rules live in decisions/: the queue order
#   and the verdict in decisions/analyst_cases.py, the approval in decisions/action_store.py. Here they are only
#   turned into responses and HTTP errors, so an answer given on the screen is stored exactly like any other.
#
# Bank isolation: every function takes a bank-scoped connection (api/v1/bank_scope.py) and also names the bank in its
# WHERE clause. A case or task of another bank is therefore reported as not found, like one that does not exist.
#
# Why the writes are guarded twice (require_writes_allowed):
#   The console has no login. The switch keeps both writes off unless the owner of the machine turned them on. The
#   content type check stops other web pages: a browser lets any page send a plain request to localhost, but it asks
#   permission first when the request is declared as JSON, and this API never grants that permission.
#
# Times: the time of a person's answer is the newest event time of the run (newest_event_time), never the wall clock.

import asyncpg
from fastapi import Request

from api.v1.console_models import (
    AccountLabel,
    ActionDecision,
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    CaseApprovalTask,
    CaseDecisionRequest,
    CaseDetail,
    CaseQueueResponse,
    QueuedCaseItem,
)
from api.v1.console_service import (
    ACTION_SUMMARY_COLUMNS,
    ACTION_SUMMARY_FROM,
    MAX_LABELS,
    action_summary_from_row,
    candidates_from_jsonb,
    candidates_with_formulas,
    complaint_ids_from_column,
    jsonb_list,
    to_ist_iso,
)
from api.v1.errors import ApiError
from core.config import config
from decisions.action_store import record_approval
from decisions.analyst_cases import (
    PERSON_REVIEWER,
    CaseAlreadyDecided,
    decide_case_verdict,
    load_daily_capacity,
    newest_event_time,
    read_case_queue,
)
from features.account_keys import extract_run_id


def require_writes_allowed(request: Request) -> None:
    """
    WHAT: Refuses a console write unless writes are switched on and the body is declared as JSON.

    WHY: See the file header. The switch is read on every request, so a test or an operator can change it without
    building the app again.

    Args:
        request: The incoming request; only its content-type header is read.

    Raises:
        ApiError: 403 "console_writes_disabled" when the switch is off, or 415 "json_required" for any other
            content type.
    """
    if not config.console_writes_enabled:
        raise ApiError(
            403,
            "console_writes_disabled",
            "Console writes are switched off. Set CONSOLE_WRITES_ENABLED=true on a local machine to allow them",
        )
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type != "application/json":
        raise ApiError(415, "json_required", "Send the request with content type application/json")


async def get_case_queue(
    connection: asyncpg.Connection,
    bank_id: str,
    run_id: str | None,
    limit: int,
) -> CaseQueueResponse:
    """
    WHAT: Reads the queue page of one bank.

    WHY: One queue belongs to one run. When the caller names none, the run of the bank's newest case is shown, which
    is the run a person is working on.

    Args:
        connection: A bank-scoped connection.
        bank_id: The bank whose queue is read.
        run_id: The run to show, or None for the newest.
        limit: How many cases to list at most.

    Returns:
        The queue with its capacity and whole-queue totals; a null run and zeros when the bank has no case.
    """
    capacity = load_daily_capacity()
    if run_id is None:
        run_id = await connection.fetchval(
            "SELECT run_id FROM analyst_cases WHERE bank_id = $1 ORDER BY opened_at DESC, id DESC LIMIT 1", bank_id
        )
    if run_id is None:
        return CaseQueueResponse(
            bank_id=bank_id, run_id=None, capacity=capacity, total_open=0, overflow_count=0, overflow_harm_paise=0,
            items=[],
        )

    queue = await read_case_queue(connection, bank_id, run_id, capacity, limit)
    items = [
        QueuedCaseItem(
            case_id=case.case_id,
            rank=case.rank,
            over_capacity=case.over_capacity,
            account_id=case.account_id,
            account_type=case.account_type,
            chosen_action=case.chosen_action,
            mule_probability=case.mule_probability,
            complaint_count=case.complaint_count,
            waiting_harm_paise=case.waiting_harm_paise,
            opened_at=to_ist_iso(case.opened_at),
        )
        for case in queue.cases
    ]
    return CaseQueueResponse(
        bank_id=bank_id,
        run_id=run_id,
        capacity=capacity,
        total_open=queue.total_open,
        overflow_count=queue.overflow_count,
        overflow_harm_paise=queue.overflow_harm_paise,
        items=items,
    )


async def _case_labels(
    connection: asyncpg.Connection, bank_id: str, run_id: str, account_id: str
) -> list[AccountLabel]:
    """
    Reads the labels this bank holds for the account in this run, newest first and at most MAX_LABELS. They are the
    complaints and listings a reviewer weighs, and after the verdict they include the reviewer's own label.
    """
    rows = await connection.fetch(
        """
        SELECT source, label_id, verdict, claimed_type, payment_ids, arrival_time
        FROM labels
        WHERE bank_id = $1 AND run_id = $2 AND account_id = $3
        ORDER BY arrival_time DESC, label_id DESC
        LIMIT $4
        """,
        bank_id,
        run_id,
        account_id,
        MAX_LABELS,
    )
    return [
        AccountLabel(
            source=row["source"],
            label_id=row["label_id"],
            verdict=row["verdict"],
            claimed_type=row["claimed_type"],
            payment_ids=list(row["payment_ids"]),
            arrival_time=to_ist_iso(row["arrival_time"]),
        )
        for row in rows
    ]


async def get_case_detail(connection: asyncpg.Connection, bank_id: str, case_id: int) -> CaseDetail:
    """
    WHAT: Reads everything one case page shows.

    WHY: The page must show the evidence the decision was made on, so the decision, its candidates and its reasons
    are the stored ones. Nothing is priced again here.

    Args:
        connection: A bank-scoped connection.
        bank_id: The bank that is asking.
        case_id: The analyst_cases row id.

    Returns:
        The case with its decision, actions, approval tasks, labels and whether it can be decided now.

    Raises:
        ApiError: 404 "case_not_found" when this bank has no such case.
        ValueError: If a stored JSONB or array column has a shape the response cannot represent.
    """
    row = await connection.fetchrow(
        """
        SELECT c.id, c.decision_id, c.run_id, c.account_id, c.status, c.opened_at, c.closed_at, c.verdict, c.reason,
               c.reviewer, d.account_type, d.case_id AS case_reference, d.case_kind, d.mule_probability,
               d.balance_paise, d.payment_amount_paise, d.complaint_ids, d.chosen_action, d.needs_approval,
               d.expected_harm_paise, d.reasons, d.candidates, d.costs_sha256
        FROM analyst_cases c
        JOIN decisions d
          ON d.id = c.decision_id
         AND d.bank_id = c.bank_id
        WHERE c.bank_id = $1 AND c.id = $2
        """,
        bank_id,
        case_id,
    )
    if row is None:
        raise ApiError(404, "case_not_found", "Case not found")

    action_rows = await connection.fetch(
        "SELECT "
        + ACTION_SUMMARY_COLUMNS
        + ACTION_SUMMARY_FROM
        + " WHERE a.bank_id = $1 AND a.decision_id = $2 ORDER BY a.id",
        bank_id,
        row["decision_id"],
    )
    task_rows = await connection.fetch(
        """
        SELECT t.id, t.action_id, t.status
        FROM approval_tasks t
        JOIN actions a
          ON a.id = t.action_id
         AND a.bank_id = t.bank_id
        WHERE t.bank_id = $1 AND a.decision_id = $2
        ORDER BY t.id
        """,
        bank_id,
        row["decision_id"],
    )
    reasons = jsonb_list(row["reasons"])
    if reasons is None:
        raise ValueError("decisions.reasons must not be NULL")
    candidates, formula_note = candidates_with_formulas(candidates_from_jsonb(row["candidates"]), row)

    return CaseDetail(
        case_id=row["id"],
        bank_id=bank_id,
        run_id=row["run_id"],
        account_id=row["account_id"],
        account_type=row["account_type"],
        status=row["status"],
        opened_at=to_ist_iso(row["opened_at"]),
        closed_at=None if row["closed_at"] is None else to_ist_iso(row["closed_at"]),
        verdict=row["verdict"],
        reason=row["reason"],
        reviewer=row["reviewer"],
        decision=ActionDecision(
            case_id=row["case_reference"],
            case_kind=row["case_kind"],
            mule_probability=row["mule_probability"],
            balance_paise=row["balance_paise"],
            complaint_ids=complaint_ids_from_column(row["complaint_ids"]),
            chosen_action=row["chosen_action"],
            needs_approval=row["needs_approval"],
            expected_harm_paise=row["expected_harm_paise"],
            reasons=reasons,
            candidates=candidates,
            formula_note=formula_note,
        ),
        actions=[action_summary_from_row(action) for action in action_rows],
        approval_tasks=[
            CaseApprovalTask(task_id=task["id"], action_id=task["action_id"], status=task["status"])
            for task in task_rows
        ],
        labels=await _case_labels(connection, bank_id, row["run_id"], row["account_id"]),
        verdict_choices=["fraud", "not_fraud"],
        can_decide=row["status"] == "open" and config.console_writes_enabled,
    )


async def record_person_verdict(
    connection: asyncpg.Connection,
    bank_id: str,
    case_id: int,
    body: CaseDecisionRequest,
) -> CaseDetail:
    """
    WHAT: Records a person's verdict on one case and returns the closed case.

    WHY: decide_case_verdict does the work and its checks. This function adds what only the API needs: the event
    time of the answer, and an HTTP error for each way it can be refused.

    Args:
        connection: A bank-scoped connection inside the caller's transaction.
        bank_id: The bank that is asking.
        case_id: The analyst_cases row id.
        body: The checked verdict and reason.

    Returns:
        The case after the verdict.

    Raises:
        ApiError: 404 "case_not_found"; 409 "case_run_invalid" when the run id is not a 16-hex run id, because a
            label could not name its run; 409 "case_already_decided".
    """
    case = await connection.fetchrow(
        "SELECT run_id, opened_at FROM analyst_cases WHERE bank_id = $1 AND id = $2", bank_id, case_id
    )
    if case is None:
        raise ApiError(404, "case_not_found", "Case not found")
    try:
        extract_run_id(f"{case['run_id']}-case-{case_id}")
    except ValueError as error:
        raise ApiError(409, "case_run_invalid", "This case belongs to a run whose id cannot name a label") from error

    decided_at = await newest_event_time(connection, bank_id, case["run_id"], case["opened_at"])
    try:
        await decide_case_verdict(
            connection, bank_id, case_id, body.verdict, body.reason, PERSON_REVIEWER, decided_at
        )
    except CaseAlreadyDecided as error:
        raise ApiError(409, "case_already_decided", "This case was already decided") from error
    return await get_case_detail(connection, bank_id, case_id)


async def answer_approval_task(
    connection: asyncpg.Connection,
    bank_id: str,
    task_id: int,
    body: ApprovalDecisionRequest,
) -> ApprovalDecisionResponse:
    """
    WHAT: Approves or rejects one approval task and returns what the task and its action became.

    WHY: record_approval reports a missing task and an answered one with the same ValueError, so the task is locked
    and checked here first and each case gets its own HTTP error. The lock also makes a second reviewer wait and
    then see the first answer.

    Args:
        connection: A bank-scoped connection inside the caller's transaction, which keeps the lock until the end.
        bank_id: The bank that is asking.
        task_id: The approval_tasks row id.
        body: The checked answer and reason.

    Returns:
        The task and action statuses after the answer.

    Raises:
        ApiError: 404 "approval_task_not_found" or 409 "approval_already_decided".
    """
    task = await connection.fetchrow(
        "SELECT run_id, status, created_at FROM approval_tasks WHERE bank_id = $1 AND id = $2 FOR UPDATE",
        bank_id,
        task_id,
    )
    if task is None:
        raise ApiError(404, "approval_task_not_found", "Approval task not found")
    if task["status"] != "open":
        raise ApiError(409, "approval_already_decided", "This approval task was already answered")

    resolved_at = await newest_event_time(connection, bank_id, task["run_id"], task["created_at"])
    approved = body.decision == "approve"
    await record_approval(
        connection, task_id, approved, resolved_at, reason=body.reason, reviewer=PERSON_REVIEWER
    )
    answered = await connection.fetchrow(
        """
        SELECT t.status, t.action_id, t.resolved_at, a.status AS action_status
        FROM approval_tasks t
        JOIN actions a
          ON a.id = t.action_id
         AND a.bank_id = t.bank_id
        WHERE t.bank_id = $1 AND t.id = $2
        """,
        bank_id,
        task_id,
    )
    return ApprovalDecisionResponse(
        task_id=task_id,
        status=answered["status"],
        action_id=answered["action_id"],
        action_status=answered["action_status"],
        resolved_at=to_ist_iso(answered["resolved_at"]),
    )
