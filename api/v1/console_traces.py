# File: api/v1/console_traces.py
# Purpose: The reads behind the money trace screens: the list of traces, one trace, and the recovery curve.
#
# What this file is for, in plain English:
#   Everything a trace found is already stored (decisions/trace_store.py). This file reads it for one bank, adds what
#   is kept in other tables (hold requests and their answers, the decision behind each lien, the action's status now)
#   and turns it into a response. It follows no money and works out no share.
#
# Bank isolation: every function takes a bank-scoped connection and names the bank in its WHERE clause. A bank sees the
# payment that left for another bank and that bank's answer, never the other bank's accounts.

from datetime import datetime
from pathlib import Path
from typing import Any

import asyncpg
import orjson

from api.v1.console_models import ActionDecision
from api.v1.console_service import (
    candidates_from_jsonb,
    candidates_with_formulas,
    complaint_ids_from_column,
    jsonb_list,
    read_report_file,
    to_ist_iso,
)
from api.v1.console_trace_models import (
    RecoveryCurve,
    TraceAccount,
    TraceAmounts,
    TraceDetail,
    TraceHold,
    TraceHop,
    TraceList,
    TraceProposal,
    TraceStatus,
    TraceStopped,
    TraceSummary,
)
from api.v1.errors import ApiError

RECOVERY_DIR = Path(__file__).resolve().parents[2] / "reports" / "level_23"
RECOVERY_FILE = "recovery.json"

#: One row per trace. The list needs only totals, so the hops and accounts stay in the database.
SUMMARY_COLUMNS = """
    t.id, t.run_id, t.complaint_id, t.origin, t.from_bank_id, t.status, t.as_of,
    t.result->'disputed' AS disputed, t.result->'present' AS present,
    coalesce(jsonb_array_length(t.result->'accounts'), 0) AS account_count,
    (SELECT count(*) FROM trace_holds h WHERE h.bank_id = t.bank_id AND h.trace_id = t.id) AS hold_count
"""


def _amounts(raw: Any) -> TraceAmounts | None:
    """A stored amount under both rules, or None when the trace has no result yet."""
    return None if raw is None else TraceAmounts(**(orjson.loads(raw) if isinstance(raw, str) else raw))


def _summary_fields(row: asyncpg.Record) -> dict[str, Any]:
    """The fields the list and the detail share."""
    return {
        "trace_id": row["id"],
        "run_id": row["run_id"],
        "complaint_id": row["complaint_id"],
        "origin": row["origin"],
        "from_bank_id": row["from_bank_id"],
        "status": row["status"],
        "as_of": to_ist_iso(row["as_of"]),
        "disputed": _amounts(row["disputed"]),
        "present": _amounts(row["present"]),
        "account_count": row["account_count"],
        "hold_count": row["hold_count"],
    }


async def get_trace_list(
    connection: asyncpg.Connection,
    bank_id: str,
    status: TraceStatus | None,
    complaint_id: str | None,
    run_id: str | None,
    account_id: str | None,
    limit: int,
) -> TraceList:
    """
    Purpose:
        The bank's traces, newest event first.

    Inputs:
        connection: A bank-scoped connection.
        status, complaint_id, run_id: Keep only the traces that match; None keeps all.
        account_id: Keep only traces whose money reached this account. Account ids repeat across runs, so the case
            page also names the run.
        limit: How many to list at most.

    Returns:
        The page, with the number of all matching traces.
    """
    reached = None if account_id is None else orjson.dumps([{"account_id": account_id}]).decode()
    rows = await connection.fetch(
        f"""
        SELECT {SUMMARY_COLUMNS}, count(*) OVER () AS total
        FROM traces t
        WHERE t.bank_id = $1
          AND ($2::text IS NULL OR t.status = $2)
          AND ($3::text IS NULL OR t.complaint_id = $3)
          AND ($4::text IS NULL OR t.run_id = $4)
          AND ($5::jsonb IS NULL OR t.result->'accounts' @> $5::jsonb)
        ORDER BY t.as_of DESC, t.id DESC
        LIMIT $6
        """,
        bank_id,
        status,
        complaint_id,
        run_id,
        reached,
        limit,
    )
    total: int = rows[0]["total"] if rows else 0
    return TraceList(
        bank_id=bank_id,
        total=total,
        truncated=total > len(rows),
        items=[TraceSummary(**_summary_fields(row)) for row in rows],
    )


async def _holds(connection: asyncpg.Connection, bank_id: str, trace_id: int) -> list[TraceHold]:
    """The hold requests of a trace, in the order they were sent."""
    rows = await connection.fetch(
        """
        SELECT payment_id, to_bank_id, requested_paise, requested_at, status, held_paise, answered_at
        FROM trace_holds
        WHERE bank_id = $1 AND trace_id = $2
        ORDER BY id
        """,
        bank_id,
        trace_id,
    )
    return [
        TraceHold(
            payment_id=row["payment_id"],
            to_bank_id=row["to_bank_id"],
            requested_paise=row["requested_paise"],
            requested_at=to_ist_iso(row["requested_at"]),
            status=row["status"],
            held_paise=row["held_paise"],
            answered_at=None if row["answered_at"] is None else to_ist_iso(row["answered_at"]),
        )
        for row in rows
    ]


async def _proposals(
    connection: asyncpg.Connection, bank_id: str, stored: list[dict[str, Any]]
) -> list[TraceProposal]:
    """
    Purpose:
        Adds to each stored proposal the decision behind it, its action and its case.

    Key logic:
        One decision of a trace concerns one account and one complaint, so it has at most one action and one case.
        All decisions are read with one query, because a trace can propose liens on many accounts.
    """
    rows = await connection.fetch(
        """
        SELECT d.id, d.case_id, d.case_kind, d.account_type, d.mule_probability, d.balance_paise,
               d.payment_amount_paise, d.complaint_ids, d.chosen_action, d.needs_approval, d.expected_harm_paise,
               d.reasons, d.candidates, d.costs_sha256, a.id AS action_id, a.status AS action_status,
               c.id AS review_case_id
        FROM decisions d
        LEFT JOIN actions a ON a.decision_id = d.id AND a.bank_id = d.bank_id
        LEFT JOIN analyst_cases c ON c.decision_id = d.id AND c.bank_id = d.bank_id
        WHERE d.bank_id = $1 AND d.id = ANY($2::bigint[])
        """,
        bank_id,
        [proposal["decision_id"] for proposal in stored if proposal["decision_id"] is not None],
    )
    by_decision = {row["id"]: row for row in rows}
    proposals = []
    for proposal in stored:
        row = by_decision.get(proposal["decision_id"])
        proposals.append(
            TraceProposal(
                account_id=proposal["account_id"],
                traced_paise=proposal["traced_paise"],
                asked_paise=proposal["asked_paise"],
                held_paise=proposal["held_paise"],
                skip_reason=proposal["skip_reason"],
                decision=None if row is None else _decision(row),
                action_id=None if row is None else row["action_id"],
                action_status=None if row is None else row["action_status"],
                case_id=None if row is None else row["review_case_id"],
            )
        )
    return proposals


def _decision(row: asyncpg.Record) -> ActionDecision:
    """The stored decision with the inputs each candidate was priced from."""
    reasons = jsonb_list(row["reasons"])
    if reasons is None:
        raise ValueError("decisions.reasons must not be NULL")
    candidates, formula_note = candidates_with_formulas(candidates_from_jsonb(row["candidates"]), row)
    return ActionDecision(
        case_id=row["case_id"],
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
    )


async def get_trace_detail(connection: asyncpg.Connection, bank_id: str, trace_id: int) -> TraceDetail:
    """
    Purpose:
        Everything one trace page shows.

    Returns:
        The trace. While it is running, interrupted or failed it has no accounts, hops or amounts, so a screen can
        only show its real state.

    Side effects / errors:
        Reads only. ApiError 404 "trace_not_found" when this bank has no such trace.
    """
    row = await connection.fetchrow(
        f"SELECT {SUMMARY_COLUMNS}, t.attempts, t.failure_reason, t.result "
        "FROM traces t WHERE t.bank_id = $1 AND t.id = $2",
        bank_id,
        trace_id,
    )
    if row is None:
        raise ApiError(404, "trace_not_found", "Trace not found")
    result: dict[str, Any] | None = None if row["result"] is None else orjson.loads(row["result"])
    holds = await _holds(connection, bank_id, trace_id)
    base = {**_summary_fields(row), "attempts": row["attempts"], "failure_reason": row["failure_reason"]}
    held_elsewhere = sum(hold.held_paise or 0 for hold in holds)
    if result is None:
        return TraceDetail(
            **base, hold_rule=None, stopped=None, accounts=[], hops=[], proposals=[], holds=holds, answer=None,
            held_here_paise=0, held_elsewhere_paise=held_elsewhere,
        )
    actions = result.get("actions", {})
    proposals = await _proposals(connection, bank_id, actions.get("proposals", []))
    return TraceDetail(
        **base,
        hold_rule=result["hold_rule"],
        stopped=TraceStopped(**{kind: _amounts(amounts) for kind, amounts in result["stopped"].items()}),
        accounts=[
            TraceAccount(
                **{
                    **account,
                    "first_traced_at": to_ist_iso(datetime.fromisoformat(account["first_traced_at"])),
                    "last_traced_at": to_ist_iso(datetime.fromisoformat(account["last_traced_at"])),
                }
            )
            for account in result["accounts"]
        ],
        hops=[TraceHop(**{**hop, "at": to_ist_iso(datetime.fromisoformat(hop["at"]))}) for hop in result["hops"]],
        proposals=proposals,
        holds=holds,
        answer=actions.get("answer", {}).get("outcome"),
        held_here_paise=sum(proposal.held_paise for proposal in proposals),
        held_elsewhere_paise=held_elsewhere,
    )


def get_recovery_curve() -> RecoveryCurve:
    """
    Purpose:
        The committed SIMULATED measurement of recovery against complaint delay.

    Side effects / errors:
        Reads one file. ApiError 503 "console_report_missing" when it is not there.
    """
    return RecoveryCurve(**read_report_file(RECOVERY_DIR, RECOVERY_FILE, "recovery curve"))
