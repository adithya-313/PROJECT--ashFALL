# File: decisions/analyst_cases.py
# Purpose: Open a case for a decision that needs a second look, read the cases of one bank in the order they should
#          be reviewed, and record the verdict of a reviewer as one label.
"""
What this file does
    The action chooser decides what to do about an account. When it chose to do something, a reviewer should look
    at that account and say whether it really is a mule. This module turns such a decision into one row of
    analyst_cases and lists the waiting cases, worst first.

Which decisions become a case
    Account decisions whose chosen action is anything but no_action. A payment decision opens no case, because its
    account is the SENDER of the payment, who may be the victim: a "fraud" verdict there could mark a victim as a
    mule (issue 22-1).

How the queue is ordered
    By the harm that keeps running while the case waits, highest first.
        an action of the decision is active      the chosen action's expected harm, because it is already working
        no action of the decision is active      the harm of doing nothing, because nothing protects anybody yet
    The second line covers an action still waiting for approval, and also one that was rejected, released or has
    expired. The choice is made each time the queue is read, so an approval moves the case at once.

Capacity
    Reviewers finish a limited number of cases a day. Every open case ranked after that number is overflow, and the
    queue reports how many there are and how much harm they leave waiting.

What a verdict does
    It closes the case and writes one label about the account, "fraud" or "not_fraud". Nothing else: the actions,
    approval tasks and appeals stay as they are. Clearing a person therefore does not release their lien, which
    still needs an appeal.

What it never does
    It never edits a decision or an action, never reads the simulator's hidden truth and never reads a clock: every
    time comes from the stored rows.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import asyncpg

from core.config_validator import load_yaml
from decisions.action_chooser import ACCOUNT_KIND, NO_ACTION_NAME
from features.label_store import LabelRow, insert_labels

__all__ = [
    "ANALYST_LABEL_SOURCE",
    "CaseAlreadyDecided",
    "CaseNotFound",
    "CaseQueue",
    "PERSON_REVIEWER",
    "QueuedCase",
    "SIMULATED_REVIEWER",
    "decide_case_verdict",
    "load_daily_capacity",
    "newest_event_time",
    "open_case_for_decision",
    "read_case_queue",
]

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
CASE_QUEUE_CONFIG_PATH: Path = REPO_ROOT / "config" / "case_queue.yaml"

#: The labels.source value of every verdict written here.
ANALYST_LABEL_SOURCE: str = "analyst"

#: The two reviewers a case or an approval task can name (migration 0025).
PERSON_REVIEWER: str = "person"
SIMULATED_REVIEWER: str = "simulated_analyst"


class CaseNotFound(LookupError):
    """Raised when the bank has no case with the given id, also when the id belongs to another bank."""


class CaseAlreadyDecided(ValueError):
    """Raised when a verdict is given for a case that is already closed, so no case is ever decided twice."""


@dataclass(frozen=True)
class QueuedCase:
    """
    Purpose:
        One open case at its place in the queue.

    Fields:
        case_id: The analyst_cases row id.
        decision_id: The decision the case was opened for.
        rank: The place in the queue; 1 is reviewed first.
        over_capacity: True when the rank is beyond the daily capacity, so the case will not be reached today.
        account_id: The account under suspicion.
        account_type: 'person' or 'shop', as the bank sees it.
        chosen_action: The action the chooser chose.
        mule_probability: The calibrated probability stored on the decision.
        complaint_count: How many complaints the decision was based on.
        waiting_harm_paise: The harm that keeps running while the case waits, in whole paise.
        opened_at: When the case opened, in event time.
    """

    case_id: int
    decision_id: int
    rank: int
    over_capacity: bool
    account_id: str
    account_type: Literal["person", "shop"]
    chosen_action: str
    mule_probability: float
    complaint_count: int
    waiting_harm_paise: int
    opened_at: datetime


@dataclass(frozen=True)
class CaseQueue:
    """
    Purpose:
        The front of one bank's queue together with the totals of the whole queue.

    Fields:
        cases: The listed cases, first to review first. It may be shorter than total_open.
        total_open: Every open case of the run, listed or not.
        overflow_count: How many open cases rank beyond the capacity, listed or not.
        overflow_harm_paise: The waiting harm of those overflow cases added together, in whole paise.
    """

    cases: tuple[QueuedCase, ...]
    total_open: int
    overflow_count: int
    overflow_harm_paise: int


def load_daily_capacity(path: Path = CASE_QUEUE_CONFIG_PATH) -> int:
    """
    Purpose:
        Reads how many cases one bank's reviewers finish in a day.

    Inputs:
        path: The queue settings file, normally config/case_queue.yaml.

    Returns:
        daily_capacity_cases.value, a whole number of at least 1.

    Side effects / errors:
        Reads the file. Raises ValueError when the entry is missing, is not a whole number, or is below 1. True and
        False are refused by name, because Python would otherwise accept True as the number 1.
    """
    data = load_yaml(path)
    entry = data.get("daily_capacity_cases") if isinstance(data, dict) else None
    value = entry.get("value") if isinstance(entry, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{path}: daily_capacity_cases.value must be a whole number of at least 1, got {value!r}")
    return value


def _no_action_harm_paise(candidates_json: str, decision_id: int) -> int:
    """
    Purpose:
        Finds, in a stored decision, the expected harm of doing nothing.

    Inputs:
        candidates_json: The decisions.candidates column, a JSON array with one object per compared action.
        decision_id: The decision, used only in the error message.

    Returns:
        expected_harm_paise of the candidate named no_action, in whole paise.

    Side effects / errors:
        Raises ValueError unless exactly one such candidate is stored. The chooser always prices no_action, so
        anything else means the stored row is broken and must not be ranked with a guessed harm.
    """
    matches = [candidate for candidate in json.loads(candidates_json) if candidate["action"] == NO_ACTION_NAME]
    if len(matches) != 1:
        raise ValueError(f"decision {decision_id} stores {len(matches)} {NO_ACTION_NAME!r} candidates, expected 1")
    return int(matches[0]["expected_harm_paise"])


async def open_case_for_decision(connection: asyncpg.Connection, decision_id: int) -> int | None:
    """
    Purpose:
        Opens the review case of one saved decision, if that decision needs one.

    Inputs:
        connection: An open connection; the caller owns it and sets app.bank_id.
        decision_id: The decisions row id returned by save_action_choice.

    Key logic:
        1. Read the stored decision. The case copies its facts from there, never from the caller, so a case can
           not disagree with the decision it belongs to.
        2. Return None for a payment decision or a no_action decision: neither is reviewed.
        3. Insert the case with both harms, opened at the decision time. If the decision already has a case,
           nothing is written and the id of that case is returned, whether it is open or closed. Saving a decision
           twice therefore never reopens a case that was already decided.

    Returns:
        The analyst_cases row id, or None when the decision needs no review.

    Side effects / errors:
        Writes at most one row. Raises ValueError for an unknown decision or a broken candidate list.
    """
    decision = await connection.fetchrow(
        """
        SELECT run_id, bank_id, account_id, case_kind, chosen_action, expected_harm_paise, candidates, decided_at
        FROM decisions
        WHERE id = $1
        """,
        decision_id,
    )
    if decision is None:
        raise ValueError(f"no decision is stored with id {decision_id}")
    if decision["case_kind"] != ACCOUNT_KIND or decision["chosen_action"] == NO_ACTION_NAME:
        return None

    case_id: int | None = await connection.fetchval(
        """
        INSERT INTO analyst_cases (
            decision_id, run_id, bank_id, account_id, no_action_harm_paise, action_harm_paise, opened_at
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7)
        ON CONFLICT (decision_id) DO NOTHING
        RETURNING id
        """,
        decision_id,
        decision["run_id"],
        decision["bank_id"],
        decision["account_id"],
        _no_action_harm_paise(decision["candidates"], decision_id),
        decision["expected_harm_paise"],
        decision["decided_at"],
    )
    if case_id is None:
        case_id = await connection.fetchval("SELECT id FROM analyst_cases WHERE decision_id = $1", decision_id)
    return case_id


async def read_case_queue(
    connection: asyncpg.Connection,
    bank_id: str,
    run_id: str,
    capacity: int,
    limit: int,
) -> CaseQueue:
    """
    Purpose:
        Reads the open cases of one bank and run in review order, with the totals of the whole queue.

    Inputs:
        connection: An open connection; the caller owns it and sets app.bank_id.
        bank_id: The bank whose queue is read.
        run_id: The run whose cases are read. Runs are never mixed in one queue.
        capacity: How many cases can be reviewed in the day, at least 1.
        limit: How many cases to list, at least 1.

    Key logic:
        1. open_cases works out the waiting harm of each open case: the chosen action's harm when an action row of
           its decision is active, otherwise the harm of doing nothing.
        2. ranked numbers the cases by waiting harm (highest first), then by opening time (oldest first), then by
           id, so two equal cases always keep the same order.
        3. The outer query adds the totals as window sums. They are worked out before LIMIT is applied, so they
           describe the whole queue even when only a few cases are listed. An empty queue returns no rows and
           therefore zero totals.

    Returns:
        The CaseQueue.

    Side effects / errors:
        Reads only. Raises ValueError when capacity or limit is below 1.

    Constraints:
        One statement. It sorts every open case of the run, so its cost grows with the open cases, not the limit.
    """
    if capacity < 1:
        raise ValueError(f"capacity must be at least 1, got {capacity}")
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")

    rows = await connection.fetch(
        """
        WITH open_cases AS (
            SELECT c.id AS case_id,
                   c.decision_id,
                   c.account_id,
                   c.opened_at,
                   CASE
                       WHEN EXISTS (
                           SELECT 1
                           FROM actions a
                           WHERE a.decision_id = c.decision_id
                             AND a.bank_id = c.bank_id
                             AND a.status = 'active'
                       )
                       THEN c.action_harm_paise
                       ELSE c.no_action_harm_paise
                   END AS waiting_harm_paise
            FROM analyst_cases c
            WHERE c.bank_id = $1 AND c.run_id = $2 AND c.status = 'open'
        ),
        ranked AS (
            SELECT open_cases.*,
                   row_number() OVER (ORDER BY waiting_harm_paise DESC, opened_at, case_id) AS queue_rank
            FROM open_cases
        )
        SELECT ranked.*,
               d.account_type,
               d.chosen_action,
               d.mule_probability,
               cardinality(d.complaint_ids) AS complaint_count,
               count(*) OVER () AS total_open,
               count(*) FILTER (WHERE queue_rank > $3) OVER () AS overflow_count,
               COALESCE(sum(waiting_harm_paise) FILTER (WHERE queue_rank > $3) OVER (), 0)::bigint
                   AS overflow_harm_paise
        FROM ranked
        JOIN decisions d
          ON d.id = ranked.decision_id
         AND d.bank_id = $1
        ORDER BY queue_rank
        LIMIT $4
        """,
        bank_id,
        run_id,
        capacity,
        limit,
    )
    if not rows:
        return CaseQueue(cases=(), total_open=0, overflow_count=0, overflow_harm_paise=0)

    cases = tuple(
        QueuedCase(
            case_id=row["case_id"],
            decision_id=row["decision_id"],
            rank=row["queue_rank"],
            over_capacity=row["queue_rank"] > capacity,
            account_id=row["account_id"],
            account_type=row["account_type"],
            chosen_action=row["chosen_action"],
            mule_probability=row["mule_probability"],
            complaint_count=row["complaint_count"],
            waiting_harm_paise=row["waiting_harm_paise"],
            opened_at=row["opened_at"],
        )
        for row in rows
    )
    return CaseQueue(
        cases=cases,
        total_open=rows[0]["total_open"],
        overflow_count=rows[0]["overflow_count"],
        overflow_harm_paise=rows[0]["overflow_harm_paise"],
    )


async def newest_event_time(
    connection: asyncpg.Connection,
    bank_id: str,
    run_id: str,
    not_before: datetime,
) -> datetime:
    """
    Purpose:
        Finds the event time a person's decision is given: the newest moment this bank has seen in the run.

    Inputs:
        connection: An open connection; the caller owns it and sets app.bank_id.
        bank_id: The bank the person works for.
        run_id: The run being reviewed.
        not_before: The earliest allowed answer, normally when the case or the approval task was opened.

    Key logic:
        A stored run plays in its own time, often weeks away from today. Stamping a verdict with the wall clock
        would place its label far outside the run, and every cutoff that compares label times would be wrong.
        The answer is the latest of not_before, the run's action decisions, its payment decision requests and its
        transactions. Payments carry the run id as the first part of payment_id, which selects the run. GREATEST
        ignores a source with no rows, so the answer is not_before when the bank has nothing newer.

    Returns:
        A timezone-aware datetime that is never earlier than not_before.

    Side effects / errors:
        Reads only. Raises ValueError for a not_before without a timezone.

    Constraints:
        It scans the bank's payments, which is acceptable once per person's click. The simulated analyst passes
        its own times and never calls this.
    """
    if not_before.utcoffset() is None:
        raise ValueError(f"not_before must include a timezone, got {not_before!r}")
    newest: datetime = await connection.fetchval(
        """
        SELECT GREATEST(
            $3::timestamptz,
            (SELECT max(decided_at) FROM decisions WHERE bank_id = $1 AND run_id = $2),
            (
                SELECT max((request->>'event_time')::timestamptz)
                FROM bank_decision_requests
                WHERE bank_id = $1 AND starts_with(payment_id, $2 || '-')
            ),
            (
                SELECT max(event_time)
                FROM transactions
                WHERE bank_id = $1 AND starts_with(payment_id, $2 || '-')
            )
        )
        """,
        bank_id,
        run_id,
        not_before,
    )
    return newest


async def decide_case_verdict(
    connection: asyncpg.Connection,
    bank_id: str,
    case_id: int,
    verdict: str,
    reason: str,
    reviewer: str,
    decided_at: datetime,
) -> None:
    """
    Purpose:
        Records one reviewer's verdict: closes the case and writes exactly one label about its account.

    Inputs:
        connection: An open connection; the caller owns it and sets app.bank_id.
        bank_id: The bank the case belongs to.
        case_id: The analyst_cases row id.
        verdict: "fraud" when the account is a mule, "not_fraud" when it is not.
        reason: Why, 1 to 1000 characters that are not all blank (the database checks it).
        reviewer: PERSON_REVIEWER or SIMULATED_REVIEWER (the database checks it).
        decided_at: The event time of the verdict. It becomes the label's arrival time, so it must have a timezone
            and must not be before the case opened.

    Key logic:
        1. Lock the case row. Two reviewers deciding at the same moment are handled one after the other, and the
           second one finds the case closed.
        2. Refuse a missing case, a closed case or an impossible time.
        3. Close the case with all four verdict fields at once.
        4. Insert the label. Its id is built from the case id, so one case can only ever produce one label. It
           names no payments, because the verdict is about the account, and via carries the reviewer, so a
           simulated label can always be told from a person's.
        All of it is one transaction: if the label cannot be written, the case stays open.

    Returns:
        None.

    Side effects / errors:
        Updates one case and inserts one label. Raises CaseNotFound, CaseAlreadyDecided, or ValueError for a bad
        time, a bad verdict or a run id that cannot name a label. Raises RuntimeError when the label already
        exists although the case was open. Lets asyncpg raise when a CHECK refuses the reason or the reviewer.
    """
    if decided_at.utcoffset() is None:
        raise ValueError(f"decided_at must include a timezone, got {decided_at!r}")

    async with connection.transaction():
        case = await connection.fetchrow(
            """
            SELECT run_id, account_id, status, opened_at
            FROM analyst_cases
            WHERE id = $1 AND bank_id = $2
            FOR UPDATE
            """,
            case_id,
            bank_id,
        )
        if case is None:
            raise CaseNotFound(f"bank {bank_id!r} has no case {case_id}")
        if case["status"] != "open":
            raise CaseAlreadyDecided(f"case {case_id} is already closed")
        if decided_at < case["opened_at"]:
            raise ValueError(f"decided_at {decided_at} is before case {case_id} opened at {case['opened_at']}")

        label = LabelRow(
            run_id=case["run_id"],
            bank_id=bank_id,
            label_id=f"{case['run_id']}-case-{case_id}",
            source=ANALYST_LABEL_SOURCE,
            account_id=case["account_id"],
            payment_ids=(),
            verdict=verdict,
            arrival_time=decided_at,
            via=reviewer,
        )
        await connection.execute(
            """
            UPDATE analyst_cases
            SET status = 'closed', closed_at = $2, verdict = $3, reason = $4, reviewer = $5
            WHERE id = $1
            """,
            case_id,
            decided_at,
            verdict,
            reason,
            reviewer,
        )
        written = await insert_labels(connection, [label])
        if written != 1:
            raise RuntimeError(f"label {label.label_id!r} already exists although case {case_id} was open")
