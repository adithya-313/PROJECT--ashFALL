# File: decisions/action_store.py
# Purpose: Saves one action-choice answer into Postgres as a decision snapshot, its action rows, per-action
#          approval tasks and appeals, and reads the saved decision back.
"""
What this file does
    decisions.action_chooser answers one case in memory. This module saves that answer: one row in decisions
    holding the case snapshot and the chooser's answer, the money-level rows the winning action really writes in
    actions, one approval_tasks row per action row when an analyst must review it, and appeals on an active
    action. load_stored_decision reads the saved decision and its actions back.

Which actions write which action rows
    no_action              writes no actions row at all.
    hold_reported_amount   writes one row per police-screened complaint, "hold_<complaint_id>".
    lien_on_disputed_amount writes one row per complaint, "lien_<complaint_id>".
    every other action     writes one row with no complaint and no encumbrance, for the winner's protected sum.

The balance cap
    Complaints can ask for more money than the account holds. The lien and hold rows are filled in complaint order
    from a running total, and the total never passes the balance. A complaint whose capped amount is zero still
    gets its row with amount 0, so every complaint stays traceable in the table.

Life cycle of an action row
    An action starts 'pending_approval' when the winner needs an analyst and 'active' otherwise. record_approval
    moves a pending action to 'active' (approved) or 'rejected' (rejected). open_appeal adds an 'open' appeal to
    an 'active' action, and resolve_appeal either upholds the action or releases it, which fills released_at.

What it never does
    It never writes a decision whose action is not a met candidate of the choice, it never edits a saved
    decision, and it never creates a second decision for the same (run_id, bank_id, case_id). Every call that
    writes runs in one transaction, so a failure leaves no half-saved decision.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

import asyncpg

from decisions.action_chooser import (
    HOLD_ACTION_NAME,
    LIEN_ACTION_NAME,
    NO_ACTION_NAME,
    ActionCase,
    ActionChoice,
    CandidateAction,
)

__all__ = [
    "StoredAction",
    "StoredDecision",
    "costs_file_sha256",
    "load_stored_decision",
    "open_appeal",
    "record_approval",
    "resolve_appeal",
    "save_action_choice",
]


@dataclass(frozen=True)
class StoredAction:
    """
    Purpose:
        One saved actions row, as load_stored_decision returns it.

    Fields:
        id: The actions row id.
        action: The winning action name the row belongs to.
        account_id: The account the action applies to.
        complaint_id: The complaint this row protects, or None for an action not tied to a complaint.
        encumbrance_id: The encumbrance name ("lien_<id>" or "hold_<id>"), or None.
        amount_paise: The money this row protects, in whole paise. Zero is a real value for a capped-out complaint.
        status: 'pending_approval', 'active', 'rejected', 'released' or 'expired'.
        starts_at: When the action starts.
        expires_at: When the action must be looked at again.
        released_at: When the action was released, or None while it is not released.
    """

    id: int
    action: str
    account_id: str
    complaint_id: str | None
    encumbrance_id: str | None
    amount_paise: int
    status: str
    starts_at: datetime
    expires_at: datetime
    released_at: datetime | None


@dataclass(frozen=True)
class StoredDecision:
    """
    Purpose:
        One saved decision with its action rows, as load_stored_decision returns it.

    Fields:
        decision_id: The decisions row id.
        chosen_action: The action the chooser chose.
        expected_harm_paise: Its expected harm, in whole paise.
        needs_approval: True when the winner needed an analyst.
        reasons: The reason lines, in the order they were saved.
        actions: The saved actions rows, in insertion order (complaint order for a lien or hold).
        risk_source: The account score the decision was made with: "day_close" or "live". None when it was not
            recorded: a payment case, or a decision from before migration 0028.
        risk_scored_at: The moment that score looked at, or None.
    """

    decision_id: int
    chosen_action: str
    expected_harm_paise: int
    needs_approval: bool
    reasons: tuple[str, ...]
    actions: tuple[StoredAction, ...]
    risk_source: str | None
    risk_scored_at: datetime | None


def costs_file_sha256(path: Path) -> str:
    """
    Purpose:
        Computes the SHA-256 hash of the cost file bytes, so a saved decision records which cost numbers it used.

    Inputs:
        path: The cost file to hash, normally config/decision_costs.yaml.

    Returns:
        The hash as 64 lower-case hex characters, the shape the decisions.costs_sha256 CHECK accepts.

    Side effects / errors:
        Reads the file. Lets OSError out when the file cannot be read.

    Constraints:
        O(file size); the whole file is read once.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _winner_candidate(choice: ActionChoice) -> CandidateAction:
    """
    Purpose:
        Refuses to save a choice that does not hold together: the chosen action must appear exactly once among the
        candidates, it must be a met candidate, and its harm and approval flag must be the ones the choice reports.

    Inputs:
        choice: The choice to check.

    Returns:
        The winning CandidateAction, so the caller can read its protected sum.

    Side effects / errors:
        Raises ValueError naming the inconsistency, so a broken choice never reaches the database.

    Constraints:
        O(number of candidates); no I/O.
    """
    matches = [candidate for candidate in choice.candidates if candidate.action == choice.chosen_action]
    if len(matches) != 1:
        raise ValueError(
            f"choice for case {choice.case_id!r} has {len(matches)} candidates for {choice.chosen_action!r}, expected 1"
        )
    winner = matches[0]
    if not winner.precondition_met:
        raise ValueError(
            f"choice for case {choice.case_id!r} uses {choice.chosen_action!r}, whose precondition is not met"
        )
    if winner.expected_harm_paise != choice.expected_harm_paise:
        raise ValueError(
            f"choice for case {choice.case_id!r} reports {choice.expected_harm_paise} paise for "
            f"{choice.chosen_action!r}, but the candidate says {winner.expected_harm_paise}"
        )
    if winner.needs_approval != choice.needs_approval:
        raise ValueError(
            f"choice for case {choice.case_id!r} reports needs_approval={choice.needs_approval} for "
            f"{choice.chosen_action!r}, but the candidate says {winner.needs_approval}"
        )
    return winner


def _action_rows(
    case: ActionCase,
    choice: ActionChoice,
    winner: CandidateAction,
) -> list[tuple[str | None, str | None, int]]:
    """
    Purpose:
        Builds the actions rows for one winning action: (complaint_id, encumbrance_id, amount_paise) in
        insertion order.

    Inputs:
        case: The case the choice was made for.
        choice: The chooser's answer; its chosen_action picks the row rule.
        winner: The winning candidate, whose protected sum an unnamed action records.

    Key logic:
        1. no_action writes nothing.
        2. A lien takes every complaint; a hold takes only the police-screened ones.
        3. Each row protects the disputed amount, capped by what the balance still has left, and the cap runs
           down in complaint order. A complaint whose capped amount is zero still gets its row with amount 0,
           so every complaint stays traceable.
        4. Any other action writes one row with no complaint, no encumbrance and the winner's protected sum.

    Returns:
        A list of triples, possibly empty.

    Side effects / errors:
        Raises ValueError when the account balance is negative, which ActionCase already refuses; the check keeps
        a hand-built case from producing negative rows.

    Constraints:
        O(number of complaints); no I/O.
    """
    if choice.chosen_action == NO_ACTION_NAME:
        return []

    if choice.chosen_action not in (HOLD_ACTION_NAME, LIEN_ACTION_NAME):
        return [(None, None, winner.protected_paise)]

    if case.balance_paise < 0:
        raise ValueError(f"balance_paise must be zero or more, got {case.balance_paise}")

    prefix = "hold" if choice.chosen_action == HOLD_ACTION_NAME else "lien"
    remaining_paise = case.balance_paise
    rows: list[tuple[str | None, str | None, int]] = []
    for complaint in case.complaints:
        if choice.chosen_action == HOLD_ACTION_NAME and not complaint.police_screened:
            continue
        amount_paise = min(complaint.disputed_paise, remaining_paise)
        rows.append((complaint.complaint_id, f"{prefix}_{complaint.complaint_id}", amount_paise))
        remaining_paise -= amount_paise
    return rows


async def save_action_choice(
    connection: asyncpg.Connection,
    run_id: str,
    case: ActionCase,
    choice: ActionChoice,
    decided_at: datetime,
    costs_sha256: str,
) -> int:
    """
    Purpose:
        Saves one choice as one decision snapshot, its actions rows and, when needed, one open approval task per
        action row.

    Inputs:
        connection: An open connection; the caller owns it and sets app.bank_id.
        run_id: The run the case belongs to.
        case: The case the choice answers. Its case_id must match the choice.
        choice: The chooser's answer.
        decided_at: When the decision is made; it must carry a timezone.
        costs_sha256: The hash of the cost file the chooser used (see costs_file_sha256).

    Key logic:
        1. Check the case IDs match, decided_at has a timezone, and the choice holds together.
        2. Insert the decisions row with the case snapshot, the reasons array and the candidate array (every
           CandidateAction field of all eight candidates, in severity order). If the same (run_id, bank_id,
           case_id) is already stored, write nothing else and return the stored id.
        3. expires_at is decided_at plus the winner's lifetime: the gap between the choice expiry minute and the
           case decision minute. An action row starts at decided_at and ends at the same expires_at.
        4. Insert the actions rows in complaint order: status 'pending_approval' when the winner needs an
           analyst, otherwise 'active'.
        5. When the winner needs approval, insert one 'open' approval_tasks row per action row, created at
           decided_at.
        Steps 2 to 5 run in one transaction.

    Returns:
        The decisions row id, new or already stored.

    Side effects / errors:
        Writes rows. Raises ValueError for a mismatched case, a naive decided_at or an inconsistent choice.
        Lets asyncpg raise when the database refuses a row.

    Constraints:
        O(number of complaints); one transaction around the caller's statements.
    """
    if choice.case_id != case.case_id:
        raise ValueError(f"choice is for case {choice.case_id!r}, but the case is {case.case_id!r}")
    if decided_at.utcoffset() is None:
        raise ValueError(f"decided_at must include a timezone, got {decided_at!r}")

    winner = _winner_candidate(choice)
    rows = _action_rows(case, choice, winner)

    lifetime_minutes = choice.expires_at_minute - case.decided_at_minute
    expires_at = decided_at + timedelta(minutes=lifetime_minutes)
    action_status = "pending_approval" if choice.needs_approval else "active"
    complaint_ids = [complaint.complaint_id for complaint in case.complaints]
    reasons_json = json.dumps(list(choice.reasons))
    candidates_json = json.dumps([asdict(candidate) for candidate in choice.candidates])

    async with connection.transaction():
        decision_id: int | None = await connection.fetchval(
            """
            INSERT INTO decisions (
                run_id, bank_id, case_id, account_id, case_kind, account_type,
                mule_probability, balance_paise, payment_amount_paise, complaint_ids,
                chosen_action, needs_approval, expected_harm_paise,
                reasons, candidates, costs_sha256, decided_at, expires_at,
                risk_source, risk_scored_at
            )
            VALUES (
                $1, $2, $3, $4, $5, $6,
                $7, $8, $9, $10,
                $11, $12, $13,
                $14::jsonb, $15::jsonb, $16, $17, $18,
                $19, $20
            )
            ON CONFLICT (run_id, bank_id, case_id) DO NOTHING
            RETURNING id
            """,
            run_id,
            case.bank_id,
            case.case_id,
            case.account_id,
            case.case_kind,
            case.account_type,
            case.mule_probability,
            case.balance_paise,
            case.payment_amount_paise,
            complaint_ids,
            choice.chosen_action,
            choice.needs_approval,
            choice.expected_harm_paise,
            reasons_json,
            candidates_json,
            costs_sha256,
            decided_at,
            expires_at,
            case.risk_source,
            case.risk_scored_at,
        )

        if decision_id is None:
            existing_id: int | None = await connection.fetchval(
                """
                SELECT id FROM decisions
                WHERE run_id = $1 AND bank_id = $2 AND case_id = $3
                """,
                run_id,
                case.bank_id,
                case.case_id,
            )
            if existing_id is None:
                raise ValueError(
                    f"decision for run {run_id!r}, bank {case.bank_id!r}, case {case.case_id!r} "
                    "is not stored after ON CONFLICT DO NOTHING"
                )
            return existing_id

        for complaint_id, encumbrance_id, amount_paise in rows:
            action_id: int = await connection.fetchval(
                """
                INSERT INTO actions (
                    decision_id, run_id, bank_id, account_id, action, complaint_id,
                    encumbrance_id, amount_paise, status, starts_at, expires_at
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                RETURNING id
                """,
                decision_id,
                run_id,
                case.bank_id,
                case.account_id,
                choice.chosen_action,
                complaint_id,
                encumbrance_id,
                amount_paise,
                action_status,
                decided_at,
                expires_at,
            )
            if choice.needs_approval:
                await connection.execute(
                    """
                    INSERT INTO approval_tasks (action_id, run_id, bank_id, status, created_at)
                    VALUES ($1, $2, $3, 'open', $4)
                    """,
                    action_id,
                    run_id,
                    case.bank_id,
                    decided_at,
                )

    return decision_id


async def record_approval(
    connection: asyncpg.Connection,
    task_id: int,
    approved: bool,
    resolved_at: datetime,
    *,
    reason: str | None = None,
    reviewer: str | None = None,
) -> None:
    """
    Purpose:
        Resolves one open approval task. Approval makes its action active; rejection rejects the action.

    Inputs:
        connection: An open connection; the caller owns it and sets app.bank_id.
        task_id: The approval_tasks row id.
        approved: True to approve, False to reject.
        resolved_at: When the analyst decided; stored on the task.
        reason: Why, stored on the task; the database requires 1 to 1000 characters that are not all blank. None
            stores no reason, which is what callers from before Level 22 do.
        reviewer: 'person' or 'simulated_analyst', stored on the task, or None.

    Key logic:
        1. Lock the task row and read its status. A missing task or a task that is not 'open' raises ValueError,
           so a task is never resolved twice.
        2. An approved task becomes 'approved' and its action becomes 'active'.
        3. A rejected task becomes 'rejected' and its action becomes 'rejected'.
        Both updates run in one transaction. No label is written: approving an action is not a verdict about the
        account (decisions/analyst_cases.py writes those).

    Returns:
        None.

    Side effects / errors:
        Updates the task and its action. Raises ValueError for a missing or already resolved task.

    Constraints:
        Two UPDATE statements; O(1).
    """
    async with connection.transaction():
        task_row = await connection.fetchrow(
            """
            SELECT action_id, status FROM approval_tasks
            WHERE id = $1
            FOR UPDATE
            """,
            task_id,
        )
        if task_row is None:
            raise ValueError(f"no approval task is stored with id {task_id}")
        if task_row["status"] != "open":
            raise ValueError(f"approval task {task_id} is {task_row['status']!r}, not 'open'")

        task_status = "approved" if approved else "rejected"
        action_status = "active" if approved else "rejected"

        await connection.execute(
            "UPDATE approval_tasks SET status = $2, resolved_at = $3, reason = $4, reviewer = $5 WHERE id = $1",
            task_id,
            task_status,
            resolved_at,
            reason,
            reviewer,
        )
        await connection.execute(
            "UPDATE actions SET status = $2 WHERE id = $1",
            task_row["action_id"],
            action_status,
        )


async def open_appeal(
    connection: asyncpg.Connection,
    action_id: int,
    reason: str,
    opened_at: datetime,
) -> int:
    """
    Purpose:
        Opens one appeal against an active action row.

    Inputs:
        connection: An open connection; the caller owns it and sets app.bank_id.
        action_id: The actions row being appealed.
        reason: Why the action is appealed; the database requires 1 to 1000 non-blank characters.
        opened_at: When the appeal is opened.

    Key logic:
        1. Read the action's status, run_id and bank_id. A missing action or an action that is not 'active'
           raises ValueError, so a pending, rejected or released action cannot be appealed.
        2. Insert an 'open' appeal that copies the action's run and bank.
        Both steps run in one transaction. A second open appeal on the same action is refused by the partial
        unique index, which asyncpg raises as UniqueViolationError.

    Returns:
        The new appeals row id.

    Side effects / errors:
        Writes one appeals row. Raises ValueError for a missing or non-active action.

    Constraints:
        Two statements; O(1).
    """
    async with connection.transaction():
        action_row = await connection.fetchrow(
            "SELECT run_id, bank_id, status FROM actions WHERE id = $1",
            action_id,
        )
        if action_row is None:
            raise ValueError(f"no action is stored with id {action_id}")
        if action_row["status"] != "active":
            raise ValueError(f"action {action_id} is {action_row['status']!r}, not 'active'")

        appeal_id: int = await connection.fetchval(
            """
            INSERT INTO appeals (action_id, run_id, bank_id, reason, status, opened_at)
            VALUES ($1, $2, $3, $4, 'open', $5)
            RETURNING id
            """,
            action_id,
            action_row["run_id"],
            action_row["bank_id"],
            reason,
            opened_at,
        )
    return appeal_id


async def resolve_appeal(
    connection: asyncpg.Connection,
    appeal_id: int,
    release: bool,
    resolved_at: datetime,
) -> None:
    """
    Purpose:
        Resolves one open appeal. A release frees the appealed action; an uphold keeps it in place.

    Inputs:
        connection: An open connection; the caller owns it and sets app.bank_id.
        appeal_id: The appeals row id.
        release: True to release the action, False to uphold it.
        resolved_at: When the appeal was decided; stored on the appeal and, on release, as the action's
            released_at.

    Key logic:
        1. Lock the appeal row and read its status. A missing appeal or an appeal that is not 'open' raises
           ValueError, so an appeal is never resolved twice.
        2. On release, the appeal becomes 'released' and its action becomes 'released' with released_at set to
           resolved_at; the actions CHECK requires released_at exactly when the status is 'released'.
        3. On uphold, the appeal becomes 'upheld' and the action is not changed.
        Both updates run in one transaction.

    Returns:
        None.

    Side effects / errors:
        Updates the appeal and, on release, its action. Raises ValueError for a missing or already resolved
        appeal.

    Constraints:
        One or two UPDATE statements; O(1).
    """
    async with connection.transaction():
        appeal_row = await connection.fetchrow(
            """
            SELECT action_id, status FROM appeals
            WHERE id = $1
            FOR UPDATE
            """,
            appeal_id,
        )
        if appeal_row is None:
            raise ValueError(f"no appeal is stored with id {appeal_id}")
        if appeal_row["status"] != "open":
            raise ValueError(f"appeal {appeal_id} is {appeal_row['status']!r}, not 'open'")

        if release:
            await connection.execute(
                "UPDATE appeals SET status = 'released', resolved_at = $2 WHERE id = $1",
                appeal_id,
                resolved_at,
            )
            await connection.execute(
                "UPDATE actions SET status = 'released', released_at = $2 WHERE id = $1",
                appeal_row["action_id"],
                resolved_at,
            )
        else:
            await connection.execute(
                "UPDATE appeals SET status = 'upheld', resolved_at = $2 WHERE id = $1",
                appeal_id,
                resolved_at,
            )


async def load_stored_decision(
    connection: asyncpg.Connection,
    run_id: str,
    bank_id: str,
    case_id: str,
) -> StoredDecision:
    """
    Purpose:
        Reads back the one saved decision for a case together with its action rows.

    Inputs:
        connection: An open connection; the caller owns it.
        run_id: The run the case belongs to.
        bank_id: The bank that holds the account.
        case_id: The case reference.

    Key logic:
        1. Read the decisions row for the three keys.
        2. Parse its JSONB reasons array back into a tuple of lines.
        3. Read its actions rows in insertion order, which is complaint order for a lien or hold.

    Returns:
        The StoredDecision with its actions.

    Side effects / errors:
        Raises ValueError when no decision is stored for these three keys, rather than returning nothing.

    Constraints:
        Two queries; O(number of actions).
    """
    row = await connection.fetchrow(
        """
        SELECT id, chosen_action, expected_harm_paise, needs_approval, reasons, risk_source, risk_scored_at
        FROM decisions
        WHERE run_id = $1 AND bank_id = $2 AND case_id = $3
        """,
        run_id,
        bank_id,
        case_id,
    )
    if row is None:
        raise ValueError(f"no decision is stored for run {run_id!r}, bank {bank_id!r}, case {case_id!r}")

    action_rows = await connection.fetch(
        """
        SELECT id, action, account_id, complaint_id, encumbrance_id, amount_paise, status, starts_at, expires_at,
               released_at
        FROM actions
        WHERE decision_id = $1
        ORDER BY id
        """,
        row["id"],
    )
    stored_actions = tuple(
        StoredAction(
            id=action_row["id"],
            action=action_row["action"],
            account_id=action_row["account_id"],
            complaint_id=action_row["complaint_id"],
            encumbrance_id=action_row["encumbrance_id"],
            amount_paise=action_row["amount_paise"],
            status=action_row["status"],
            starts_at=action_row["starts_at"],
            expires_at=action_row["expires_at"],
            released_at=action_row["released_at"],
        )
        for action_row in action_rows
    )
    # reasons is a JSONB array written from choice.reasons, so parsing gives back those reason lines in order.
    reasons: tuple[str, ...] = tuple(json.loads(row["reasons"]))
    return StoredDecision(
        decision_id=row["id"],
        chosen_action=row["chosen_action"],
        expected_harm_paise=row["expected_harm_paise"],
        needs_approval=row["needs_approval"],
        reasons=reasons,
        actions=stored_actions,
        risk_source=row["risk_source"],
        risk_scored_at=row["risk_scored_at"],
    )
