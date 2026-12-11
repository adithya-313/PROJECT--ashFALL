# File: decisions/action_store.py
# Purpose: Writes one action choice into Postgres and reads it back. The chooser itself does no I/O, so this module
#          is the only place that turns a choice into decisions, actions and approval_tasks rows.
"""
What this file does
    decisions.action_chooser answers one case in memory. This module saves that answer: one row in decisions, the
    money-level rows the winning action really writes in actions, and one approval_tasks row when the winner needs an
    analyst. load_stored_decision reads the saved answer back.

Which actions write which rows
    no_action              writes no actions row at all.
    hold_reported_amount   writes one row per police-screened complaint, "hold_<complaint_id>", for the disputed amount.
    lien_on_disputed_amount writes one row per complaint, "lien_<complaint_id>", for the disputed amount.
    every other action     writes one row with no complaint, no encumbrance and zero amount: it stops or warns
                           without naming a sum, so there is no amount to protect.

The balance cap
    Complaints can ask for more money than the account holds. The lien and hold rows are filled in complaint order from
    a running total, and the total never passes the balance. A complaint that gets nothing writes no row, because a row
    for zero paise would claim a protection that does not exist.

What it never does
    It never writes a decision whose action is not a met candidate of the choice, and it never edits a saved row.
    Every write of one choice happens in one transaction, so a failure leaves no half-saved decision.
"""

from dataclasses import dataclass

import asyncpg

from decisions.action_chooser import (
    HOLD_ACTION_NAME,
    LIEN_ACTION_NAME,
    NO_ACTION_NAME,
    ActionCase,
    ActionChoice,
)

__all__ = [
    "StoredDecision",
    "load_stored_decision",
    "save_action_choice",
]


@dataclass(frozen=True)
class StoredDecision:
    """
    Purpose:
        One saved decision, as load_stored_decision returns it.

    Fields:
        decision_id: The decisions row id.
        chosen_action: The action the chooser chose.
        expected_harm_paise: Its expected harm, in whole paise.
        needs_approval: True when an approval task was written.
        reasons: The reason lines, in the order they were saved.
    """

    decision_id: int
    chosen_action: str
    expected_harm_paise: int
    needs_approval: bool
    reasons: tuple[str, ...]


def _winning_candidate(choice: ActionChoice) -> None:
    """
    Purpose:
        Refuses to save a choice that does not hold together: the chosen action must appear exactly once among the
        candidates, it must be a met candidate, and its harm must be the harm the choice reports.

    Inputs:
        choice: The choice to check.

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


def _action_rows(case: ActionCase, chosen_action: str) -> list[tuple[str | None, str | None, int]]:
    """
    Purpose:
        Builds the actions rows for one winning action: (complaint_id, encumbrance_id, amount_paise) in insertion order.

    Inputs:
        case: The case the choice was made for.
        chosen_action: The winning action name.

    Key logic:
        1. no_action writes nothing.
        2. A lien takes every complaint; a hold takes only the police-screened ones.
        3. Each row protects the disputed amount, capped by what the balance still has left, and the cap runs down.
        4. Any other action writes one row with no complaint, no encumbrance and zero amount.

    Returns:
        A list of triples, possibly empty. A complaint that would protect zero paise is left out.

    Side effects / errors:
        Raises ValueError when the account balance is negative, which ActionCase already refuses; the check keeps a
        hand-built case from producing negative rows.

    Constraints:
        O(number of complaints); no I/O.
    """
    if chosen_action == NO_ACTION_NAME:
        return []

    if chosen_action not in (HOLD_ACTION_NAME, LIEN_ACTION_NAME):
        return [(None, None, 0)]

    if case.balance_paise < 0:
        raise ValueError(f"balance_paise must be zero or more, got {case.balance_paise}")

    prefix = "hold" if chosen_action == HOLD_ACTION_NAME else "lien"
    remaining_paise = case.balance_paise
    rows: list[tuple[str | None, str | None, int]] = []
    for complaint in case.complaints:
        if chosen_action == HOLD_ACTION_NAME and not complaint.police_screened:
            continue
        amount_paise = min(complaint.disputed_paise, remaining_paise)
        if amount_paise <= 0:
            continue
        rows.append((complaint.complaint_id, f"{prefix}_{complaint.complaint_id}", amount_paise))
        remaining_paise -= amount_paise
    return rows


async def save_action_choice(
    connection: asyncpg.Connection,
    run_id: str,
    case: ActionCase,
    choice: ActionChoice,
) -> int:
    """
    Purpose:
        Saves one choice as one decision, its actions rows and, when needed, one approval task.

    Inputs:
        connection: An open connection; the caller owns it.
        run_id: The run the case belongs to.
        case: The case the choice answers. Its case_id must match the choice.
        choice: The chooser's answer.

    Key logic:
        1. Check the choice holds together, and check the case IDs match.
        2. Insert the decisions row and take its id.
        3. Insert one actions row per protected complaint, or the single row an unnamed action writes.
        4. Insert an approval_tasks row when the winner needs an analyst.
        All four steps run in one transaction.

    Returns:
        The new decisions row id.

    Side effects / errors:
        Writes rows. Raises ValueError for an inconsistent choice, and lets asyncpg raise on a repeated
        (run_id, bank_id, case_id), which the unique key refuses.

    Constraints:
        O(number of complaints); no I/O of its own, so the caller decides when to commit.
    """
    if choice.case_id != case.case_id:
        raise ValueError(f"choice is for case {choice.case_id!r}, but the case is {case.case_id!r}")
    _winning_candidate(choice)

    rows = _action_rows(case, choice.chosen_action)

    async with connection.transaction():
        decision_id: int = await connection.fetchval(
            """
            INSERT INTO decisions (
                run_id, bank_id, case_id, chosen_action, expected_harm_paise,
                needs_approval, expires_at_minute, reasons
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            RETURNING id
            """,
            run_id,
            case.bank_id,
            case.case_id,
            choice.chosen_action,
            choice.expected_harm_paise,
            choice.needs_approval,
            choice.expires_at_minute,
            list(choice.reasons),
        )

        if rows:
            await connection.executemany(
                """
                INSERT INTO actions (decision_id, action, complaint_id, encumbrance_id, amount_paise)
                VALUES ($1, $2, $3, $4, $5)
                """,
                [
                    (decision_id, choice.chosen_action, complaint_id, encumbrance_id, amount_paise)
                    for complaint_id, encumbrance_id, amount_paise in rows
                ],
            )

        if choice.needs_approval:
            await connection.execute(
                "INSERT INTO approval_tasks (decision_id, action) VALUES ($1, $2)",
                decision_id,
                choice.chosen_action,
            )

    return decision_id


async def load_stored_decision(
    connection: asyncpg.Connection,
    run_id: str,
    bank_id: str,
    case_id: str,
) -> StoredDecision:
    """
    Purpose:
        Reads back the one saved decision for a case.

    Inputs:
        connection: An open connection; the caller owns it.
        run_id: The run the case belongs to.
        bank_id: The bank that holds the account.
        case_id: The case reference.

    Returns:
        The StoredDecision.

    Side effects / errors:
        Raises ValueError when no decision is stored for these three keys, rather than returning nothing.

    Constraints:
        One query; no I/O of its own.
    """
    row = await connection.fetchrow(
        """
        SELECT id, chosen_action, expected_harm_paise, needs_approval, reasons
        FROM decisions
        WHERE run_id = $1 AND bank_id = $2 AND case_id = $3
        """,
        run_id,
        bank_id,
        case_id,
    )
    if row is None:
        raise ValueError(f"no decision is stored for run {run_id!r}, bank {bank_id!r}, case {case_id!r}")
    return StoredDecision(
        decision_id=row["id"],
        chosen_action=row["chosen_action"],
        expected_harm_paise=row["expected_harm_paise"],
        needs_approval=row["needs_approval"],
        reasons=tuple(row["reasons"]),
    )
