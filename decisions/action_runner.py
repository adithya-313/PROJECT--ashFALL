# File: decisions/action_runner.py
# Purpose: Decide one action case and store the answer, passing a skipped case straight through.
"""
What this file does
    This is the small bridge between the case builder and the action store for one case. An ActionCase
    goes through the chooser and is saved with the chooser's answer; a CaseSkipped is returned unchanged
    and writes nothing.

Why the time comes from the case
    ActionCase holds decided_at_minute, the whole minutes since the Unix epoch (ruling R13). The store
    needs an aware datetime, so this module rebuilds the UTC instant from that minute. That keeps the
    stored decision at exactly the case's decision time, with no clock read here.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import asyncpg

from decisions.action_cases import CaseSkipped
from decisions.action_chooser import ActionCase, choose_action
from decisions.action_config import DecisionCosts
from decisions.action_store import save_action_choice
from decisions.payment_calibration import Calibrator

__all__ = [
    "decide_and_store",
]

SECONDS_PER_MINUTE: int = 60


async def decide_and_store(
    connection: asyncpg.Connection,
    redis_client: Any,
    calibrator: Calibrator,
    costs: DecisionCosts,
    costs_sha256: str,
    run_id: str,
    bank_id: str,
    case_or_skip: ActionCase | CaseSkipped,
) -> int | CaseSkipped:
    """
    Purpose:
        Chooses an action for one case with choose_action and saves it with save_action_choice; a
        CaseSkipped passes straight through.

    Inputs:
        connection: An open connection; the caller owns it and sets app.bank_id.
        redis_client: Redis client, kept in the signature for the shared per-case call path.
        calibrator: The account calibrator, kept in the signature for the shared per-case call path.
        costs: The checked cost policy passed to choose_action.
        costs_sha256: The hash of the cost file bytes, stored on the decision.
        run_id: The run the case belongs to.
        bank_id: The bank the caller is scoped to, kept in the signature for the shared per-case call path.
        case_or_skip: The case built by decisions.action_cases, or its CaseSkipped answer.

    Key logic:
        1. If case_or_skip is a CaseSkipped, return it without touching the database.
        2. Run choose_action on the ActionCase.
        3. Rebuild the aware UTC decision time from the case's decided_at_minute (R13).
        4. Save the choice with save_action_choice and return the decision row id.

    Returns:
        The decisions row id, or the CaseSkipped that came in.

    Side effects / errors:
        Writes one decision with its action rows through save_action_choice. Lets ValueError from the
        chooser or the store out unchanged.
    """
    if isinstance(case_or_skip, CaseSkipped):
        return case_or_skip

    choice = choose_action(case_or_skip, costs)
    decided_at = datetime.fromtimestamp(case_or_skip.decided_at_minute * SECONDS_PER_MINUTE, tz=timezone.utc)
    return await save_action_choice(connection, run_id, case_or_skip, choice, decided_at, costs_sha256)
