# File: api/v1/console_shadow_log.py
# Purpose: Reads one page of the shadow log: every decision of a bank next to the outcome learned since.
#
# What this file is for, in plain English:
#   shadow_log is a database view (migration 0026) that joins what is already stored: the payment decisions, their
#   logged features, the account decisions and the labels. This file filters it, counts it and turns the rows into a
#   response. It stores nothing, and no part of the decision path calls it.

from typing import Literal

import asyncpg

from api.v1.console_models import ShadowLogItem, ShadowLogResponse
from api.v1.console_service import to_ist_iso


async def get_shadow_log(
    connection: asyncpg.Connection,
    bank_id: str,
    kind: Literal["payment", "account"] | None,
    has_outcome: bool | None,
    limit: int,
) -> ShadowLogResponse:
    """
    WHAT: Reads the newest decisions of one bank with their outcomes, and the totals over all matching decisions.

    WHY: The totals are window counts in the same statement, so the numbers and the listed rows always describe the
    same moment.

    Args:
        connection: A bank-scoped connection; the view applies its row-level security to every table it reads.
        bank_id: The bank whose log is read.
        kind: Keep only "payment" or only "account" decisions, or None for both.
        has_outcome: True keeps decisions with a known outcome, False those still waiting, None keeps both.
        limit: How many rows to list at most.

    Returns:
        The page, with zero totals when nothing matches.
    """
    rows = await connection.fetch(
        """
        SELECT s.*,
               count(*) OVER () AS total,
               count(s.outcome) OVER () AS with_outcome
        FROM shadow_log s
        WHERE s.bank_id = $1
          AND ($2::text IS NULL OR s.decision_kind = $2)
          AND ($3::boolean IS NULL OR (s.outcome IS NOT NULL) = $3)
        ORDER BY s.decided_at DESC, s.decision_kind, s.reference
        LIMIT $4
        """,
        bank_id,
        kind,
        has_outcome,
        limit,
    )
    total: int = rows[0]["total"] if rows else 0
    items = [
        ShadowLogItem(
            decision_kind=row["decision_kind"],
            run_id=row["run_id"],
            reference=row["reference"],
            account_id=row["account_id"],
            decided_at=to_ist_iso(row["decided_at"]),
            answer=row["answer"],
            decision_path=row["decision_path"],
            probability=row["probability"],
            feature_status=row["feature_status"],
            outcome=row["outcome"],
            outcome_source=row["outcome_source"],
            outcome_arrived_at=None if row["outcome_arrived_at"] is None else to_ist_iso(row["outcome_arrived_at"]),
        )
        for row in rows
    ]
    return ShadowLogResponse(
        bank_id=bank_id,
        total=total,
        with_outcome=rows[0]["with_outcome"] if rows else 0,
        truncated=total > len(items),
        items=items,
    )
