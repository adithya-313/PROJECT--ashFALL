# File: api/v1/console_copilot.py
# Purpose: The copilot's explanation of a case for the case page, with the check of every value (Level 25u).
"""
What this file does
    It only reads. The explanation was written and checked by decisions/case_copilot.py and is stored in
    case_explanations; the page shows exactly that, and which values were verified.

What it never sends
    A text that did not pass its check. The page then says that there is no checked explanation, and why in general
    words. Sending the text with a warning would put a wrong number in front of a reviewer.

"Since then"
    The explanation belongs to the decision. Scores the account got after it are sent apart, so nobody can take them
    for the reason of the decision. They are raw scores, so the raw score of the decision is sent beside them when it
    is known: a raw score must not be compared with a probability.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

import asyncpg
import orjson
from fastapi import Request

from api.v1.console_account_risk import read_account_risk
from api.v1.console_models import AccountRiskPoint, ConsoleModel
from api.v1.console_service import to_ist_iso
from api.v1.errors import ApiError

__all__ = ["CaseExplanation", "get_case_explanation"]


class ExplanationPiece(ConsoleModel):
    """A part of a sentence. `fact` names the stored value it shows; it is null for ordinary words."""

    text: str
    fact: str | None


class ExplanationClaim(ConsoleModel):
    """One stored value of the text, and the result of its check. `table` and `column` say where it was read."""

    fact: str
    shown: str
    verified: bool
    table: str
    column: str


class DecisionScore(ConsoleModel):
    """
    The score the decision used. `source` and `scored_at` are null for a decision that did not record them.
    `raw_score` is only known when the reasons could be verified.
    """

    probability: float
    source: Literal["live", "day_close"] | None
    scored_at: str | None
    raw_score: float | None


class SinceThen(ConsoleModel):
    """
    Scores of the account from after the decision's one, oldest first. `state` is "unavailable" when the store of the
    scores did not answer, which is not the same as "none".
    """

    state: Literal["scored", "none", "unavailable"]
    points: list[AccountRiskPoint]


class CaseExplanation(ConsoleModel):
    """
    The answer of GET /v1/console/{bank_id}/cases/{case_id}/explanation.

    Fields:
        state: checked    the text passed its check and is in `sentences`
               refused    the model wrote something that did not pass, so there is no text
               waiting    nothing has been written yet, or the copilot is off
        sentences, cautions: The text, and what is not known about the case. Both empty unless state is "checked".
        claims: Every stored value in them.
        reasons: Whether the reasons for the score were verified, or null when nobody has looked yet.
        score: The score the decision used.
        since_then: Newer scores of the account.
        written_at, model, prompt: Where the text comes from. Null while waiting.
    """

    case_id: int
    state: Literal["checked", "refused", "waiting"]
    sentences: list[list[ExplanationPiece]]
    cautions: list[list[ExplanationPiece]]
    claims: list[ExplanationClaim]
    reasons: Literal["verified", "not_verified"] | None
    score: DecisionScore
    since_then: SinceThen
    written_at: str | None
    model: str | None
    prompt: str | None


def _pieces(text: str) -> list[list[ExplanationPiece]]:
    """Reads the stored sentences."""
    return [[ExplanationPiece(**piece) for piece in sentence] for sentence in orjson.loads(text)]


async def _since_then(request: Request, row: asyncpg.Record) -> SinceThen:
    """The account's scores for moments after the one of the decision's score. Without that moment none can be told."""
    if row["risk_scored_at"] is None:
        return SinceThen(state="none", points=[])
    history = await read_account_risk(request, row["run_id"], row["bank_id"], row["account_id"])
    if history.state == "unavailable":
        return SinceThen(state="unavailable", points=[])
    newer = [point for point in history.points if datetime.fromisoformat(point.moment) > row["risk_scored_at"]]
    return SinceThen(state="scored" if newer else "none", points=newer)


async def get_case_explanation(
    request: Request, connection: asyncpg.Connection, bank_id: str, case_id: int
) -> CaseExplanation:
    """
    Purpose:
        Everything the copilot panel shows for one case.

    Inputs:
        request: Gives access to the Redis client of the app, for the newer scores.
        connection: A connection with the rights of this bank only.
        bank_id, case_id: The case.

    Side effects / errors:
        Reads only. ApiError 404 "case_not_found" when this bank has no such case. A Redis that does not answer is not
        an error: only the newer scores are then marked as unavailable.
    """
    row: Any = await connection.fetchrow(
        """
        SELECT c.run_id, c.bank_id, c.account_id, d.mule_probability, d.risk_source, d.risk_scored_at,
               r.status AS reasons, r.recomputed_score, e.status, e.sentences, e.cautions, e.claims, e.created_at,
               e.model, e.prompt_name, e.prompt_version
        FROM analyst_cases c
        JOIN decisions d ON d.id = c.decision_id AND d.bank_id = c.bank_id
        LEFT JOIN case_reasons r ON r.case_id = c.id
        LEFT JOIN case_explanations e ON e.case_id = c.id
        WHERE c.bank_id = $1 AND c.id = $2
        """,
        bank_id, case_id,
    )
    if row is None:
        raise ApiError(404, "case_not_found", "Case not found")
    written = row["status"] is not None
    checked = row["status"] == "grounded"
    return CaseExplanation(
        case_id=case_id,
        state="checked" if checked else "refused" if written else "waiting",
        sentences=_pieces(row["sentences"]) if checked else [],
        cautions=_pieces(row["cautions"]) if checked else [],
        claims=[
            ExplanationClaim(
                fact=claim["fact"], shown=claim["shown"], verified=claim["verified"], table=claim["table"],
                column=claim["column"],
            )
            for claim in orjson.loads(row["claims"])
        ] if checked else [],
        reasons=row["reasons"],
        score=DecisionScore(
            probability=row["mule_probability"],
            source=row["risk_source"],
            scored_at=None if row["risk_scored_at"] is None else to_ist_iso(row["risk_scored_at"]),
            raw_score=row["recomputed_score"] if row["reasons"] == "verified" else None,
        ),
        since_then=await _since_then(request, row),
        written_at=to_ist_iso(row["created_at"]) if written else None,
        model=row["model"],
        prompt=f"{row['prompt_name']} v{row['prompt_version']}" if written else None,
    )
