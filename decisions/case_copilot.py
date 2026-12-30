# File: decisions/case_copilot.py
# Purpose: Have the language model explain a case, check every value of the text, and store both once.
"""
What this file does
    explain_case is the whole way of one explanation: read the stored facts, ask the model through llm/, check the
    values of the model's text and of our own cautions, store the result (migration 0030).
    explain_new_cases does this for every case of a bank that has reasons but no explanation yet.

Nobody waits for it
    A case is opened, reviewed and decided without its explanation. No database transaction is open while the model
    writes, because that can take many seconds.

When something goes wrong
    model cannot be reached   nothing is stored, LlmUnavailable is raised, and the case is tried again later
    answer not usable         stored as bad_answer without a text. The model works the same way each time, so asking
                              again would give the same answer
    a value does not match    stored as not_grounded. It is counted, and never shown as an explanation

Read next
    decisions/copilot_facts.py for the facts, llm/grounded_writer.py for the call and its checks.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from decisions.copilot_facts import CaseSheets, StoredValues, read_case_sheets
from decisions.trace_store import BankSession
from llm.client import LlmBadAnswer, LlmClient
from llm.grounded_writer import GroundedText, Prompt, write_grounded
from llm.grounding import Claim, GroundingReport, Piece, check_grounding, fill_sentences
from llm.settings import LlmSettings
from llm.tracing import Tracer

__all__ = ["Copilot", "explain_case", "explain_new_cases"]

#: How many cases one call of explain_new_cases looks up at most. It only bounds the list held in memory.
CASES_PER_ROUND = 100


@dataclass(frozen=True)
class Copilot:
    """
    What every explanation needs: the model, its limits, the instruction, and where calls are recorded.
    rest_seconds is the pause after every explanation (config/llm.yaml). The evaluation works without one.
    """

    client: LlmClient
    settings: LlmSettings
    prompt: Prompt
    tracer: Tracer | None = None
    rest_seconds: float = 0


def _pieces_json(sentences: Sequence[Sequence[Piece]]) -> str:
    """Sentences as they are stored: a list of lists of {text, fact}."""
    return json.dumps([[{"text": piece.text, "fact": piece.fact_name} for piece in one] for one in sentences])


def _claims_json(claims: Sequence[Claim]) -> str:
    """The checked values as they are stored, each with the place it was read from."""
    return json.dumps([
        {
            "fact": claim.fact_name, "shown": claim.shown, "verified": claim.verified, "problem": claim.problem,
            "table": claim.source.table, "row": claim.source.row, "column": claim.source.column,
        }
        for claim in claims
    ])


async def _check_cautions(
    sheets: CaseSheets, read_stored: StoredValues
) -> tuple[tuple[tuple[Piece, ...], ...], tuple[Claim, ...]]:
    """Fills our own sentences and checks their values like those of the model."""
    if sheets.caution_facts is None:
        return tuple((Piece(text[0].upper() + text[1:]),) for text in sheets.cautions), ()
    filled = fill_sentences(sheets.cautions, sheets.caution_facts)
    return filled, (await check_grounding(filled, sheets.caution_facts, read_stored)).claims


def _problem_of(report: GroundingReport, caution_claims: Sequence[Claim]) -> str | None:
    """Says in one line why a text may not be shown, or None when everything is in order."""
    parts = []
    wrong = [claim.fact_name for claim in (*report.claims, *caution_claims) if not claim.verified]
    if wrong:
        parts.append(f"not the stored value: {', '.join(wrong)}")
    if report.invented:
        parts.append(f"numbers written by the model: {', '.join(report.invented)}")
    if report.missing:
        parts.append(f"not mentioned: {', '.join(report.missing)}")
    return "; ".join(parts) or None


async def explain_case(session: BankSession, bank_id: str, case_id: int, copilot: Copilot) -> str:
    """
    Purpose:
        Writes, checks and stores the explanation of one case.

    Inputs:
        session: Opens transactions with the rights of this bank only.
        bank_id, case_id: The case; its reasons must be stored already.
        copilot: The model and its instruction.

    Returns:
        What was stored: grounded, not_grounded or bad_answer.

    Side effects / errors:
        One model call and one new row. A case that has an explanation already keeps it. Raises LlmUnavailable when
        the model cannot be reached, and what read_case_sheets raises; then nothing is stored.
    """
    async with session() as connection:
        sheets = await read_case_sheets(connection, bank_id, case_id)
    read_stored = StoredValues(session, bank_id)

    written: GroundedText | None = None
    problem: str | None
    try:
        written = await write_grounded(
            copilot.client, copilot.settings, copilot.prompt, sheets.for_model, read_stored,
            subject=f"{bank_id} decision {sheets.decision_id}", tracer=copilot.tracer,
        )
    except LlmBadAnswer as error:
        problem = str(error)
    cautions, caution_claims = await _check_cautions(sheets, read_stored)

    claims: tuple[Claim, ...] = caution_claims
    if written is None:
        status = "bad_answer"
    else:
        claims = written.report.claims + caution_claims
        problem = _problem_of(written.report, caution_claims)
        status = "grounded" if problem is None else "not_grounded"

    answer: Any = None if written is None else written.answer
    async with session() as connection:
        await connection.execute(
            """
            INSERT INTO case_explanations (
                case_id, run_id, bank_id, status, problem, sentences, cautions, claims, prompt_name, prompt_version,
                prompt_sha256, model, prompt_tokens, answer_tokens, seconds, call_id
            )
            VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8::jsonb, $9, $10, $11, $12, $13, $14, $15, $16)
            ON CONFLICT (case_id) DO NOTHING
            """,
            case_id, sheets.run_id, bank_id, status, problem,
            _pieces_json(() if written is None else written.sentences), _pieces_json(cautions), _claims_json(claims),
            copilot.prompt.name, copilot.prompt.version, copilot.prompt.sha256,
            None if answer is None else answer.model,
            None if answer is None else answer.prompt_tokens,
            None if answer is None else answer.answer_tokens,
            None if answer is None else answer.seconds,
            None if written is None else written.call_id,
        )
    return status


async def explain_new_cases(session: BankSession, bank_id: str, copilot: Copilot) -> dict[str, int]:
    """
    Explains the bank's cases that have reasons but no explanation yet, the oldest first, one after the other.

    Returns how many ended in each state. Raises LlmUnavailable at the first call the model does not answer: the next
    ones would wait for it in vain too.
    """
    async with session() as connection:
        rows = await connection.fetch(
            """
            SELECT r.case_id FROM case_reasons r
            WHERE r.bank_id = $1 AND NOT EXISTS (SELECT 1 FROM case_explanations e WHERE e.case_id = r.case_id)
            ORDER BY r.case_id LIMIT $2
            """,
            bank_id, CASES_PER_ROUND,
        )
    counts: dict[str, int] = {}
    for row in rows:
        status = await explain_case(session, bank_id, row["case_id"], copilot)
        counts[status] = counts.get(status, 0) + 1
        # The rest comes after every explanation, also the last one, so the next bank cannot follow at once.
        await asyncio.sleep(copilot.rest_seconds)
    return counts
