# File: decisions/copilot_facts.py
# Purpose: Collect the stored facts the copilot may use for one case, and read each of them again for the check.
"""
What this file does
    read_case_sheets reads one case and gives back two things:
        for the model   a sheet with the score the decision used, its origin and time, the reasons and the action
        our own words   sentences that say where the picture is not complete, with a sheet of their own
    StoredValues reads a single value again from its record. The grounding checker compares it with the text.

Why the cautions are not left to the model
    "The money cannot be recovered" or "another bank has not answered" must never be forgotten or softened. Whether
    one applies is a plain question to the stored records, so our code decides it and writes the sentence.

The explanation belongs to the decision
    Everything about the score comes from the decision's own row and from case_reasons. The newest score of the account
    is never read here, so it cannot slip in.

To change this
    The words for facts and actions are in config/fact_words.yaml. A new caution needs a sentence in _cautions, and a
    value it shows needs a reader in TRACE_VALUES or StoredValues.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import asyncpg

from core.config_validator import load_yaml
from decisions.action_cases import SKIP_NO_PRIOR_DAY_SCORE
from decisions.trace_store import BankSession
from llm.facts import Fact, FactSheet, FactSource, Topic
from llm.grounding import StoredValueMissing

__all__ = ["CaseSheets", "StoredValues", "read_case_sheets"]

FACT_WORDS_PATH: Path = Path(__file__).resolve().parent.parent / "config" / "fact_words.yaml"

#: The names the reasons get in the text, the strongest first. As many as config/case_reasons.yaml can store.
REASON_NAMES = ("reason_a", "reason_b", "reason_c")

#: What the model is told about each reason. Its words cannot be shown to it, because they can hold numbers.
REASON_MEANINGS = {
    "reason_a": "the strongest reason, written as a full clause",
    "reason_b": "the second reason, written as a full clause",
    "reason_c": "the third reason, written as a full clause",
}

#: The sentences of an explanation in order, and the facts each may hold. A fact a case does not have is left out.
#: The words for each are in config/fact_words.yaml, under connecting_words.
SENTENCES: dict[str, tuple[str, ...]] = {
    "score": ("score", "score_origin", "score_time"),
    "reasons": REASON_NAMES,
    "action": ("action",),
}

SCORE_ORIGINS: dict[Any, str] = {
    "live": "a live score made during the day",
    "day_close": "the score made when the day was closed",
}


# ---------------------------------------------------------------------------------------------------------------------
# Values inside a stored money trace
# ---------------------------------------------------------------------------------------------------------------------


def _stopped(kind: str) -> Callable[[dict[str, Any]], Any]:
    """Makes a reader for the victim's money that ended in one way, under the rule that decides about holds."""

    def read(result: dict[str, Any]) -> Any:
        """Looks the amount up in the stored result."""
        return result["stopped"][kind][f"{result['hold_rule']}_paise"]

    return read


def _accounts_without_score(result: dict[str, Any]) -> int:
    """Counts the accounts that also hold the victim's money, but were not judged because they had no earlier score."""
    proposals = result["actions"].get("proposals", [])
    return sum(1 for proposal in proposals if proposal["skip_reason"] == SKIP_NO_PRIOR_DAY_SCORE)


#: Every value the copilot may take out of traces.result, by the name it has as a fact's source.
TRACE_VALUES: dict[str, Callable[[dict[str, Any]], Any]] = {
    "spent_in_shops": _stopped("shop"),
    "taken_as_cash": _stopped("cash_out"),
    "not_followed": _stopped("not_followed"),
    "accounts_without_score": _accounts_without_score,
}

UNANSWERED_SQL = """
    SELECT coalesce(sum(requested_paise), 0)::bigint FROM trace_holds
    WHERE bank_id = $1 AND trace_id = $2 AND status = 'requested'
"""


class StoredValues:
    """
    Reads one value again from where it is stored. An object of this class can be called like a function, which is what
    llm.grounding.check_grounding expects.

    Each value is read in a transaction of its own with the rights of the bank. Nothing is remembered between two
    calls: the check has to see what is stored now.
    """

    def __init__(self, session: BankSession, bank_id: str) -> None:
        self._session = session
        self._bank_id = bank_id

    async def __call__(self, source: FactSource) -> Any:
        """Returns the stored value. Raises StoredValueMissing when there is no such record or no such value in it."""
        async with self._session() as connection:
            row_id = int(source.row)
            if source.table == "decisions":
                row = await connection.fetchrow(
                    "SELECT mule_probability, risk_source, risk_scored_at, chosen_action FROM decisions "
                    "WHERE bank_id = $1 AND id = $2", self._bank_id, row_id,
                )
                document = None if row is None else dict(row)
            elif source.table == "case_reasons":
                document = _json(await connection.fetchval(
                    "SELECT facts FROM case_reasons WHERE bank_id = $1 AND case_id = $2", self._bank_id, row_id
                ))
            elif source.table == "traces":
                result = _json(await connection.fetchval(
                    "SELECT result FROM traces WHERE bank_id = $1 AND id = $2", self._bank_id, row_id
                ))
                document = None if result is None else {source.column: TRACE_VALUES[source.column](result)}
            elif source.table == "trace_holds":
                document = {source.column: await connection.fetchval(UNANSWERED_SQL, self._bank_id, row_id)}
            else:
                raise StoredValueMissing(f"the copilot has no reader for the table {source.table!r}")
        if document is None or source.column not in document:
            raise StoredValueMissing(f"{source.table} {source.row} has no {source.column}")
        return document[source.column]


def _json(text: str | None) -> Any:
    """Reads a JSON column, which asyncpg returns as text."""
    return None if text is None else json.loads(text)


# ---------------------------------------------------------------------------------------------------------------------
# The sheets of one case
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CaseSheets:
    """
    What one explanation is made from.

    Fields:
        case_id, decision_id, run_id: Which case, and the decision that opened it.
        for_model: The facts the model may use.
        cautions: Our own sentences, with places for facts, in the order they are shown. Empty when nothing is missing.
        caution_facts: The facts of those sentences, or None when they show none.
    """

    case_id: int
    decision_id: int
    run_id: str
    for_model: FactSheet
    cautions: tuple[str, ...]
    caution_facts: FactSheet | None


def _reason_fact(name: str, feature: str, value: Any, case_id: int, words: Mapping[str, Any]) -> Fact:
    """
    One reason in words. Example: distinct_payers_24h with 18 becomes "the number of different payers in the last 24
    hours was 18". The model gets the whole phrase as one fact, because it must not write "24" itself.
    """
    kind, subject = words[feature]["kind"], words[feature]["words"]
    source = FactSource("case_reasons", str(case_id), feature)
    if value is None:
        return Fact(name, kind, None, REASON_MEANINGS[name], source, words={None: f"{subject} was not known"})
    return Fact(name, kind, value, REASON_MEANINGS[name], source, phrase=f"{subject} was {{value}}")


def _facts_for_model(case: asyncpg.Record, words: Mapping[str, Any]) -> FactSheet:
    """The score as the decision used it, its reasons if they are proven, and what the system did."""
    decision = str(case["decision_id"])
    facts = [
        Fact("score", "probability", case["mule_probability"], "the chance that the account is a mule account",
             FactSource("decisions", decision, "mule_probability")),
        Fact("action", "text", case["chosen_action"], "what the system chose, written like: a hold",
             FactSource("decisions", decision, "chosen_action"), words=words["actions"]),
    ]
    if case["risk_source"] is not None:
        facts.append(Fact("score_origin", "text", case["risk_source"],
                          "which kind of score it was, written like: a kind of score",
                          FactSource("decisions", decision, "risk_source"), words=SCORE_ORIGINS))
        facts.append(Fact("score_time", "time", case["risk_scored_at"], "the moment the score was made for",
                          FactSource("decisions", decision, "risk_scored_at")))
    stored_facts = _json(case["facts"]) or {}
    reasons = json.loads(case["reasons"])
    for name, reason in zip(REASON_NAMES, reasons):
        feature = reason["feature"]
        facts.append(_reason_fact(name, feature, stored_facts[feature], case["case_id"], words["facts"]))
    names = {fact.name for fact in facts}
    topics = [
        Topic(topic, tuple(name for name in may_hold if name in names), tuple(words["connecting_words"][topic]))
        for topic, may_hold in SENTENCES.items() if names & set(may_hold)
    ]
    return FactSheet(tuple(facts), frozenset(names), tuple(topics))


def _cautions(
    case: asyncpg.Record, trace: asyncpg.Record | None, unfinished: list[str], unanswered: int
) -> tuple[list[str], list[Fact]]:
    """
    Decides which cautions apply to a case.

    Inputs:
        case: The case with its decision and stored reasons.
        trace: The money trace that led to the decision, or None.
        unfinished: The states of other traces of the same complaint at this bank that have no result.
        unanswered: How much money other banks were asked to hold without an answer yet, in paise.

    Returns the sentences and the facts they show.
    """
    sentences: list[str] = []
    facts: list[Fact] = []

    def add(sentence: str, name: str, kind: str, value: Any, table: str, row: Any) -> None:
        """Adds a sentence that shows one stored value."""
        sentences.append(sentence)
        facts.append(Fact(name, kind, value, name, FactSource(table, str(row), name)))

    if case["risk_source"] is None:
        sentences.append("it is not recorded which score of the account this decision used.")
    if case["reasons_status"] != "verified":
        sentences.append("the reasons for the score could not be verified, so none are given.")
    if trace is None:
        sentences.append("no money trace is linked to this decision, so the way of the money is not known.")
    else:
        result = json.loads(trace["result"])
        found = {name: read(result) for name, read in TRACE_VALUES.items()}
        if found["spent_in_shops"] > 0:
            add("{spent_in_shops} of the disputed money was spent in shops and is not recoverable here.",
                "spent_in_shops", "paise", found["spent_in_shops"], "traces", trace["id"])
        if found["taken_as_cash"] > 0:
            add("{taken_as_cash} of the disputed money was taken out as cash and is not recoverable here.",
                "taken_as_cash", "paise", found["taken_as_cash"], "traces", trace["id"])
        if found["not_followed"] > 0:
            add("the trace was cut at its limits: {not_followed} was not followed further.",
                "not_followed", "paise", found["not_followed"], "traces", trace["id"])
        if found["accounts_without_score"] > 0:
            add("accounts that also hold this money but were not judged, because they had no earlier score: "
                "{accounts_without_score}.", "accounts_without_score", "count", found["accounts_without_score"],
                "traces", trace["id"])
        if unanswered > 0:
            add("another bank was asked to hold {unanswered} and has not answered yet.",
                "unanswered", "paise", unanswered, "trace_holds", trace["id"])
    if "failed" in unfinished:
        sentences.append("another trace of the same complaint failed, so a part of the money's way is not known.")
    if any(status != "failed" for status in unfinished):
        sentences.append("another trace of the same complaint is not finished yet.")
    return sentences, facts


async def read_case_sheets(connection: asyncpg.Connection, bank_id: str, case_id: int) -> CaseSheets:
    """
    Purpose:
        Collects everything one explanation is made from.

    Inputs:
        connection: A connection with the rights of the bank.
        bank_id, case_id: The case. Its row in case_reasons must exist already.

    Side effects / errors:
        Reads only. Raises LookupError when the bank has no such case with reasons, KeyError for a fact without words
        in config/fact_words.yaml, and ValueError for a stored value that does not fit its kind.
    """
    case = await connection.fetchrow(
        """
        SELECT c.id AS case_id, c.run_id, d.id AS decision_id, d.case_id AS case_reference, d.mule_probability,
               d.risk_source, d.risk_scored_at, d.chosen_action, r.status AS reasons_status, r.reasons, r.facts
        FROM analyst_cases c
        JOIN decisions d ON d.id = c.decision_id AND d.bank_id = c.bank_id
        JOIN case_reasons r ON r.case_id = c.id
        WHERE c.bank_id = $1 AND c.id = $2
        """,
        bank_id, case_id,
    )
    if case is None:
        raise LookupError(f"bank {bank_id} has no case {case_id} with stored reasons")

    trace, unfinished, unanswered = None, [], 0
    # decisions/trace_actions.py names the decision of a trace "trace:<trace id>:<account>".
    reference = case["case_reference"].split(":")
    if reference[0] == "trace":
        trace = await connection.fetchrow(
            "SELECT id, complaint_id, result FROM traces WHERE bank_id = $1 AND id = $2 AND status = 'complete'",
            bank_id, int(reference[1]),
        )
    if trace is not None:
        unanswered = await connection.fetchval(UNANSWERED_SQL, bank_id, trace["id"])
        rows = await connection.fetch(
            "SELECT status FROM traces "
            "WHERE bank_id = $1 AND run_id = $2 AND complaint_id = $3 AND status <> 'complete'",
            bank_id, case["run_id"], trace["complaint_id"],
        )
        unfinished = [row["status"] for row in rows]

    sentences, facts = _cautions(case, trace, unfinished, unanswered)
    return CaseSheets(
        case_id, case["decision_id"], case["run_id"], _facts_for_model(case, load_yaml(FACT_WORDS_PATH)),
        tuple(sentences), FactSheet(tuple(facts)) if facts else None,
    )
