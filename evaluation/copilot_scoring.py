# File: evaluation/copilot_scoring.py
# Purpose: Check explanations a second time, on another way than the copilot's own checker, and count the result.
"""
What this file does
    llm/grounding.py checks a text by writing the stored value again and comparing the two texts. If the writing itself
    were wrong, it would be wrong twice and look right. This file goes the other way round: it reads the shown text back
    into a number and compares that with the raw value, which it gets with queries of its own.

    For a day-close score the facts are taken from account_snapshots, the row the day close wrote. Nobody stores the
    facts of a live score at the time; for those, case_reasons is the only source and the check is weaker. The report
    says how many cases each kind has.

The two words used in the report
    invented   a number in the text that belongs to no stored value
    wrong      a shown value that is not the stored one

Read next
    evaluation/copilot_cases.py collects the cases; evaluation/run_copilot_evaluation.py writes the report.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import asyncpg

from benchmarks.latency_stats import compute_percentiles
from core.config_validator import load_yaml
from decisions.copilot_facts import FACT_WORDS_PATH, REASON_NAMES
from features.account_snapshots import account_feature_names
from features.account_summaries import IST

__all__ = ["Checked", "check_explanation", "find_invented", "read_back", "read_truth", "summarize"]

#: Number words an explanation could contain. Written down again here on purpose, instead of imported from the checker.
NUMBER_WORD = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(thir|four|fif|six|seven|eigh|nine)teen|"
    r"(twen|thir|for|fif|six|seven|eigh|nine)ty|hundreds?|thousands?|lakhs?|crores?|millions?|billions?|dozens?|half|"
    r"twice|thrice|double|triple|percent)\b"
)
SECONDS_OF = {"second": 1, "minute": 60, "hour": 3_600, "day": 86_400}


def _number(text: str) -> float:
    """Reads a number with commas. Example: 2,34,965.75 -> 234965.75."""
    return float(text.replace(",", ""))


def _within(text: str, unit_seconds: float, value: float) -> bool:
    """
    Says whether a rounded-down time such as "6 minutes" fits the stored value. unit_seconds is what the stored value
    counts in: 1 for seconds, 86400 for days. Example: "6 minutes" fits 400 seconds, because 360 <= 400 < 420.
    """
    stored = value * unit_seconds
    if text.startswith("less than a "):
        return 0 <= stored < SECONDS_OF[text.removeprefix("less than a ")]
    match = re.fullmatch(r"([\d,]+) (second|minute|hour|day)s?", text)
    if match is None:
        return False
    length = SECONDS_OF[match[2]]
    lowest = _number(match[1]) * length
    return lowest <= stored < lowest + length


def read_back(kind: str, text: str, value: Any) -> bool:
    """
    Reads a shown value back and says whether it is the stored one, as exactly as the text can show it.

    Example: "92.3%" fits every probability from 0.9225 to 0.9235. An unknown kind raises ValueError.
    """
    if kind == "paise":
        match = re.fullmatch(r"₹([\d,]+)\.(\d\d)", text)
        return match is not None and int(match[1].replace(",", "")) * 100 + int(match[2]) == value
    if kind == "count":
        return re.fullmatch(r"[\d,]+", text) is not None and _number(text) == value
    if kind == "number":
        return re.fullmatch(r"[\d,]+\.\d\d", text) is not None and abs(_number(text) - value) <= 0.005 + 1e-9
    if kind in ("ratio", "probability"):
        if text == "over 99.9%":
            return 0.999 <= value < 1
        if text == "under 0.1%":
            return 0 < value <= 0.001
        match = re.fullmatch(r"([\d,.]+)%", text)
        return match is not None and abs(_number(match[1]) - value * 100) <= 0.05 + 1e-9
    if kind == "days":
        return _within(text, 86_400, value)
    if kind == "seconds":
        return _within(text, 1, value)
    if kind == "flag":
        return text == ("found" if value == 1 else "not found")
    if kind == "time":
        shown = datetime.strptime(text, "%d %b %Y, %H:%M IST").replace(tzinfo=IST)
        return shown == value.astimezone(IST).replace(second=0, microsecond=0)
    raise ValueError(f"no way back for the kind {kind!r}")


async def read_truth(connection: asyncpg.Connection, case_id: int) -> dict[str, Any]:
    """
    Purpose:
        Reads everything an explanation of this case could show, straight from the tables.

    Inputs:
        connection: Any connection that may read the run's tables.

    Returns:
        score, action, score_origin and score_time from the decision; reasons as a list of (feature, value); the
        amounts of the trace; and reasons_from, the table the facts came from.
    """
    row = await connection.fetchrow(
        """
        SELECT d.mule_probability, d.chosen_action, d.risk_source, d.risk_scored_at, d.case_id AS reference, d.run_id,
               d.bank_id, d.account_id, r.reasons, r.facts, s.feature_values
        FROM analyst_cases c
        JOIN decisions d ON d.id = c.decision_id
        JOIN case_reasons r ON r.case_id = c.id
        LEFT JOIN account_snapshots s ON d.risk_source = 'day_close' AND s.snapshot_kind = 'daily'
             AND s.run_id = d.run_id AND s.bank_id = d.bank_id AND s.account_id = d.account_id
             AND s.snapshot_time = d.risk_scored_at
        WHERE c.id = $1
        """,
        case_id,
    )
    from_snapshot = row["feature_values"] is not None
    if from_snapshot:
        facts = dict(zip(account_feature_names(), json.loads(row["feature_values"]), strict=True))
    else:
        facts = json.loads(row["facts"] or "{}")
    truth: dict[str, Any] = {
        "score": row["mule_probability"], "action": row["chosen_action"], "score_origin": row["risk_source"],
        "score_time": row["risk_scored_at"],
        "reasons": [(reason["feature"], facts[reason["feature"]]) for reason in json.loads(row["reasons"])],
        "reasons_from": "account_snapshots" if from_snapshot else "case_reasons",
    }
    kind, _, rest = row["reference"].partition(":")
    if kind == "trace":
        trace_id = int(rest.split(":")[0])
        result = json.loads(await connection.fetchval("SELECT result FROM traces WHERE id = $1", trace_id))
        rule = "fifo_paise" if result["hold_rule"] == "fifo" else "proportional_paise"
        truth["spent_in_shops"] = result["stopped"]["shop"][rule]
        truth["taken_as_cash"] = result["stopped"]["cash_out"][rule]
        truth["not_followed"] = result["stopped"]["not_followed"][rule]
        skipped = [one["skip_reason"] for one in result["actions"].get("proposals", [])]
        truth["accounts_without_score"] = skipped.count("no_prior_day_score")
        holds = await connection.fetch("SELECT requested_paise, status FROM trace_holds WHERE trace_id = $1", trace_id)
        truth["unanswered"] = sum(hold["requested_paise"] for hold in holds if hold["status"] == "requested")
    return truth


#: How each fact that is not a reason is shown.
KINDS = {
    "score": "probability", "score_time": "time", "spent_in_shops": "paise", "taken_as_cash": "paise",
    "not_followed": "paise", "unanswered": "paise", "accounts_without_score": "count",
}


def _value_is_right(fact: str, text: str, truth: Mapping[str, Any], words: Mapping[str, Any]) -> bool:
    """Compares one shown value with the truth. A reason must also carry the words of its own feature."""
    if fact == "action":
        return text == words["actions"].get(truth["action"])
    if fact == "score_origin":
        # The two phrases are told apart by their meaning, not compared with the list the copilot uses.
        return {"live": "live" in text, "day_close": "day was closed" in text}.get(truth["score_origin"], False)
    if fact in REASON_NAMES:
        position = REASON_NAMES.index(fact)
        if position >= len(truth["reasons"]):
            return False
        feature, value = truth["reasons"][position]
        subject, was, shown = text.rpartition(" was ")
        if value is None:
            return text == f"{words['facts'][feature]['words']} was not known"
        named = bool(was) and subject == words["facts"][feature]["words"]
        return named and read_back(words["facts"][feature]["kind"], shown, value)
    return fact in KINDS and fact in truth and read_back(KINDS[fact], text, truth[fact])


def find_invented(sentences: Sequence[Sequence[Mapping[str, Any]]]) -> list[str]:
    """Finds numbers, as digits or words, in the parts of a text that do not belong to a stored value."""
    found = []
    for sentence in sentences:
        for piece in sentence:
            if piece["fact"] is None:
                text = piece["text"].lower()
                found += re.findall(r"\d[\d,.]*", text) + [match[0] for match in NUMBER_WORD.finditer(text)]
    return found


@dataclass(frozen=True)
class Checked:
    """
    The second check of one explanation.

    Fields:
        case_id, status: The case, and what the copilot itself said about its text.
        score_origin: live, day_close or None.
        cautious: True when the text says that something is not known.
        reasons_from: The table the facts of the reasons were compared with.
        values: How many stored values the text shows.
        wrong: The facts whose shown value is not the stored one.
        invented: Numbers that belong to no stored value.
        seconds, prompt_tokens, answer_tokens: What the model call cost, or None.
    """

    case_id: int
    status: str
    score_origin: str | None
    cautious: bool
    reasons_from: str
    values: int
    wrong: tuple[str, ...]
    invented: tuple[str, ...]
    seconds: float | None
    prompt_tokens: int | None
    answer_tokens: int | None


def check_explanation(row: Mapping[str, Any], truth: Mapping[str, Any]) -> Checked:
    """
    Checks one row of case_explanations against the truth from read_truth.

    The row's own "claims" are not looked at: they are the result of the checker that is being checked here.
    """
    words = load_yaml(FACT_WORDS_PATH)
    sentences, cautions = json.loads(row["sentences"]), json.loads(row["cautions"])
    everything = sentences + cautions
    shown = [(piece["fact"], piece["text"]) for one in everything for piece in one if piece["fact"] is not None]
    wrong = tuple(fact for fact, text in shown if not _value_is_right(fact, text, truth, words))
    return Checked(
        row["case_id"], row["status"], truth["score_origin"], bool(cautions), truth["reasons_from"], len(shown), wrong,
        tuple(find_invented(everything)), row["seconds"], row["prompt_tokens"], row["answer_tokens"],
    )


def summarize(checks: Sequence[Checked], wanted: int) -> dict[str, Any]:
    """
    Purpose:
        Adds up the checks into the numbers of the report, and says whether they meet the level's bar.

    Key logic:
        Only a grounded text is ever shown to a reviewer. So wrong and invented values are counted twice: in the texts
        that would be shown, which must be none, and in all texts, which says how the model behaves.
        grounding_rate is the share of all cases that got a text that may be shown.

    Returns the numbers. "problems" lists in words what does not meet the bar; it is empty when all is well.
    """
    shown = [check for check in checks if check.status == "grounded"]
    seconds = [check.seconds for check in checks if check.seconds is not None]
    summary: dict[str, Any] = {
        "explanations": len(checks),
        "status": dict(Counter(check.status for check in checks)),
        "grounding_rate": len(shown) / len(checks) if checks else 0.0,
        "values_checked": sum(check.values for check in checks),
        "shown_texts": {
            "wrong_values": sum(len(check.wrong) for check in shown),
            "invented_values": sum(len(check.invented) for check in shown),
        },
        "all_texts": {
            "wrong_values": sum(len(check.wrong) for check in checks),
            "invented_values": sum(len(check.invented) for check in checks),
        },
        "live_score_cases": sum(check.score_origin == "live" for check in checks),
        "day_close_cases": sum(check.score_origin == "day_close" for check in checks),
        "cases_with_missing_evidence": sum(check.cautious for check in checks),
        "facts_compared_with": dict(Counter(check.reasons_from for check in checks)),
    }
    if seconds:
        answered = [check for check in checks if check.seconds is not None]
        summary["seconds"] = compute_percentiles(seconds)
        summary["tokens_per_explanation"] = {
            "read": sum(check.prompt_tokens or 0 for check in answered) / len(answered),
            "written": sum(check.answer_tokens or 0 for check in answered) / len(answered),
        }
    problems = []
    if len(checks) < wanted:
        problems.append(f"only {len(checks)} explanations, {wanted} are needed")
    for name in ("live_score_cases", "day_close_cases", "cases_with_missing_evidence"):
        if summary[name] == 0:
            problems.append(f"there are no {name.replace('_', ' ')}")
    for name, count in summary["shown_texts"].items():
        if count:
            problems.append(f"{count} {name.replace('_', ' ')} in texts a reviewer would see")
    if not shown:
        problems.append("no text may be shown")
    summary["problems"] = problems
    return summary

