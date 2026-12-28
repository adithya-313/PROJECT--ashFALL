# File: showcase/level_25.py
# Purpose: Level 25 showcase: the copilot explains cases from stored values only, and nothing else depends on it.
"""
WHAT: Three checks run the real code here and now, on three small banks with a real money trace (25-3, 25-4, 25-5). The
language model is played by a small function in them, so they run without a graphics card, also in CI. The other three
judge the reports that evaluation/run_copilot_evaluation.py and benchmarks/copilot_soak.py wrote on the laptop with the
real model (25-1, 25-2, 25-6). Those reports are judged again here by the same rules; without one the check fails.

WHY: What the model writes can only be shown with the real model. That it cannot do harm must hold for any model.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from showcase import level_25_checks as c
from showcase.framework import CheckDefinition, CheckOutcome
from showcase.isolation import get_showcase_database_url
from showcase.preconditions import check_database

LEVEL_NUMBER = 25
LEVEL_TITLE = "Analyst copilot (SIMULATED)"
NEEDS_DATABASE = True

WHAT_YOU_SAW = (
    "A small language model on the laptop explained SIMULATED cases. It wrote the words; every number, name and time "
    "came from a stored record and was read from it a second time. Where evidence was missing the text said so and "
    "gave no reasons. An explanation kept to the score its decision used, also after newer scores came in. When the "
    "call log or the model was gone, the cases went on without them."
)


async def find_missing_preconditions() -> list[str]:
    """Says what is missing before any check runs. Only Postgres is needed."""
    problem = await check_database(get_showcase_database_url(), "docker compose up -d postgres")
    return [] if problem is None else [problem]


def get_checks(quick: bool = False) -> list[CheckDefinition]:
    """Returns the six checks. They are the same in both modes."""
    del quick

    def d(
        name: str, kind: str, proves: str, run: Callable[[Any], Awaitable[CheckOutcome]], cause: str, where: str
    ) -> CheckDefinition:
        """Builds one check definition."""
        return CheckDefinition(name=name, kind=kind, proves=proves, run=run, likely_cause=cause, where_to_look=where)

    return [
        d("25-1 five explanations with every value verified", "normal",
          "Five texts of the real model, each with every stored value checked twice, on two different ways.",
          c.check_five_texts, "The evaluation has not been run, or no text passed.",
          "python -m evaluation.run_copilot_evaluation, then reports/copilot/texts.json"),
        d("25-2 200 explanations and the owner's reading", "consistency",
          "Over 200 cases from several worlds no shown text has a wrong or invented value, and 20 pairs were read by a "
          "person who did not know which text was the copilot's.",
          c.check_evaluation, "Too few cases, a wrong value, or the page has not been filled in.",
          "reports/copilot/evaluation.json (summary.problems) and reports/copilot/review.md"),
        d("25-3 little evidence gives a cautious text", "edge",
          "A case whose reasons cannot be verified gets no reasons, and the text says that another bank is silent and "
          "that money taken as cash is gone.",
          c.check_little_evidence, "A caution is missing, or unverified reasons were quoted.",
          "decisions/copilot_facts.py (_cautions)"),
        d("25-4 a case on a live score explains that score", "edge",
          "The decision used a live score. A newer one comes in before the text is written, and does not appear in it.",
          c.check_live_score, "The newest score was read instead of the decision's.",
          "decisions/copilot_facts.py (_facts_for_model)"),
        d("25-5 the call log stops and explanations continue", "negative",
          "Nothing listens at Langfuse's address. Every case is still explained and every lost record is counted.",
          c.check_log_is_gone, "An explanation waited for the call log, or an error of it got through.",
          "llm/tracing.py (Tracer)"),
        d("25-6 time, energy and memory per explanation", "consistency",
          "Ten minutes without a pause: how long an explanation takes, what it costs, and that the graphics memory "
          "stays flat.",
          c.check_soak, "The soak has not been run, or the memory grew.",
          "python -m benchmarks.copilot_soak, then reports/copilot/soak.json"),
    ]
