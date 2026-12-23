# File: showcase/level_22.py
# Purpose: Level 22 showcase: the analyst queue, the simulated analyst, the shadow log and the case API.
"""
WHAT: Level 22 turns account decisions into review cases. This showcase works a SIMULATED day, floods the queue,
counts the analyst's mistakes, proves the shadow log costs the decision path nothing, and decides one case through
the real API. Checks 22-1 to 22-4 belong to part b, check 22-5 to part a, and the screens to part u.

WHY: People cannot review everything and are sometimes wrong. Both facts have to be visible in the labels and in the
harm left waiting, or later levels would train and measure on a world where review is free and perfect.
"""

from __future__ import annotations

from typing import Any

from showcase import level_22_checks as c
from showcase import level_22_u as u
from showcase.framework import CheckDefinition
from showcase.isolation import get_showcase_database_url
from showcase.preconditions import check_database

LEVEL_NUMBER = 22
LEVEL_TITLE = "Analyst queue, shadow log, simulated analyst and case API (SIMULATED)"
NEEDS_DATABASE = True

WHAT_YOU_SAW = (
    "Everything here is SIMULATED: a generated population went through the real action chooser, and every account "
    "decision that did something became a review case. On a normal day the simulated team closed every case within "
    "its shift, and each verdict became exactly one label. In the flood the team closed only what it had time for, "
    "the most harmful cases first, and the rest was reported with the harm it leaves waiting. The analyst is "
    "human: some mules were cleared and some genuine customers accused, and those wrong verdicts went into the "
    "labels as they would in real life. The shadow log is a view over rows that are already stored, so a decision "
    "sends the same SQL whether it exists or not. Finally one case was opened and decided through the API: refused "
    "while console writes were switched off, accepted once, and refused the second time, leaving one label. "
    "The screens were then used in a real browser: a case opened and decided, an approval answered, and every "
    "number compared with the API. In quick mode that part is read from the committed record of a full run."
)


async def find_missing_preconditions() -> list[str]:
    """Says what is missing before any check runs: Postgres, and for a full run the UI's packages."""
    problem = await check_database(get_showcase_database_url(), "docker compose up -d postgres")
    return ([] if problem is None else [problem]) + u.find_missing_ui_tools()


def get_checks(quick: bool = False) -> list[CheckDefinition]:
    """Returns the Level 22 checks; quick mode changes part u only, because the others take seconds."""
    del quick

    def d(name: str, kind: str, proves: str, run: Any, cause: str, where: str, part: str) -> CheckDefinition:
        """Builds one check definition with its part letter."""
        return CheckDefinition(
            name=name, kind=kind, proves=proves, run=run, likely_cause=cause, where_to_look=where, part=part
        )

    return [
        d(
            "22-1 a simulated day: cases opened, closed and turned into labels",
            "normal",
            "Every account decision that acted becomes a case, the simulated team closes them all within its shift, "
            "each verdict is exactly one label, and the shadow log shows the outcome.",
            c.check_22_1,
            "A case was not opened or closed, a label is missing or doubled, or the drawn team became smaller.",
            "decisions/analyst_cases.py, evaluation/simulated_analyst.py, config/showcase_level_22.yaml",
            "b",
        ),
        d(
            "22-2 a flood beyond capacity reports what is left waiting",
            "edge",
            "The team closes exactly its capacity, most harmful first; the overflow count and harm equal the cases "
            "that are really still open.",
            c.check_22_2,
            "The queue order, the capacity or the overflow sum is wrong.",
            "decisions/analyst_cases.py (read_case_queue), evaluation/simulated_analyst.py",
            "b",
        ),
        d(
            "22-3 analyst mistakes become wrong labels, counted against the truth",
            "edge",
            "Wrong verdicts reach the labels table, and the share of right judgements matches the accuracy that "
            "evidence and queue load leave the analyst.",
            c.check_22_3,
            "The accuracy, evidence strength or queue load no longer reaches the analyst function.",
            "evaluation/simulated_analyst.py, world/analyst.py, config/world_ranges.yaml",
            "b",
        ),
        d(
            "22-4 the decision path sends the same SQL with and without the shadow log",
            "consistency",
            "The decision path issues the same database statements with shadow logging on and off, and no statement "
            "names shadow_log.",
            c.check_22_4,
            "Someone added a shadow-log read or write to the decision path.",
            "api/v1/bank_service.py, migrations/0026_create_shadow_log_view.sql",
            "b",
        ),
        d(
            "22-5 the case API shows a prepared case and accepts one verdict",
            "negative",
            "The case page returns the evidence and the decide action; a verdict is refused while writes are off, "
            "accepted once, and refused again, leaving exactly one label.",
            c.check_22_5,
            "The write switch, the closed-case check or the label key is broken.",
            "api/v1/console_cases.py, decisions/analyst_cases.py (decide_case_verdict)",
            "a",
        ),
        *u.get_checks(),
    ]
