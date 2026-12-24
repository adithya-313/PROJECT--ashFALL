# File: showcase/level_23.py
# Purpose: Level 23 showcase: the money tracer, the holds and liens that follow from it, and what it is worth.
"""
WHAT: Level 23 follows a victim's money after a complaint. This showcase traces one story over three banks, checks
amounts that can be worked out on paper, reports cash as not recoverable, cuts the connection in the middle of a
trace, compares recovery with a one-hop baseline, and stops at a genuine shop.

WHY: A lien on the wrong rupee hurts a genuine person, and a trace that asks twice or claims money that is gone would
mislead the bank and the victim.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import replace

from showcase import level_23_c as live
from showcase import level_23_checks as c
from showcase import level_23_d as facts
from showcase import level_23_u as u
from showcase.framework import CheckDefinition, CheckOutcome
from showcase.isolation import cleanup_workspace, create_workspace, get_showcase_database_url
from showcase.level_22_u import find_missing_ui_tools
from showcase.preconditions import check_database

LEVEL_NUMBER = 23
LEVEL_TITLE = "The money tracer (SIMULATED)"
NEEDS_DATABASE = True

WHAT_YOU_SAW = (
    "Every ledger here is SIMULATED; everything that read it is the real system. Sita's complaint was traced by her "
    "own bank, which asked the next bank to hold the money and learned nothing about its accounts. That bank traced "
    "its own ledger, put a lien on each mule for exactly Sita's part, and asked the third bank. A split, a merge, a "
    "cycle and a partial withdrawal gave the amounts worked out on paper under both allocation rules. Cash from an "
    "ATM was reported as not recoverable. The connection was then cut before every query of a trace, and it still "
    "asked for each hold once. On 120 test worlds the tracer holds about as much as one hop when the victim calls "
    "at once, and much more when the victim calls days later. Last, the money that bought gold stopped at the shop, "
    "which was left alone, and one hold came too late. With live account risk on, a complaint in the middle of the day "
    "about an account that first moved that same day led to a lien and a case at once; with it off, the same day gave "
    f"no score and no case. That world (seed {c.setting('live_day_world')['seed']}) was chosen because it leads to a "
    f"lien: of {c.setting('live_day_similar_complaints')} similar complaints in the search, "
    f"{c.setting('live_day_similar_liens')} did. Held money has not been returned: the two are always reported "
    "separately. Part d looked at the facts underneath: with more rows waiting than one batch holds, the watermark "
    "stood still and no account was scored until the last row was read; one complaint gave the same trace over HTTP "
    "and in-process; a replayed dataset kept its hash; and the lien decision named the score it was made with. The "
    "screens were then used in a real browser, and every amount was compared with the API. In quick mode the screens, "
    "the replayed dataset and the day with live account risk are read from the committed records of a full run."
)


async def find_missing_preconditions() -> list[str]:
    """Says what is missing before any check runs: Postgres and the committed recovery result."""
    problem = await check_database(get_showcase_database_url(), "docker compose up -d postgres")
    missing = [] if problem is None else [problem]
    if not c.RECOVERY_PATH.is_file():
        missing.append(f"{c.RECOVERY_PATH} is missing; run python -m evaluation.recovery_curve --out {c.RECOVERY_PATH}")
    return missing + find_missing_ui_tools()


def in_its_own_workspace(check: CheckDefinition) -> CheckDefinition:
    """
    Gives a check an empty workspace instead of the one all checks of a level share. The part d checks read whole
    tables, so rows that an earlier check left there would be taken for their own.
    """

    async def run(shared: object) -> CheckOutcome:
        """Runs the check in a new workspace and always removes it."""
        del shared
        workspace = await create_workspace()
        try:
            return await check.run(workspace)
        finally:
            await cleanup_workspace(workspace)

    return replace(check, run=run)


def get_checks(quick: bool = False) -> list[CheckDefinition]:
    """Returns the Level 23 checks. Quick mode changes parts c, d and u only, because the others take seconds."""
    del quick

    def d(
        name: str,
        kind: str,
        proves: str,
        run: Callable[[object], Awaitable[CheckOutcome]],
        cause: str,
        where: str,
        part: str,
    ) -> CheckDefinition:
        """Builds one check definition with its part letter."""
        return CheckDefinition(
            name=name, kind=kind, proves=proves, run=run, likely_cause=cause, where_to_look=where, part=part
        )

    return [
        d(
            "23-1 one complaint followed across two hops and a second bank",
            "normal",
            "Each bank traces only its own ledger, the next bank continues from a hold request, and every rupee still "
            "present is under a lien.",
            c.check_23_1,
            "The walk, the hold request or the lien amount changed, or a request no longer starts a trace.",
            "decisions/money_trace.py, decisions/trace_actions.py, nationalsim/hold_desk.py",
            "b",
        ),
        d(
            "23-2 split, merge, cycle and partial withdrawal are exact",
            "edge",
            "The traced part of every payment and the money left on every account equal the paper result under FIFO "
            "and proportional.",
            c.check_23_2,
            "An allocation rule changed, or rows of the same minute are read in the wrong order.",
            "decisions/money_trace.py (walk_money), decisions/trace_ledger.py (movements)",
            "a",
        ),
        d(
            "23-3 cash from an ATM is not recoverable",
            "edge",
            "Money withdrawn as cash is reported as gone under both rules, and no lien or hold is claimed for it.",
            c.check_23_3,
            "A withdrawal no longer ends the trace, or the answer to the victim's bank is wrong.",
            "decisions/money_trace.py (CASH_OUT), decisions/trace_actions.py (_answer)",
            "a",
        ),
        d(
            "23-4 the ledger connection drops mid-trace and the trace resumes",
            "negative",
            "With the connection ended before every query in turn, the trace finishes with the same amounts, one hold "
            "request and one lien per account.",
            c.check_23_4,
            "Part of a trace is stored outside the final transaction, or an interrupted trace is not picked up.",
            "decisions/trace_store.py (run_trace), scenarios/edge_cases/08-trace_outage_mid_trace.yaml",
            "a",
        ),
        d(
            "23-5 recovery against complaint delay, beside a one-hop baseline",
            "consistency",
            "On the 120 test worlds the share of stolen money held is shown for ten delays with its 95% range, and "
            "three worlds run again now give the committed sums to the paisa.",
            c.check_23_5,
            "The tracer, the baseline, the hold delays or the worlds changed since the result was measured.",
            "evaluation/recovery_curve.py, reports/level_23/recovery.json",
            "b",
        ),
        d(
            "23-6 the trace stops at a genuine jeweller and a late hold is recorded",
            "edge",
            "Money spent at a shop is not followed and the shop gets no lien; a hold that lands after the money left "
            "is recorded as too_late; held and returned are separate numbers.",
            c.check_23_6,
            "Shops are no longer recognised, or the Level 13 delay is not applied to a request.",
            "decisions/trace_ledger.py (account_type), nationalsim/hold_flow.py",
            "b",
        ),
        *live.get_checks(),
        *[in_its_own_workspace(check) for check in facts.get_checks()],
        *u.get_checks(),
    ]
