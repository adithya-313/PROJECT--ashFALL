# File: evaluation/copilot_cases.py
# Purpose: Collect explained cases from a running engine day, before the day and its database are gone.
"""
What this file does
    replay/engine_day.py runs a simulated world through the real engine and lets a caller look at every step. The
    CaseCollector is such a caller. At every step it has the reasons of new cases stored, as the job beside a live
    system would. When enough cases have been opened it has the copilot explain them, checks every text a second time
    and ends the run.

Why the reasons are made at every step and the explanations at the end
    The facts of a live score can only be proven soon after the score. An explanation is made from stored rows and does
    not care when it is written. Writing them at the end also shows that newer scores do not get into the text.

Where the cases come from
    Complaints alone give few: in the first run on the laptop (29 December 2026) two worlds with 41 complaints opened
    11 cases, because most of the money was gone or the system chose to do nothing. So the DailyReview also has the
    engine's own chooser judge the accounts with the highest scores, as a bank's daily look at its scores would. Such a
    case has no money trace, and its explanation has to say so.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from decisions.action_cases import build_account_case
from decisions.action_runner import decide_and_store
from decisions.case_copilot import Copilot, explain_new_cases
from decisions.case_reasons import AccountExplainer, explain_waiting_cases
from decisions.copilot_facts import read_case_sheets
from decisions.money_trace import load_trace_policy
from decisions.trace_store import bank_session
from decisions.trace_worker import build_trace_desk
from evaluation.copilot_scoring import Checked, check_explanation, read_truth
from evaluation.copilot_template import template_text
from features.account_summaries import IST
from features.live_risk_store import read_newest_risk
from llm.grounded_writer import messages_for
from llm.structured_output import answer_schema
from replay.engine_day import EngineStep

__all__ = ["CaseCollector", "DailyReview"]


def plain_text(sentences: Sequence[Sequence[dict[str, Any]]]) -> str:
    """Joins the stored pieces of a text."""
    return " ".join("".join(piece["text"] for piece in sentence) for sentence in sentences)


class DailyReview:
    """
    Judges the accounts with the highest scores of each bank, at a few hours of each simulated day.

    It decides nothing itself: build_account_case and choose_action are the engine's own, and they open a case only
    when an action is chosen. An account is judged again only when it has a newer score.
    """

    def __init__(self, hours: Sequence[int], accounts_per_bank: int) -> None:
        """
        hours: the hours of the day (Indian time) after which a look is due. Example: (0, 15) is twice a day.
        accounts_per_bank: how many accounts are judged at each look.
        """
        self._hours, self._accounts_per_bank = tuple(sorted(hours)), accounts_per_bank
        self._newest_look: datetime | None = None
        self._judged: dict[tuple[str, str], datetime] = {}
        self._desk: Any = None

    def _due(self, now: datetime) -> bool:
        """True when one of the hours has passed since the newest look."""
        local = now.astimezone(IST)
        passed = [hour for hour in self._hours if hour <= local.hour]
        if not passed:
            return False
        look = local.replace(hour=passed[-1], minute=0, second=0, microsecond=0)
        if self._newest_look == look:
            return False
        self._newest_look = look
        return True

    async def look(self, step: EngineStep, banks: Sequence[str]) -> None:
        """Called at every step of the engine day; does something only when a look is due."""
        if not self._due(step.now):
            return
        if self._desk is None:
            self._desk = build_trace_desk(step.redis_client, load_trace_policy(), live_scores=True)
        for bank_id in banks:
            async with bank_session(step.pool, bank_id)() as connection:
                accounts = await connection.fetch(
                    "SELECT DISTINCT account_id FROM bank_account_events "
                    "WHERE bank_id = $1 AND kind = 'account_opened' ORDER BY account_id", bank_id,
                )
                risks = {
                    row["account_id"]: read_newest_risk(
                        step.redis_client, step.run_id, bank_id, row["account_id"], step.now, live_scores=True
                    )
                    for row in accounts
                }
                scored = [(account_id, risk) for account_id, risk in risks.items() if risk is not None]
                # The highest score first; the account id decides between equal scores, so every run is the same.
                scored.sort(key=lambda entry: (-entry[1].raw_score, entry[0]))
                for account_id, risk in scored[: self._accounts_per_bank]:
                    if self._judged.get((bank_id, account_id)) != risk.moment:
                        self._judged[(bank_id, account_id)] = risk.moment
                        await self._judge(connection, step, bank_id, account_id)

    async def _judge(self, connection: Any, step: EngineStep, bank_id: str, account_id: str) -> None:
        """Has the engine's chooser judge one account and store what it decides."""
        desk = self._desk
        case = await build_account_case(
            connection, step.redis_client, desk.calibrator, desk.costs, step.run_id, bank_id, account_id, step.now,
            live_scores=True,
        )
        await decide_and_store(
            connection, step.redis_client, desk.calibrator, desk.costs, desk.costs_sha256, step.run_id, bank_id, case
        )


class CaseCollector:
    """
    Watches one engine day.

    Fields after the run:
        checks: The second check of every explanation.
        texts: The copilot's text, the fixed text and the cautions of every case, for the reader.
        reasons: How many cases got proven reasons and how many did not, by the kind of score.
        requests: What the model was asked for each case, so the soak test can ask the same again.
    """

    def __init__(self, banks: Sequence[str], explainer: AccountExplainer, copilot: Copilot, cases_wanted: int,
                 review: DailyReview | None = None) -> None:
        self._banks, self._explainer, self._copilot = tuple(banks), explainer, copilot
        self._wanted, self._review = cases_wanted, review
        self._cases = 0
        self._newest_step: EngineStep | None = None
        self._finished = False
        self.checks: list[Checked] = []
        self.texts: list[dict[str, Any]] = []
        self.reasons: dict[str, int] = {}
        self.requests: list[dict[str, Any]] = []

    async def look(self, step: EngineStep) -> bool:
        """Called after every step of the engine day. Returns True, which ends it, when enough cases are explained."""
        self._newest_step = step
        if self._review is not None:
            await self._review.look(step, self._banks)
        for bank_id in self._banks:
            async with bank_session(step.pool, bank_id)() as connection:
                self._cases += await explain_waiting_cases(
                    connection, step.redis_client, bank_id, self._explainer, run_id=step.run_id
                )
        if self._cases < self._wanted:
            return False
        await self.finish()
        return True

    async def finish(self, _: Any = None) -> None:
        """
        Explains and checks every case of the run, once. For a world that ends with fewer cases than wanted, it is also
        the engine day's before_drop_hook; the hook's argument is not needed.
        """
        step = self._newest_step
        if step is None or self._finished:
            return
        self._finished = True
        for bank_id in self._banks:
            session = bank_session(step.pool, bank_id)
            while await explain_new_cases(session, bank_id, self._copilot):
                pass
            async with session() as connection:
                rows = await connection.fetch(
                    "SELECT e.*, r.status AS reasons_status FROM case_explanations e "
                    "JOIN case_reasons r ON r.case_id = e.case_id WHERE e.run_id = $1 ORDER BY e.case_id", step.run_id,
                )
                for row in rows:
                    await self._note(connection, bank_id, step.run_id, dict(row))

    async def _note(self, connection: Any, bank_id: str, run_id: str, row: dict[str, Any]) -> None:
        """Checks one explanation and keeps its texts."""
        check = check_explanation(row, await read_truth(connection, row["case_id"]))
        self.checks.append(check)
        name = f"{check.score_origin}_{row['reasons_status']}"
        self.reasons[name] = self.reasons.get(name, 0) + 1
        sheets = await read_case_sheets(connection, bank_id, row["case_id"])
        self.requests.append({
            "messages": list(messages_for(self._copilot.prompt, sheets.for_model)),
            "schema": answer_schema(sheets.for_model),
        })
        self.texts.append({
            "case_id": f"{run_id}/{row['case_id']}", "status": row["status"], "problem": row["problem"],
            "copilot": plain_text(json.loads(row["sentences"])), "template": template_text(sheets.for_model),
            "cautions": plain_text(json.loads(row["cautions"])),
        })
