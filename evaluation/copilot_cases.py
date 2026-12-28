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
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from decisions.case_copilot import Copilot, explain_new_cases
from decisions.case_reasons import AccountExplainer, explain_waiting_cases
from decisions.copilot_facts import read_case_sheets
from decisions.trace_store import bank_session
from evaluation.copilot_scoring import Checked, check_explanation, read_truth
from evaluation.copilot_template import template_text
from llm.structured_output import answer_schema
from replay.engine_day import EngineStep

__all__ = ["CaseCollector"]


def plain_text(sentences: Sequence[Sequence[dict[str, Any]]]) -> str:
    """Joins the stored pieces of a text."""
    return " ".join("".join(piece["text"] for piece in sentence) for sentence in sentences)


class CaseCollector:
    """
    Watches one engine day.

    Fields after the run:
        checks: The second check of every explanation.
        texts: The copilot's text, the fixed text and the cautions of every case, for the reader.
        reasons: How many cases got proven reasons and how many did not, by the kind of score.
        requests: What the model was asked for each case, so the soak test can ask the same again.
    """

    def __init__(self, banks: Sequence[str], explainer: AccountExplainer, copilot: Copilot, cases_wanted: int) -> None:
        self._banks, self._explainer, self._copilot = tuple(banks), explainer, copilot
        self._wanted = cases_wanted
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
        system = self._copilot.prompt.text
        self.requests.append({
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": sheets.for_model.describe_for_model()},
            ],
            "schema": answer_schema(sheets.for_model, self._copilot.settings.max_sentences),
        })
        self.texts.append({
            "case_id": f"{run_id}/{row['case_id']}", "status": row["status"], "problem": row["problem"],
            "copilot": plain_text(json.loads(row["sentences"])), "template": template_text(sheets.for_model),
            "cautions": plain_text(json.loads(row["cautions"])),
        })
