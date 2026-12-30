# File: showcase/level_25_u.py
# Purpose: The Level 25 part u showcase: the copilot panel in a real browser, against the real API and stored cases.
"""
WHAT: FULL mode stores SIMULATED cases with the real money tracer, lets the real copilot code explain them, serves the
real console API from the showcase schema and opens the case page in a browser. What the browser saw is compared here
with the rows of the database. A run in which all four checks passed writes
reports/showcase/level_25/part_u/evidence.json. QUICK mode (CI has no browser in that job) reads that file and refuses
it when a file it covers has changed.

WHY: A reviewer trusts the mark beside a value. It must stand only where the stored check says "verified", and the
case must stay usable when the copilot is not there.

The language model is played by a small function (dutiful_model in level_25_checks.py), because these checks are about
the page. What the real model writes is judged by 25-1 and 25-2. They need Postgres, Node and a browser, and measure no
speed, so they may run on any computer.
"""

from __future__ import annotations

import contextlib
import json
import platform
import shutil
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import orjson

from decisions.case_copilot import Copilot, explain_new_cases
from decisions.case_copilot_worker import PROMPT_NAME, PROMPT_VERSION
from decisions.trace_store import bank_session
from features.live_risk_store import write_live_risk
from features.payee_risk_store import AccountRisk
from llm.client import LlmClient, LlmUnavailable
from llm.prompts import load_prompt
from llm.settings import load_llm_settings
from showcase import level_22_stack as screens
from showcase.framework import PASS, CheckDefinition, CheckOutcome
from showcase.level_22_u import GATES, built_ui, file_sha256, is_quick, npm, run_in_ui
from showcase.level_23_banks import RUN, START, Banks
from showcase.level_23_checks import require
from showcase.level_25_checks import BANK, MULE, lose_evidence, played_copilot, settled_banks

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
PART_U_DIR: Path = REPO_ROOT / "reports" / "showcase" / "level_25" / "part_u"
EVIDENCE_PATH: Path = PART_U_DIR / "evidence.json"
SCREENSHOT_DIR: Path = PART_U_DIR / "screenshots"
CHECK_IDS: tuple[str, ...] = ("25u-1", "25u-2", "25u-3", "25u-4")
#: The files the evidence speaks for. CasePage.tsx is not here: the evidence of Level 22 part u covers it.
COVERED_FILES: tuple[str, ...] = (
    "showcase/level_25_u.py",
    "ui/e2e/showcase-u25.spec.ts",
    "ui/src/api/engine/copilot.ts",
    "ui/src/cases/CopilotPanel.tsx",
    "ui/src/lib/copilot.ts",
    "api/v1/console_copilot.py",
    "api/v1/console_copilot_router.py",
)

_RECORDS: dict[str, dict[str, Any]] = {}
_STATE: dict[str, Any] = {}


# ---------------------------------------------------------------------------------------------------------------------
# What the page reads
# ---------------------------------------------------------------------------------------------------------------------


@contextlib.asynccontextmanager
async def serve_console(workspace: Any, banks: Banks) -> AsyncIterator[None]:
    """The real console API, with the scores of these banks in the place of its Redis."""
    build = screens.c.build_console_app

    def build_with_scores(pool: Any) -> Any:
        """The app as always, plus the prepared Redis."""
        app = build(pool)
        app.state.redis_client = banks.redis
        return app

    with patch.object(screens.c, "build_console_app", build_with_scores):
        async with screens.console_api(workspace):
            yield


async def stored_case(banks: Banks) -> dict[str, Any]:
    """The first mule's case as the database holds it, with its decision and its explanation if there is one."""
    [row] = await banks.rows(
        f"SELECT c.id, c.status AS case_status, c.verdict, d.risk_source, d.mule_probability, e.sentences, "
        f"e.cautions, e.claims FROM analyst_cases c JOIN decisions d ON d.id = c.decision_id "
        f"LEFT JOIN case_explanations e ON e.case_id = c.id WHERE c.bank_id = '{BANK}' AND c.account_id = '{MULE}'"
    )
    for name in ("sentences", "cautions", "claims"):
        row[name] = json.loads(row[name]) if row[name] is not None else []
    return row


async def prepare(workspace: Any) -> None:
    """Builds the UI once per run."""
    if "observed_dir" in _STATE:
        return
    await run_in_ui(npm("run", "build"))
    shutil.rmtree(SCREENSHOT_DIR, ignore_errors=True)
    SCREENSHOT_DIR.mkdir(parents=True)
    _STATE["observed_dir"] = workspace.temp_dir


async def use_browser(check_id: str, case_id: int) -> dict[str, Any]:
    """Runs the one browser test of a check and returns what the page showed."""
    seen_path: Path = _STATE["observed_dir"] / f"{check_id}.json"
    seen_path.unlink(missing_ok=True)
    async with built_ui():
        await run_in_ui(
            ["node", "node_modules/@playwright/test/cli.js", "test", "showcase-u25", "--grep", check_id],
            {
                "SHOWCASE_U25_OBSERVED_DIR": str(_STATE["observed_dir"]),
                "SHOWCASE_U25_SCREENSHOT_DIR": str(SCREENSHOT_DIR),
                "SHOWCASE_U25_CASE": f"/engine/cases/{case_id}?bank={BANK}",
            },
        )
    require(seen_path.is_file(), f"the browser test {check_id} did not record what it saw")
    seen: dict[str, Any] = orjson.loads(seen_path.read_bytes())
    return seen


# ---------------------------------------------------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------------------------------------------------


def compare_with_stored(seen: dict[str, Any], stored: dict[str, Any]) -> int:
    """
    Every value inside the text, and every line of the list below it, is the stored one with the stored result of its
    check. Returns how many values stand in the text.
    """
    verified = {claim["fact"]: claim["verified"] for claim in stored["claims"]}
    wanted = [
        {"text": piece["text"], "verified": verified[piece["fact"]]}
        for sentence in [*stored["sentences"], *stored["cautions"]] for piece in sentence if piece["fact"] is not None
    ]
    require(len(wanted) > 0, "the stored text has no value, so this proves nothing")
    require(seen["values"] == wanted, f"the page shows {seen['values']}, stored is {wanted}")
    listed = [claim["shown"] for claim in stored["claims"]]
    require(seen["listed"] == listed, f"the list shows {seen['listed']}, stored is {listed}")
    return len(wanted)


async def full_u1(workspace: Any) -> CheckOutcome:
    """25u-1 normal: a verified text on a live score, with a newer score that stands apart."""
    async with settled_banks(workspace, verified=True, live_mule=True) as banks:
        newer = AccountRisk(START + timedelta(days=2), 0.1234, 0)
        write_live_risk(banks.redis, RUN, BANK, MULE, newer, kept_scores=5)
        await explain_new_cases(bank_session(banks.pool, BANK), BANK, played_copilot())
        stored = await stored_case(banks)
        async with serve_console(workspace, banks):
            seen = await use_browser("25u-1", stored["id"])
    count = compare_with_stored(seen, stored)
    require(all(claim["verified"] for claim in stored["claims"]), "a stored value was not verified")
    require(seen["summary"] == f"All {len(stored['claims'])} values match the stored records", seen["summary"])
    require(stored["risk_source"] == "live" and "Live score" in seen["score"], f"the score is shown as {seen['score']}")
    used = f"{stored['mule_probability'] * 100:.1f}%"
    require(used in seen["text"], f"the text does not show the decision's {used}")
    require("raw score 0.8750" in seen["sinceThen"], f"the decision's raw score is missing: {seen['sinceThen']}")
    require("0.123" in seen["sinceThen"] and "0.123" not in seen["text"], "the newer score does not stand apart")
    return CheckOutcome(f"{count} values equal the stored ones, all marked verified; 1 newer score apart", seen)


async def full_u2(workspace: Any) -> CheckOutcome:
    """25u-2 edge: with little evidence the page says what is not known and shows no reason."""
    async with settled_banks(workspace, verified=False) as banks:
        await lose_evidence(banks)
        await explain_new_cases(bank_session(banks.pool, BANK), BANK, played_copilot())
        stored = await stored_case(banks)
        async with serve_console(workspace, banks):
            seen = await use_browser("25u-2", stored["id"])
    compare_with_stored(seen, stored)
    require(len(seen["cautions"]) == len(stored["cautions"]) >= 3, f"the page lists {seen['cautions']}")
    said = " ".join(seen["cautions"])
    for words in ("could not be verified", "taken out as cash", "has not answered yet"):
        require(words in said, f"the page does not say: {words}")
    require("payers" not in seen["text"], "a reason that was not verified is on the page")
    return CheckOutcome(f"{len(seen['cautions'])} things not known are listed, 0 reasons given", seen)


async def full_u3(workspace: Any) -> CheckOutcome:
    """25u-3 negative: the language model is gone. There is no text, and the case is still decided on the page."""
    settings = load_llm_settings()
    async with settled_banks(workspace, verified=True) as banks:
        # Port 9 is reserved for throwing data away; nothing listens there.
        async with httpx.AsyncClient(base_url="http://127.0.0.1:9") as nowhere:
            copilot = Copilot(LlmClient(nowhere, settings), settings, load_prompt(PROMPT_NAME, PROMPT_VERSION))
            try:
                await explain_new_cases(bank_session(banks.pool, BANK), BANK, copilot)
            except LlmUnavailable:
                pass
            else:
                raise ValueError("the model answered although it is gone, so this proves nothing")
        before = await stored_case(banks)
        async with serve_console(workspace, banks):
            seen = await use_browser("25u-3", before["id"])
        after = await stored_case(banks)
    require(seen["state"] == "waiting" and seen["values"] == 0, f"the panel shows {seen}")
    require(before["case_status"] == "open" and after["case_status"] == "closed", "the case was not decided")
    require(after["verdict"] == "not_fraud", f"the stored verdict is {after['verdict']}")
    return CheckOutcome("no text and no value shown, 1 case decided on the page", seen)


async def full_u4(workspace: Any) -> CheckOutcome:
    """25u-4 gates: lint, types, unit tests and API drift pass; then the evidence of this run is written."""
    del workspace
    for gate in GATES:
        await run_in_ui(npm(*gate))
    screenshots = len(list(SCREENSHOT_DIR.glob("*.png")))
    require(screenshots > 0, "the run saved no screenshot")
    return CheckOutcome(f"{len(GATES)} gates passed, {screenshots} screenshots saved",
                        {"gates": [" ".join(gate) for gate in GATES], "screenshots": screenshots})


# ---------------------------------------------------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------------------------------------------------


def write_evidence() -> None:
    """Writes the evidence of a run in which every check passed. A partly failed run leaves the old record alone."""
    if any(_RECORDS.get(check_id, {}).get("status") != PASS for check_id in CHECK_IDS):
        return
    document = {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "recorded_on": platform.platform(),
        "simulated": True,
        "checks": _RECORDS,
        "screenshots_sha256": {path.name: file_sha256(path) for path in sorted(SCREENSHOT_DIR.glob("*.png"))},
        "inputs_sha256": {name: file_sha256(REPO_ROOT / name) for name in COVERED_FILES},
    }
    EVIDENCE_PATH.write_bytes(orjson.dumps(document, option=orjson.OPT_INDENT_2) + b"\n")


def read_evidence(check_id: str) -> CheckOutcome:
    """The quick form of a check: the committed record, refused when it is missing, failed or older than the code."""
    require(EVIDENCE_PATH.is_file(), f"{EVIDENCE_PATH} is missing; run python -m showcase --level 25 --part u")
    document = orjson.loads(EVIDENCE_PATH.read_bytes())
    record = document["checks"].get(check_id, {})
    require(record.get("status") == PASS, f"the evidence has no passed run of {check_id}")
    recorded = document["inputs_sha256"]
    # Our own list is walked, not the recorded one, so evidence that skipped a file cannot pass.
    changed = [name for name in COVERED_FILES if recorded.get(name) != file_sha256(REPO_ROOT / name)]
    require(not changed, f"changed since the evidence was recorded, run --level 25 --part u again: {changed}")
    return CheckOutcome(f"recorded {document['recorded_at'][:10]}: {record['key_number']}", record["numbers"])


def checked(check_id: str, full: Callable[[Any], Awaitable[CheckOutcome]]) -> Callable[[Any], Awaitable[CheckOutcome]]:
    """Wraps a full check: quick mode reads the evidence instead, and a full pass is recorded."""

    async def run(workspace: Any) -> CheckOutcome:
        """Runs the check in the mode the showcase was started in."""
        if is_quick():
            return read_evidence(check_id)
        await prepare(workspace)
        outcome = await full(workspace)
        _RECORDS[check_id] = {"status": PASS, "key_number": outcome.key_number, "numbers": outcome.evidence}
        write_evidence()
        return outcome

    return run


def get_checks() -> list[CheckDefinition]:
    """Returns the four part u checks."""

    def d(name: str, kind: str, proves: str, full: Any, cause: str, where: str) -> CheckDefinition:
        """Builds one part u check; its id is the first word of its name."""
        run = checked(name.split()[0], full)
        return CheckDefinition(
            name=name, kind=kind, proves=proves, run=run, likely_cause=cause, where_to_look=where, part="u"
        )

    return [
        d("25u-1 the panel equals the stored explanation", "consistency",
          "Every value on the page is the stored one and carries the stored result of its check; the score's source is "
          "the decision's; a newer score stands apart.", full_u1,
          "The page works something out itself, or mixes a newer score into the text.",
          "api/v1/console_copilot.py, ui/src/cases/CopilotPanel.tsx"),
        d("25u-2 little evidence looks like little evidence", "edge",
          "What is not known is listed in words, and no unproven reason is shown.", full_u2,
          "The cautions are missing or hidden.", "ui/src/cases/CopilotPanel.tsx, decisions/copilot_facts.py"),
        d("25u-3 the model is gone and the case still works", "negative",
          "Without a language model the page says that there is no explanation, and a reviewer decides the case.",
          full_u3, "The page waits for the explanation.", "ui/src/pages/CasePage.tsx, ui/src/cases/CopilotPanel.tsx"),
        d("25u-4 the UI gates pass", "consistency",
          "Lint, types, unit tests and API drift pass on the code the browser just used.", full_u4,
          "A UI file was changed without its checks.", "ui/package.json"),
    ]
