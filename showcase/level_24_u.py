# File: showcase/level_24_u.py
# Purpose: The Level 24 part u showcase: the Ops page and the account's risk in a real browser, against the real API.
"""
WHAT: FULL mode serves the real console API from the showcase schema and lets Playwright open the two pages. What the
browser saw is compared here with the committed load report and with the scores that were stored. A run in which all
seven checks passed writes reports/showcase/level_24/part_u/evidence.json. QUICK mode (CI has no browser in that job)
reads that file and refuses it when a file it covers has changed.

WHY: An operator decides by these pages. A time that is not the measured one, a failure that is rounded away, or an
account that looks harmless because its scores could not be read would all be believed.

FULL mode needs Postgres, Node and a browser, and the committed report of benchmarks/load_run.py. It measures no speed,
so it may run on any computer.
"""

from __future__ import annotations

import contextlib
import copy
import platform
import shutil
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import fakeredis
import orjson

from api.v1 import console_ops
from features.account_risk_history import read_risk_history
from features.live_risk_store import write_live_risk
from features.payee_risk_store import AccountRisk, write_payee_risk
from showcase import level_22_stack as screens
from showcase.framework import PASS, CheckDefinition, CheckOutcome
from showcase.level_22_u import GATES, built_ui, file_sha256, is_quick, npm, read_api, run_in_ui
from showcase.level_23_checks import require

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
PART_U_DIR: Path = REPO_ROOT / "reports" / "showcase" / "level_24" / "part_u"
EVIDENCE_PATH: Path = PART_U_DIR / "evidence.json"
SCREENSHOT_DIR: Path = PART_U_DIR / "screenshots"
CHECK_IDS: tuple[str, ...] = ("24u-1", "24u-2", "24u-3", "24u-4", "24u-5", "24u-6", "24u-7")
#: The files the evidence speaks for. Files that every level changes, such as routes.ts, are left to the state tests.
COVERED_FILES: tuple[str, ...] = (
    "showcase/level_24_u.py",
    "ui/e2e/showcase-u24.spec.ts",
    "ui/src/api/engine/ops.ts",
    "ui/src/lib/ops.ts",
    "ui/src/ops/LoadLadder.tsx",
    "ui/src/ops/OverloadTable.tsx",
    "ui/src/pages/OpsPage.tsx",
    "ui/src/account/AccountRiskSection.tsx",
    "api/v1/console_ops.py",
    "api/v1/console_ops_router.py",
    "api/v1/console_account_risk.py",
    "features/account_risk_history.py",
    "reports/loadtest/level_24b_load.json",
)

BANK = "bank_0"
RUN = "2400000000000001"
SCORED, UNSCORED = "acc_scored", "acc_unscored"
#: The names the page gives to the three configurations, in the order of the report.
CONFIGURATION_NAMES = (
    "Decisions alone", "Plus pipeline and day close", "Everything: plus tracer and live scoring"
)

_RECORDS: dict[str, dict[str, Any]] = {}
_STATE: dict[str, Any] = {}


# ---------------------------------------------------------------------------------------------------------------------
# What the pages read
# ---------------------------------------------------------------------------------------------------------------------


async def seed_accounts(connection: Any) -> fakeredis.FakeServer:
    """
    Stores one received payment for each of two accounts, and for one of them two day-close and three live scores.
    Returns the server of the scores, which can be switched off.
    """
    server = fakeredis.FakeServer()
    for account in (SCORED, UNSCORED):
        payment = screens.Payment(f"{RUN}-{account}", "payer", f"{account}@upi", 480_000, 60, "allow", 0.12)
        await screens.save_payment(connection, BANK, account, payment)
    client = fakeredis.FakeRedis(server=server)
    midnight = screens.DECIDED_AT.replace(hour=0, minute=0, second=0, microsecond=0)
    write_payee_risk(client, RUN, BANK, SCORED, midnight - timedelta(days=1), 0.0412, 0)
    write_payee_risk(client, RUN, BANK, SCORED, midnight, 0.0975, 1)
    for hours, score, rules in ((9, 0.3121, 1), (10, 0.7056, 3), (11, 0.9127, 4)):
        risk = AccountRisk(midnight + timedelta(hours=hours), score, rules)
        write_live_risk(client, RUN, BANK, SCORED, risk, kept_scores=20)
    return server


@contextlib.asynccontextmanager
async def serve_console(workspace: Any) -> AsyncIterator[None]:
    """The real console API, with the prepared scores in the place of its Redis."""
    build = screens.c.build_console_app

    def build_with_scores(pool: Any) -> Any:
        """The app as always, plus the prepared Redis."""
        app = build(pool)
        app.state.redis_client = fakeredis.FakeRedis(server=_STATE["scores"])
        return app

    with patch.object(screens.c, "build_console_app", build_with_scores):
        async with screens.console_api(workspace):
            yield


def bad_report() -> dict[str, Any]:
    """
    The committed report, spoilt in three ways: decisions alone miss even the lowest pace, the overload loses
    requests, and the model does not take over again afterwards.
    """
    report: dict[str, Any] = copy.deepcopy(_STATE["report"])
    first = report["configurations"]["decisions_alone"]
    lowest = next(iter(first["steps_per_second"].values()))
    lowest.update(p99_ms=412.5, not_reached_because=["p99 is 412.5 ms, the budget is 100.0 ms"])
    first["peak_per_second"] = None
    first["beyond"].update(requests=1000, answers={"model": 100, "rules_timeout": 650, "lost": 250})
    first["after"].update(requests=200, answers={"rules_incomplete_request": 199, "model": 1})
    return report


async def prepare(workspace: Any) -> None:
    """Builds the UI, reads the report and stores the scores once per run."""
    if "scores" in _STATE:
        return
    require(console_ops.REPORT_PATH.is_file(), "the load report is missing; run py -3.12 -m benchmarks.load_run first")
    _STATE["report"] = orjson.loads(console_ops.REPORT_PATH.read_bytes())
    await run_in_ui(npm("run", "build"))
    shutil.rmtree(SCREENSHOT_DIR, ignore_errors=True)
    SCREENSHOT_DIR.mkdir(parents=True)
    _STATE["observed_dir"] = workspace.temp_dir
    _STATE["scores"] = await seed_accounts(workspace.connection)


async def use_browser(check_id: str) -> dict[str, Any]:
    """Runs the one browser test of a check and returns what the screens showed."""
    seen_path: Path = _STATE["observed_dir"] / f"{check_id}.json"
    seen_path.unlink(missing_ok=True)
    async with built_ui():
        await run_in_ui(
            ["node", "node_modules/@playwright/test/cli.js", "test", "showcase-u24", "--grep", check_id],
            {
                "SHOWCASE_U24_OBSERVED_DIR": str(_STATE["observed_dir"]),
                "SHOWCASE_U24_SCREENSHOT_DIR": str(SCREENSHOT_DIR),
            },
        )
    require(seen_path.is_file(), f"the browser test {check_id} did not record what it saw")
    seen: dict[str, Any] = orjson.loads(seen_path.read_bytes())
    return seen


# ---------------------------------------------------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------------------------------------------------


def indian(number: int) -> str:
    """A whole number with commas the Indian way: 1234567 -> "12,34,567", as the browser writes it for en-IN."""
    digits = str(number)
    head, tail = digits[:-3], digits[-3:]
    groups: list[str] = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([*groups, tail])


def compare_with_report(seen: dict[str, Any], report: dict[str, Any]) -> int:
    """Every pace, peak and overload number on the screen equals the report. Returns how many numbers were compared."""
    compared = 0
    results = list(report["configurations"].values())
    require([row["name"] for row in seen["load"]] == list(CONFIGURATION_NAMES), f"the rows are {seen['load']}")
    for row, result in zip(seen["load"], results, strict=True):
        peak = result["peak_per_second"]
        require(row["peak"] == ("none" if peak is None else f"{peak}/s"), f"{row['name']}: peak {row['peak']}")
        for shown, step in zip(row["steps"], result["steps_per_second"].values(), strict=True):
            for quantile, prefix in (("p99", ""), ("p50", "half under ")):
                value = step[f"{quantile}_ms"]
                wanted = prefix + ("—" if value is None else f"{value:.1f} ms")
                require(shown[quantile] == wanted, f"{row['name']}: the screen says {shown[quantile]}, not {wanted}")
            require(shown["held"] == (not step["not_reached_because"]), f"{row['name']}: held is {shown['held']}")
            compared += 2
        compared += 1
    for cells, result in zip(seen["overload"], results, strict=True):
        answers = result["beyond"]["answers"]
        rules = sum(count for name, count in answers.items() if name.startswith("rules_"))
        counts = [indian(answers.get("model", 0)), indian(rules), indian(answers.get("lost", 0))]
        require(cells[2:5] == counts, f"the overload row says {cells[2:5]}, the report {counts}")
        compared += 3
    return compared


async def full_u1(workspace: Any) -> CheckOutcome:
    """24u-1 consistency: every number of the Ops page is the one in the committed report."""
    async with serve_console(workspace):
        seen = await use_browser("24u-1")
        page = await read_api("ops")
    compared = compare_with_report(seen, _STATE["report"])
    pace = _STATE["report"]["in_process_mode"]["payments_per_second"]
    paces_shown = all(f"{value:.1f}" in seen["inProcess"] for value in pace.values())
    require(paces_shown, f"the paces differ: {seen['inProcess']}")
    lag = page["report"]["configurations"][-1]["lag"]
    require([cells[0] for cells in seen["lag"]] == [line["title"] for line in lag], "the lag table has other rows")
    require(len(seen["pictures"]) == len(CONFIGURATION_NAMES), f"{len(seen['pictures'])} saved charts are linked")
    require(all(picture["status"] == 200 and "svg" in picture["type"] for picture in seen["pictures"]),
            f"a saved chart does not open: {seen['pictures']}")
    require(seen["buttons"] == 0, "the page has a control")
    return CheckOutcome(f"{compared} numbers equal the report, 3 saved charts open, 0 controls", seen)


async def full_u2(workspace: Any) -> CheckOutcome:
    """24u-2 consistency: every stored score is on the account page, with its source, apart from the payments."""
    async with serve_console(workspace):
        seen = await use_browser("24u-2")
    stored = read_risk_history(fakeredis.FakeRedis(server=_STATE["scores"]), RUN, BANK, SCORED)
    # The page lists the newest first.
    wanted = [["Live" if score.source == "live" else "Day close", str(score.rules_fired), f"{score.raw_score:.4f}"]
              for score in reversed(stored)]
    require([cells[1:] for cells in seen["rows"]] == wanted, f"the page lists {seen['rows']}, stored is {wanted}")
    require("not the risk of a payment" in seen["words"], "the page does not tell the two risks apart")
    require({"Risk of each payment", "Risk of the account itself"} <= set(seen["headings"]), f"{seen['headings']}")
    return CheckOutcome(f"{len(wanted)} stored scores shown: 2 day close, 3 live", seen)


async def full_u3(workspace: Any) -> CheckOutcome:
    """24u-3 edge: a report with a missed budget, lost requests and no recovery shows all three."""
    report = bad_report()
    path = workspace.temp_dir / "bad_report.json"
    path.write_bytes(orjson.dumps(report))
    with patch.object(console_ops, "REPORT_PATH", path):
        async with serve_console(workspace):
            seen = await use_browser("24u-3")
    compare_with_report(seen, report)
    worst = seen["load"][0]
    require(worst["peak"] == "none" and "not held: p99 is 412.5 ms" in worst["steps"][0]["text"], f"{worst}")
    require(seen["overload"][0][4:] == ["250", "0.5%"], f"the overload row says {seen['overload'][0]}")
    return CheckOutcome("412.5 ms not held, no peak, 250 requests lost, 0.5% by the model afterwards", seen)


async def full_u4(workspace: Any) -> CheckOutcome:
    """24u-4 negative: without a report and without a score the pages say so and show no number."""
    with patch.object(console_ops, "REPORT_PATH", workspace.temp_dir / "no_report.json"):
        async with serve_console(workspace):
            seen = await use_browser("24u-4")
    require(seen["tables"] == 0, "the page shows a table without a report")
    require(seen["state"] == "none" and seen["rows"] == 0, f"the account without a score shows {seen}")
    require("has no stored score" in seen["words"], f"the account page says {seen['words']}")
    return CheckOutcome("no report and no score are said in words, 0 numbers", seen)


async def full_u5(workspace: Any) -> CheckOutcome:
    """24u-5 negative: when the scores cannot be read, the page says that, and still shows the payments."""
    server = _STATE["scores"]
    server.connected = False
    try:
        async with serve_console(workspace):
            seen = await use_browser("24u-5")
    finally:
        server.connected = True
    require(seen == {"state": "unavailable", "rows": 0, "payments": 1}, f"the page shows {seen}")
    return CheckOutcome("scores unavailable, 1 payment still shown", seen)


async def full_u6(workspace: Any) -> CheckOutcome:
    """24u-6 negative: with the API stopped, both pages say so and show no number."""
    del workspace
    seen = await use_browser("24u-6")
    return CheckOutcome(f"{seen['screens']} pages say the data is unavailable", seen)


async def full_u7(workspace: Any) -> CheckOutcome:
    """24u-7 gates: lint, types, unit tests and API drift pass; then the evidence of this run is written."""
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
    require(EVIDENCE_PATH.is_file(), f"{EVIDENCE_PATH} is missing; run python -m showcase --level 24 --part u")
    document = orjson.loads(EVIDENCE_PATH.read_bytes())
    record = document["checks"].get(check_id, {})
    require(record.get("status") == PASS, f"the evidence has no passed run of {check_id}")
    recorded = document["inputs_sha256"]
    # Our own list is walked, not the recorded one, so evidence that skipped a file cannot pass.
    changed = [name for name in COVERED_FILES if recorded.get(name) != file_sha256(REPO_ROOT / name)]
    require(not changed, f"changed since the evidence was recorded, run --level 24 --part u again: {changed}")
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
    """Returns the seven part u checks."""

    def d(name: str, kind: str, proves: str, full: Any, cause: str, where: str) -> CheckDefinition:
        """Builds one part u check; its id is the first word of its name."""
        run = checked(name.split()[0], full)
        return CheckDefinition(
            name=name, kind=kind, proves=proves, run=run, likely_cause=cause, where_to_look=where, part="u"
        )

    return [
        d("24u-1 the Ops page equals the saved load report", "consistency",
          "Every time, peak, overload count and pace on the screen is the one in the committed report; the saved "
          "charts open; the page has no control.", full_u1,
          "The page works out or rounds a number itself.", "api/v1/console_ops.py, ui/src/ops, ui/src/lib/ops.ts"),
        d("24u-2 the account page equals the stored scores", "consistency",
          "Every stored day-close and live score is listed with its source, under its own heading, apart from the "
          "risk of the payments.", full_u2,
          "A store is not read completely, or the two risks are mixed.",
          "features/account_risk_history.py, ui/src/account/AccountRiskSection.tsx"),
        d("24u-3 a bad load report looks bad", "edge",
          "A missed budget, lost requests and a model that did not come back are all visible.", full_u3,
          "A failure is rounded away or only shown as a colour.", "ui/src/ops/LoadLadder.tsx, ui/src/lib/ops.ts"),
        d("24u-4 no report and no score are said in words", "negative",
          "Without a load report, and for an account that was never scored, the pages say so and show no number.",
          full_u4, "An empty answer is drawn as zeros.", "ui/src/pages/OpsPage.tsx"),
        d("24u-5 scores that cannot be read are not no scores", "negative",
          "While the store of the scores is down, the page says that nothing can be said, and still shows the "
          "payments.", full_u5,
          "An error of the store is turned into an empty list.", "api/v1/console_account_risk.py"),
        d("24u-6 a stopped API leaves no numbers on screen", "negative",
          "Both pages say that the data is unavailable.", full_u6,
          "A page keeps old values after a failed request.", "ui/src/hooks/useEndpoint.ts"),
        d("24u-7 the UI gates pass", "consistency",
          "Lint, types, unit tests and API drift pass on the code the browser just used.", full_u7,
          "A UI file was changed without its checks.", "ui/package.json"),
    ]
