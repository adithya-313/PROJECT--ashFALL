# File: showcase/level_23_u.py
# Purpose: The Level 23 part u showcase: the trace screens in a real browser against the real console API.
"""
WHAT: FULL mode stores SIMULATED traces with the real tracer, serves the real console API from the showcase schema and
lets Playwright use the screens. Every value the browser saw is compared here with the API's own answer. A run in
which all six checks passed writes reports/showcase/level_23/part_u/evidence.json. QUICK mode (CI has no browser in
that job) reads the committed evidence and refuses it when a file it covers has changed.

WHY: The trace graph decides where an analyst looks. An amount on an arrow that differs from the stored one, or a
number left over from a trace that failed, would send them to a stranger's money.
"""

from __future__ import annotations

import platform
import shutil
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import asyncpg
import orjson

from showcase import level_23_stack as stack
from showcase.framework import PASS, CheckDefinition, CheckOutcome
from showcase.level_22_stack import console_api
from showcase.level_22_u import GATES, built_ui, file_sha256, format_rupees, is_quick, npm, read_api, run_in_ui
from showcase.level_23_checks import require

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
PART_U_DIR: Path = REPO_ROOT / "reports" / "showcase" / "level_23" / "part_u"
EVIDENCE_PATH: Path = PART_U_DIR / "evidence.json"
SCREENSHOT_DIR: Path = PART_U_DIR / "screenshots"
CHECK_IDS: tuple[str, ...] = ("23u-1", "23u-2", "23u-3", "23u-4", "23u-5", "23u-6")
#: The files the evidence speaks for. Files that every level changes, such as routes.ts, are left to the state tests.
COVERED_FILES: tuple[str, ...] = (
    "showcase/level_23_u.py",
    "showcase/level_23_stack.py",
    "ui/e2e/showcase-u23.spec.ts",
    "ui/src/lib/trace.ts",
    "ui/src/trace/TraceGraph.tsx",
    "ui/src/trace/TracePanel.tsx",
    "ui/src/trace/TraceView.tsx",
    "ui/src/trace/AccountRanking.tsx",
    "ui/src/trace/RecoveryChart.tsx",
    "ui/src/trace/RuleSwitch.tsx",
    "ui/src/trace/TraceStatus.tsx",
    "ui/src/pages/TracePage.tsx",
    "ui/src/pages/TracesPage.tsx",
    "ui/src/cases/CaseTrace.tsx",
    "api/v1/console_trace_router.py",
    "api/v1/console_trace_models.py",
    "api/v1/console_traces.py",
)
RULES: tuple[str, ...] = ("fifo", "proportional")

_RECORDS: dict[str, dict[str, Any]] = {}
_STATE: dict[str, Any] = {}


def short_rupees(paise: int) -> str:
    """An amount as the picture writes it: paise only when there are any."""
    return format_rupees(paise).removesuffix(".00")


async def prepare(workspace: Any) -> None:
    """Builds the UI and stores the traces once per run."""
    if "seeded" in _STATE:
        return
    await run_in_ui(npm("run", "build"))
    shutil.rmtree(SCREENSHOT_DIR, ignore_errors=True)
    SCREENSHOT_DIR.mkdir(parents=True)
    _STATE["observed_dir"] = workspace.temp_dir
    async with asyncpg.create_pool(
        workspace.dsn, min_size=1, max_size=4, server_settings={"search_path": workspace.schema_name}
    ) as pool:
        _STATE["seeded"] = await stack.seed_traces(workspace, pool)


async def use_browser(check_id: str) -> dict[str, Any]:
    """Runs the one browser test of a check and returns what the screens showed."""
    seen_path: Path = _STATE["observed_dir"] / f"{check_id}.json"
    seen_path.unlink(missing_ok=True)
    async with built_ui():
        await run_in_ui(
            ["node", "node_modules/@playwright/test/cli.js", "test", "showcase-u23", "--grep", check_id],
            {
                "SHOWCASE_U23_OBSERVED_DIR": str(_STATE["observed_dir"]),
                "SHOWCASE_U23_SCREENSHOT_DIR": str(SCREENSHOT_DIR),
                "SHOWCASE_U23_TRACES": orjson.dumps(vars(_STATE["seeded"])).decode(),
            },
        )
    require(seen_path.is_file(), f"the browser test {check_id} did not record what it saw")
    seen: dict[str, Any] = orjson.loads(seen_path.read_bytes())
    return seen


async def full_u1(workspace: Any) -> CheckOutcome:
    """23u-1 normal: the reader follows the money over three banks, and each stop and answer is the stored one."""
    seeded: stack.SeededTraces = _STATE["seeded"]
    async with console_api(workspace):
        seen = await use_browser("23u-1")
        trace = await read_api(f"bank_1/traces/{seeded.story}")
        third = await read_api(f"bank_2/traces?complaint_id={trace['complaint_id']}")
        recovery = await read_api("recovery")
    holds = sorted(hold["status"] for hold in trace["holds"])
    require(holds == ["applied", "too_late"], f"the story has the answers {holds}")
    words = {(box[0], box[-1]) for box in seen["second"]}
    held = next(hold["held_paise"] for hold in trace["holds"] if hold["status"] == "applied")
    expected = {("shop", "Left alone"), ("cash_out", "Not recoverable"), ("other_bank", "Too late"),
                ("other_bank", f"Held {short_rupees(held)}")}
    require(expected <= words, f"the picture says {sorted(words)}, expected {sorted(expected)}")
    accounts = {box[1] for box in seen["second"] if box[0] == "account"}
    require(accounts == {account["account_id"] for account in trace["accounts"]}, f"the picture shows {accounts}")
    first = trace["proposals"][0]["decision"]
    chosen = next(option for option in first["candidates"] if option["action"] == first["chosen_action"])
    require(format_rupees(chosen["expected_harm_paise"]) in seen["options"][0], "the chosen option's harm differs")
    require(len(seen["third"]) == third["total"] == 2, f"bank_2 lists {len(seen['third'])} traces")
    # Two methods with one marked point per delay, each naming its share.
    require(len(seen["chart"]) == 2 * len(recovery["points"]), f"the chart has {len(seen['chart'])} points")
    last = f"{recovery['points'][-1]['tracer']['held_share'] * 100:.1f}% held"
    require(any(last in title for title in seen["chart"]), f"the chart never says {last}")
    return CheckOutcome(f"3 banks, {len(seen['second'])} boxes, hold answers: applied and too late", seen)


def check_amounts(screen: dict[str, Any], trace: dict[str, Any], rule: str) -> int:
    """Compares the headline amounts, every arrow and every ranked account with the API; returns how many matched."""
    key = f"{rule}_paise"
    headlines = {
        "disputed": trace["disputed"][key],
        "present": trace["present"][key],
        "held-here": trace["held_here_paise"],
        "held-elsewhere": trace["held_elsewhere_paise"],
        "cash-out": trace["stopped"]["cash_out"][key],
    }
    for name, paise in headlines.items():
        require(screen["headlines"][name] == format_rupees(paise), f"{rule}: {name} shows {screen['headlines'][name]}")
    arrows = {hop["ref"]: short_rupees(hop["traced"][key]) for hop in trace["hops"]}
    require(screen["arrows"] == arrows, f"{rule}: the arrows show {screen['arrows']}, the API holds {arrows}")
    require(len(screen["ranked"]) == len(trace["accounts"]), f"{rule}: {len(screen['ranked'])} accounts are ranked")
    for text, account in zip(screen["ranked"], trace["accounts"], strict=True):
        require(account["account_id"] in text and format_rupees(account["present"][key]) in text,
                f"{rule}: the ranking shows '{text}' for {account['account_id']}")
    return len(headlines) + len(arrows) + len(trace["accounts"])


async def full_u2(workspace: Any) -> CheckOutcome:
    """23u-2 consistency: under both rules every amount equals the stored trace, and held money adds up."""
    seeded: stack.SeededTraces = _STATE["seeded"]
    async with console_api(workspace):
        seen = await use_browser("23u-2")
        trace = await read_api(f"bank_1/traces/{seeded.story}")
    matched = sum(check_amounts(seen[rule], trace, rule) for rule in RULES)
    matched += check_amounts(seen["inCase"], trace, "fifo")
    differ = [ref for ref, text in seen["fifo"]["arrows"].items() if text != seen["proportional"]["arrows"][ref]]
    require(len(differ) > 0, "the two rules show the same amounts everywhere, so the switch proves nothing")
    # What can be held is what is still present under the rule the bank holds by.
    holdable = sum(account["present"]["fifo_paise"] for account in trace["accounts"])
    require(holdable == trace["present"]["fifo_paise"] == trace["held_here_paise"], "the holdable total differs")
    key = f"{matched} amounts equal the API under both rules; {format_rupees(holdable)} holdable and held"
    return CheckOutcome(key, {**seen, "matched": matched, "arrows_that_differ_between_rules": len(differ)})


async def full_u3(workspace: Any) -> CheckOutcome:
    """23u-3 edge: a split, a merge and a cycle with every payment on screen; a trace with over a hundred accounts."""
    seeded: stack.SeededTraces = _STATE["seeded"]
    async with console_api(workspace):
        seen = await use_browser("23u-3")
        puzzle = await read_api(f"bank_1/traces/{seeded.puzzle}")
        large = await read_api(f"bank_1/traces/{seeded.large}")
    arrows = {hop["ref"]: short_rupees(hop["traced"]["fifo_paise"]) for hop in puzzle["hops"]}
    require(seen["puzzle"]["arrows"] == arrows, f"the cycle shows {seen['puzzle']['arrows']}, expected {arrows}")
    kinds = [box[0] for box in seen["puzzle"]["boxes"]]
    require(kinds.count("account") == 4 and "cash_out" in kinds, f"the boxes are {kinds}")
    accounts = len(large["accounts"])
    require(accounts > 100, f"the large trace has only {accounts} accounts")
    payments = len(large["hops"])
    require(seen["large"]["arrows"] == payments, f"{seen['large']['arrows']} of {payments} payments are drawn")
    require(seen["large"]["boxes"] > accounts, "accounts are missing from the large picture")
    key = f"{len(arrows)} payments of a cycle; {accounts} accounts and {payments} payments in one picture"
    return CheckOutcome(key, seen)


async def full_u4(workspace: Any) -> CheckOutcome:
    """23u-4 negative: running, interrupted and failed traces show that state, and no amount at all."""
    async with console_api(workspace):
        seen = await use_browser("23u-4")
        broken = await read_api(f"bank_1/traces/{_STATE['seeded'].broken}")
    states = {name: screen["status"] for name, screen in seen.items()}
    require(states == {"waiting": "Running", "cut": "Interrupted", "broken": "Failed"}, f"the screens say {states}")
    require(all(screen["amounts"] == 0 for screen in seen.values()), "an unfinished trace shows an amount")
    require(broken["failure_reason"] in seen["broken"]["text"], "the reason of the failure is not on screen")
    return CheckOutcome("running, interrupted and failed shown as such, 0 amounts on screen", seen)


async def full_u5(workspace: Any) -> CheckOutcome:
    """23u-5 negative: with the API stopped, the trace screens say so and show no number."""
    del workspace
    seen = await use_browser("23u-5")
    return CheckOutcome(f"{seen['screens']} screens say the data is unavailable", seen)


async def full_u6(workspace: Any) -> CheckOutcome:
    """23u-6 gates: lint, types, unit tests and API drift pass; then the evidence of this run is written."""
    del workspace
    for gate in GATES:
        await run_in_ui(npm(*gate))
    screenshots = len(list(SCREENSHOT_DIR.glob("*.png")))
    require(screenshots > 0, "the run saved no screenshot")
    return CheckOutcome(f"{len(GATES)} gates passed, {screenshots} screenshots saved",
                        {"gates": [" ".join(gate) for gate in GATES], "screenshots": screenshots})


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
    require(EVIDENCE_PATH.is_file(), f"{EVIDENCE_PATH} is missing; run python -m showcase --level 23 --part u")
    document = orjson.loads(EVIDENCE_PATH.read_bytes())
    record = document["checks"].get(check_id, {})
    require(record.get("status") == PASS, f"the evidence has no passed run of {check_id}")
    recorded = document["inputs_sha256"]
    # Our own list is walked, not the recorded one, so evidence that skipped a file cannot pass.
    changed = [name for name in COVERED_FILES if recorded.get(name) != file_sha256(REPO_ROOT / name)]
    require(not changed, f"changed since the evidence was recorded, run --level 23 --part u again: {changed}")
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
    """Returns the six part u checks."""

    def d(name: str, kind: str, proves: str, full: Any, cause: str, where: str) -> CheckDefinition:
        """Builds one part u check; its id is the first word of its name."""
        run = checked(name.split()[0], full)
        return CheckDefinition(
            name=name, kind=kind, proves=proves, run=run, likely_cause=cause, where_to_look=where, part="u"
        )

    return [
        d("23u-1 the money is followed over three banks on screen", "normal",
          "Each bank's picture shows its own accounts, the shop, the cash, a hold that worked and one that came too "
          "late, and leads to the next bank's trace.", full_u1,
          "A stop, an answer or the link to the next bank is missing.",
          "ui/src/trace/TraceGraph.tsx, ui/src/trace/TracePanel.tsx"),
        d("23u-2 every amount equals the stored trace under both rules", "consistency",
          "Headlines, arrows and ranked accounts equal the API under FIFO and proportional, on the trace page and on "
          "the case page.", full_u2,
          "The page works out an amount itself, or the switch picks the wrong one.", "ui/src/lib/trace.ts"),
        d("23u-3 a cycle and a trace of over a hundred accounts are readable", "edge",
          "Every payment of a split, merge and cycle has its arrow; the large trace is complete, and picking an "
          "account in the ranking brings it into view.", full_u3,
          "The layout drops a payment or puts a box out of reach.", "ui/src/lib/trace.ts (drawTrace)"),
        d("23u-4 an unfinished trace shows its real state and no amount", "negative",
          "A running, an interrupted and a failed trace say so, with the reason of the failure and without any amount.",
          full_u4, "The page shows a result that does not exist.", "ui/src/pages/TracePage.tsx"),
        d("23u-5 a stopped API leaves no numbers on screen", "negative",
          "The trace list and the trace say that the data is unavailable.", full_u5,
          "A page keeps old values after a failed request.", "ui/src/hooks/useEndpoint.ts"),
        d("23u-6 the UI gates pass", "consistency",
          "Lint, types, unit tests and API drift pass on the code the browser just used.", full_u6,
          "A UI file was changed without its checks.", "ui/package.json"),
    ]
