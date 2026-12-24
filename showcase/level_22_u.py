# File: showcase/level_22_u.py
# Purpose: The Level 22 part u showcase: the case screens in a real browser against the real console API.
"""
WHAT: FULL mode seeds SIMULATED cases, serves the real console API from the showcase schema, builds the UI and lets
Playwright use the screens. Every value the browser saw is compared here with the API's own answer. The run then
writes reports/showcase/level_22/part_u/evidence.json. QUICK mode (used by CI, which has no browser in that job) reads
the committed evidence and fails when a file it covers has changed since.

WHY: A screen is only proven by using it. The comparison is made in Python with values read from the API, so the
screens cannot confirm themselves. No Docker is needed: one Postgres is enough.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import orjson

from showcase import level_22_stack as stack
from showcase.framework import PASS, CheckDefinition, CheckOutcome
from showcase.level_22_checks import require

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
UI_DIR: Path = REPO_ROOT / "ui"
PART_U_DIR: Path = REPO_ROOT / "reports" / "showcase" / "level_22" / "part_u"
EVIDENCE_PATH: Path = PART_U_DIR / "evidence.json"
SCREENSHOT_DIR: Path = PART_U_DIR / "screenshots"
PREVIEW_PORT: int = 4173
PREVIEW_URL: str = f"http://127.0.0.1:{PREVIEW_PORT}"
PREVIEW_START_SECONDS: float = 30.0
COMMAND_TIMEOUT_SECONDS: int = 600

CHECK_IDS: tuple[str, ...] = ("22u-1", "22u-2", "22u-3", "22u-4", "22u-5")
#: The files the evidence speaks for. Shared files such as routes.ts are left to the state tests in CI: every level
#: changes them, and the evidence would expire without anything on these screens having changed.
COVERED_FILES: tuple[str, ...] = (
    "showcase/level_22_u.py",
    "showcase/level_22_stack.py",
    "ui/e2e/showcase-u22.spec.ts",
    "ui/src/pages/CasesPage.tsx",
    "ui/src/pages/CasePage.tsx",
    "ui/src/pages/InvestigatePage.tsx",
    "ui/src/pages/ShadowLogPage.tsx",
    "ui/src/pages/ApprovalsPage.tsx",
    "ui/src/cases/DecidePanel.tsx",
    "ui/src/components/MoneyFlow.tsx",
    "api/v1/console_case_router.py",
    "api/v1/console_cases.py",
    "api/v1/console_shadow_log.py",
)
GATES: tuple[tuple[str, ...], ...] = (("run", "lint"), ("run", "typecheck"), ("run", "test"), ("run", "types:check"))

#: What the running showcase has measured so far, and the seeded cases the checks share.
_RECORDS: dict[str, dict[str, Any]] = {}
_STATE: dict[str, Any] = {}


def is_quick() -> bool:
    """True when the showcase was started with --quick."""
    return "--quick" in sys.argv


def file_sha256(path: Path) -> str:
    """Hashes a file with Windows line ends turned into plain ones, so both systems get the same value."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def format_rupees(paise: int) -> str:
    """Writes paise as the UI does: Indian grouping and two decimals, for example 23496575 -> ₹2,34,965.75."""
    whole, fraction = divmod(paise, 100)
    digits = str(whole)
    head, tail = digits[:-3], digits[-3:]
    groups = [tail]
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return f"₹{','.join(groups)}.{fraction:02d}"


async def run_in_ui(command: list[str], extra: dict[str, str] | None = None) -> None:
    """
    Runs one command in ui/ and raises ValueError with its last lines when it fails.

    It runs in a thread because the API the browser talks to is served by this same process's event loop.
    """
    done = await asyncio.to_thread(
        subprocess.run, command, cwd=UI_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**os.environ, **(extra or {})}, timeout=COMMAND_TIMEOUT_SECONDS, check=False,
    )
    if done.returncode != 0:
        last_lines = "\n".join((done.stdout + done.stderr).strip().splitlines()[-15:])
        raise ValueError(f"{' '.join(command)} exited {done.returncode}: {last_lines}")


def npm(*arguments: str) -> list[str]:
    """The npm command line; on Windows npm is a script that only cmd can start."""
    return ["cmd", "/c", "npm", *arguments] if os.name == "nt" else ["npm", *arguments]


@contextlib.asynccontextmanager
async def built_ui() -> AsyncIterator[None]:
    """
    WHAT: Serves the production build with vite until the block ends, and waits until the process is really gone.

    WHY: vite refuses to start while an earlier preview is still closing, so two checks in a row must not overlap.
    node is started directly, not through npm, because stopping npm on Windows would leave vite running.
    """
    command = ["node", "node_modules/vite/bin/vite.js", "preview", "--port", str(PREVIEW_PORT), "--strictPort"]
    server = subprocess.Popen(command, cwd=UI_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = asyncio.get_running_loop().time() + PREVIEW_START_SECONDS
        async with httpx.AsyncClient(timeout=2.0) as client:
            while True:
                require(server.poll() is None, f"the UI preview could not start; is port {PREVIEW_PORT} in use?")
                require(asyncio.get_running_loop().time() < deadline, "the UI preview did not answer in time")
                with contextlib.suppress(httpx.TransportError):
                    await client.get(PREVIEW_URL)
                    break
                await asyncio.sleep(0.2)
        yield
    finally:
        server.terminate()
        await asyncio.to_thread(server.wait, 30)


async def use_browser(check_id: str) -> dict[str, Any]:
    """
    WHAT: Runs the one browser test of a check and returns what the screens showed.

    Raises:
        ValueError: when the test fails, or passes without having written what it saw.
    """
    seeded: stack.SeededScreens = _STATE["seeded"]
    seen_path: Path = _STATE["observed_dir"] / f"{check_id}.json"
    seen_path.unlink(missing_ok=True)
    async with built_ui():
        await run_in_ui(
            ["node", "node_modules/@playwright/test/cli.js", "test", "showcase-u22", "--grep", check_id],
            {
                "SHOWCASE_U22_OBSERVED_DIR": str(_STATE["observed_dir"]),
                "SHOWCASE_U22_SCREENSHOT_DIR": str(SCREENSHOT_DIR),
                "SHOWCASE_U22_CASE_ID": str(seeded.case_id),
                "SHOWCASE_U22_ACCOUNT_ID": seeded.account_id,
            },
        )
    require(seen_path.is_file(), f"the browser test {check_id} did not record what it saw")
    seen: dict[str, Any] = orjson.loads(seen_path.read_bytes())
    return seen


async def read_api(path: str) -> Any:
    """Reads one console address directly, without the UI."""
    async with httpx.AsyncClient(base_url=stack.CONSOLE_URL, timeout=30.0) as client:
        response = await client.get(f"/v1/console/{path}")
    require(response.status_code == 200, f"GET {path} answered {response.status_code}")
    return response.json()


async def prepare(workspace: Any) -> None:
    """Builds the UI and seeds the cases once per run."""
    if "seeded" not in _STATE:
        await run_in_ui(npm("run", "build"))
        shutil.rmtree(SCREENSHOT_DIR, ignore_errors=True)
        SCREENSHOT_DIR.mkdir(parents=True)
        # Outside ui/test-results, which Playwright empties at the start of every run.
        _STATE["observed_dir"] = workspace.temp_dir
        _STATE["seeded"] = await stack.seed_screens(workspace)


async def full_u1(workspace: Any) -> CheckOutcome:
    """22u-1 normal: the prepared case opens from the queue, with the evidence the API holds."""
    async with stack.console_api(workspace):
        seen = await use_browser("22u-1")
        detail = await read_api(f"{stack.PREPARED_BANK}/cases/{_STATE['seeded'].case_id}")
        account = await read_api(f"{stack.PREPARED_BANK}/accounts/{detail['account_id']}")
        shown = seen["payment"]
        payment = await read_api(f"{stack.PREPARED_BANK}/decisions/{shown['id']}")
    require(seen["labels"] == len(detail["labels"]) > 0, f"the page showed {seen['labels']} reports")
    require(seen["actions"] == len(detail["actions"]) > 0, f"the page showed {seen['actions']} actions")
    # The one folded circle starts with the number of payments that are not drawn one by one.
    folded = sum(int(text.split("more")[0]) for text in seen["folded"])
    held = len(account["received"]) + len(account["sent"])
    require(seen["drawnPayments"] + folded == held, f"{seen['drawnPayments']} + {folded} of {held} payments shown")
    amount = format_rupees(payment["amount_paise"])
    require(shown["decision"] == [payment["decision"].capitalize()], f"Investigate said {shown['decision']}")
    require(shown["amount"] == [amount], f"Investigate showed {shown['amount']}, the API holds {amount}")
    title = f"{payment['sender_account_id']} paid {amount} to {payment['receiver_vpa']}"
    require(shown["title"] == title, f"Investigate said '{shown['title']}', the API holds '{title}'")
    key = f"{seen['labels']} report, {seen['actions']} action and all {held} payments of the case are on screen"
    return CheckOutcome(key, {**seen, "payments_held": held})


def check_log_values(seen: dict[str, Any], log: dict[str, Any]) -> None:
    """Compares the shadow log screen with the API: both totals, and in each row the decision it is about."""
    require(seen["total"] == [str(log["total"])], f"the screen said {seen['total']} decisions, not {log['total']}")
    require(seen["known"] == [str(log["with_outcome"])], f"the screen said {seen['known']} outcomes are known")
    require(len(seen["rows"]) == len(log["items"]) > 0, f"the screen listed {len(seen['rows'])} decisions")
    for text, item in zip(seen["rows"], log["items"], strict=True):
        name = item["reference"] if item["decision_kind"] == "payment" else item["account_id"]
        require(name in text, f"a shadow log row shows '{text}', the API holds {name} there")
        # A row without a known outcome says "Unknown"; one with an outcome never does.
        require(("Unknown" in text) == (item["outcome"] is None), f"the outcome of {name} differs from the API")


def check_task_values(seen: dict[str, Any], tasks: list[dict[str, Any]]) -> None:
    """Compares the approvals screen with the API: every waiting account, in order, with its mule probability."""
    accounts = [task["action"]["account_id"] for task in tasks]
    require(seen["accounts"] == accounts and len(accounts) > 0, "the approvals list differs from the API's")
    shares = [f"{task['mule_probability'] * 100:.1f}%" for task in tasks]
    require(seen["probabilities"] == shares, "a mule probability on the approvals screen differs from the API's")


async def full_u2(workspace: Any) -> CheckOutcome:
    """22u-2 consistency: one verdict on screen is one label in the API, and one approval changes one action."""
    bank, case_id = stack.PREPARED_BANK, _STATE["seeded"].case_id
    async with stack.console_api(workspace):
        before = await read_api(f"{bank}/cases/{case_id}")
        waiting = await read_api(f"{stack.FLOOD_BANK}/approvals")
        seen = await use_browser("22u-2")
        after = await read_api(f"{bank}/cases/{case_id}")
        log = await read_api(f"{bank}/shadow-log")
        still_waiting = await read_api(f"{stack.FLOOD_BANK}/approvals")
    require((after["status"], after["verdict"]) == ("closed", "not_fraud"), "the API did not store the verdict")
    added = len(after["labels"]) - len(before["labels"])
    require(added == 1, f"one verdict on screen made {added} labels")
    require(after["actions"] == before["actions"], "a verdict changed an action")
    check_log_values(seen["log"], log)
    check_task_values(seen["tasks"], waiting["items"])
    answered = len(waiting["items"]) - len(still_waiting["items"])
    require(answered == 1, f"one approval on screen closed {answered} tasks")
    key = f"1 verdict made {added} label; 1 approval closed {answered} task; {log['with_outcome']} outcomes known"
    return CheckOutcome(key, {**seen, "labels_added": added, "tasks_closed": answered})


async def full_u3(workspace: Any) -> CheckOutcome:
    """22u-3 edge: the overflowing queue shows the API's order, harms and totals; an empty queue says so."""
    async with stack.console_api(workspace):
        seen = await use_browser("22u-3")
        queue = await read_api(f"{stack.FLOOD_BANK}/cases?limit=200")
    items = queue["items"]
    beyond = queue["total_open"] - queue["capacity"]
    require(queue["overflow_count"] == beyond > 0, "the seeded queue does not overflow")
    require(queue["total_open"] == _STATE["seeded"].flood_open, "the API lost a case")
    require(len(seen["accounts"]) == len(items), f"the screen listed {len(seen['accounts'])} of {len(items)} cases")
    in_order = all(text.startswith(item["account_id"]) for text, item in zip(seen["accounts"], items, strict=True))
    require(in_order, "the screen changed the queue order")
    require(seen["harms"] == [format_rupees(item["waiting_harm_paise"]) for item in items], "a waiting harm differs")
    totals = [seen["totalOpen"], seen["capacity"], seen["overflowCount"], seen["overflowHarm"]]
    expected = [str(queue["total_open"]), str(queue["capacity"]), str(queue["overflow_count"]),
                format_rupees(queue["overflow_harm_paise"])]
    require(totals == [[value] for value in expected], f"the totals {totals} are not {expected}")
    key = f"{len(items)} cases in the API's order; {expected[2]} beyond {expected[1]}, {expected[3]} left waiting"
    return CheckOutcome(key, {"listed": len(items), "total_open": queue["total_open"], "capacity": queue["capacity"],
                              "overflow_count": queue["overflow_count"],
                              "overflow_harm_paise": queue["overflow_harm_paise"]})


async def full_u4(workspace: Any) -> CheckOutcome:
    """22u-4 negative: with the API stopped, every case screen says so and shows no number."""
    del workspace
    seen = await use_browser("22u-4")
    require(seen["unavailable"] == seen["screens"] > 0, f"only {seen['unavailable']} screens said unavailable")
    return CheckOutcome(f"{seen['unavailable']} of {seen['screens']} screens say the data is unavailable", seen)


async def full_u5(workspace: Any) -> CheckOutcome:
    """22u-5 gates: lint, types, unit tests and API drift pass; then the evidence of this run is written."""
    del workspace
    for gate in GATES:
        await run_in_ui(npm(*gate))
    screenshots = len(list(SCREENSHOT_DIR.glob("*.png")))
    require(screenshots > 0, "the run saved no screenshot")
    return CheckOutcome(f"{len(GATES)} gates passed, {screenshots} screenshots saved",
                        {"gates": [" ".join(gate) for gate in GATES], "screenshots": screenshots})


def write_evidence() -> None:
    """
    WHAT: Writes the evidence of a run in which all five checks passed, with the machine it ran on.

    WHY: Evidence from a partly failed run would let the quick mode pass on old luck, so it is not written.
    """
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
    """
    WHAT: The quick form of every check: the committed record of a full run, refused when it no longer applies.

    Raises:
        ValueError: when there is no evidence, the check did not pass, or a covered file changed since.
    """
    if not EVIDENCE_PATH.is_file():
        raise ValueError(f"{EVIDENCE_PATH} is missing; run python -m showcase --level 22 --part u and commit it")
    document = orjson.loads(EVIDENCE_PATH.read_bytes())
    record = document["checks"].get(check_id, {})
    require(record.get("status") == PASS, f"the evidence has no passed run of {check_id}")
    recorded = document["inputs_sha256"]
    # Our own list is walked, not the recorded one, so evidence that skipped a file cannot pass.
    changed = [name for name in COVERED_FILES if recorded.get(name) != file_sha256(REPO_ROOT / name)]
    require(not changed, f"changed since the evidence was recorded, run --level 22 --part u again: {changed}")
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


def find_missing_ui_tools() -> list[str]:
    """Says what the full run lacks; the quick run needs nothing but the evidence."""
    if is_quick() or (UI_DIR / "node_modules").is_dir():
        return []
    return ["the UI dependencies are not installed; run npm ci in ui, then npx playwright install chromium"]


def get_checks() -> list[CheckDefinition]:
    """Returns the five part u checks. The queue is read before anything on screen changes it."""

    def d(name: str, kind: str, proves: str, full: Any, cause: str, where: str) -> CheckDefinition:
        """Builds one part u check; its id is the first word of its name."""
        run = checked(name.split()[0], full)
        return CheckDefinition(
            name=name, kind=kind, proves=proves, run=run, likely_cause=cause, where_to_look=where, part="u"
        )

    return [
        d("22u-1 a prepared case opens from the queue with its evidence", "normal",
          "The case page shows every report, action and payment the API holds for the case.", full_u1,
          "The queue link, the case page or the money picture lost something.",
          "ui/src/pages/CasePage.tsx, ui/src/components/MoneyFlow.tsx"),
        d("22u-3 a queue beyond capacity shows what is left waiting", "edge",
          "Order, harms and totals on screen equal the API's; an empty queue says that no case is waiting.", full_u3,
          "The page sorts or sums by itself, or the capacity line is missing.", "ui/src/pages/CasesPage.tsx"),
        d("22u-2 one verdict on screen is one label in the API", "consistency",
          "Deciding on screen adds exactly one label and changes no action; approving closes exactly one task.",
          full_u2, "The page sent the answer twice, or not at all.",
          "ui/src/cases/DecidePanel.tsx, ui/src/pages/ApprovalsPage.tsx, api/v1/console_cases.py"),
        d("22u-4 a stopped API leaves no numbers on screen", "negative",
          "The queue, the case, the shadow log and the approvals all say that the data is unavailable.", full_u4,
          "A page keeps old values after a failed request.", "ui/src/hooks/useEndpoint.ts"),
        d("22u-5 the UI gates pass", "consistency",
          "Lint, types, unit tests and API drift pass on the code the browser just used.", full_u5,
          "A UI file was changed without its checks.", "ui/package.json"),
    ]
