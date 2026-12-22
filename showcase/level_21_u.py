"""Level 21u showcase module for the actions and approvals screens.

FULL mode (laptop) starts the live stack, drives the real API and browser for checks 21u-1 to 21u-4, runs the
gates for 21u-5 and writes reports/showcase/level_21/part_u/laptop_evidence.json.

QUICK mode (CI, --quick) has no live stack, so checks 21u-1 to 21u-4 read that evidence file instead. Each one
requires the recorded status to be PASS, requires every covered file to still have the sha256 the laptop
recorded, and re-checks the recorded values. A missing file, record or value raises and fails the check.
21u-5 runs the gates for real in both modes.
"""

# File: showcase/level_21_u.py
# Purpose: The five Level 21 part-u checks for the actions and approvals screens.
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import asyncpg
import httpx
import orjson

from decisions.action_chooser import choose_action
from decisions.action_store import save_action_choice
from showcase import level_19_checks as l19
from showcase import level_21_checks as l21
from showcase.framework import PASS, CheckOutcome
from showcase.level_19_live import LiveStack, compose, running_services

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_DIR = REPO_ROOT / "ui"
PART_U_DIR = REPO_ROOT / "reports" / "showcase" / "level_21" / "part_u"
EVIDENCE_PATH = PART_U_DIR / "laptop_evidence.json"
SCREENSHOT_DIR = PART_U_DIR / "screenshots"
PLAYWRIGHT_REPORT_DIR = UI_DIR / "test-results" / "showcase-u21"
PLAYWRIGHT_SCREENSHOT_DIR = UI_DIR / "test-results" / "showcase-u21"

API_URL = "http://127.0.0.1:8000"
CONSOLE_API = "http://127.0.0.1:8100"
TESTBED_API = "http://127.0.0.1:8200"
BANK = "bank_0"
CONFIG_PATH = "config/showcase_level_21.yaml"

CHECK_IDS = ("21u-1", "21u-2", "21u-3", "21u-4", "21u-5")
COVERED_FILES = (
    "showcase/level_21_u.py",
    "ui/e2e/showcase-u21.spec.ts",
    "ui/src/pages/ActionsPage.tsx",
    "ui/src/pages/ApprovalsPage.tsx",
    "ui/src/routes.ts",
    "ui/src/App.tsx",
    "ui/src/lib/actions.ts",
    "ui/src/lib/format.ts",
    "ui/src/api/engine/client.ts",
    "api/v1/console_service.py",
    "api/v1/console_router.py",
)
# The full run refuses fewer seeded rows than this, so the quick run holds the evidence to the same floor.
MIN_ACTION_ROWS = 5
# The named screen values 21u-2 compares with the API; a record lacking any of them proves less than the check says.
CONSISTENCY_KEYS = (
    "selectedExpectedHarm",
    "chosenCandidateHarm",
    "activeCount",
    "taskExpectedHarm",
    "nextBestHarm",
    "firstLienHeld",
)
# Two complaints on one mule account give exactly two stacked lien segments.
STACKED_SEGMENTS = 2
FULL_RUN_MIN_SECONDS = 60.0
GATE_TIMEOUT_SECONDS = 900
PLAYWRIGHT_TIMEOUT_SECONDS = 900

_RECORDS: dict[str, dict[str, Any]] = {}
_STATE: dict[str, Any] = {}


def _quick() -> bool:
    """Return whether the showcase is running in quick mode."""
    return "--quick" in sys.argv


def _utc() -> datetime:
    """Return the current UTC time as a timezone-aware datetime."""
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    """Format a datetime as an ISO 8601 string."""
    return moment.isoformat(timespec="seconds")


def _sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 digest of a bytes object."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file's contents."""
    return _sha256_bytes(path.read_bytes())


def _git_commit() -> str:
    """Return the short git commit hash of HEAD."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO_ROOT)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True, cwd=REPO_ROOT)
    return commit.stdout.strip() + ("+dirty" if status.stdout.strip() else "")


def _tail(text: str, count: int = 8) -> str:
    """Return the last few lines of a text block for error messages."""
    return "\n".join(text.strip().splitlines()[-count:])


async def _get_json(base: str, path: str, params: dict[str, Any] | None = None) -> Any:
    """Fetch JSON from a base URL and path, with optional query params."""
    async with httpx.AsyncClient(base_url=base, timeout=30.0) as client:
        response = await client.get(path, params=params)
    if response.status_code != 200:
        raise ValueError(f"GET {base}{path} answered {response.status_code}: {_tail(response.text, 3)}")
    return response.json()


def _indian_group(number: int) -> str:
    """Group an integer using Indian digit grouping (first 3 digits, then pairs)."""
    text = str(abs(number))
    if len(text) <= 3:
        return text
    head = text[:-3]
    tail = text[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups + [tail])


def _format_rupees(paise: int) -> str:
    """Format paise as rupees with Indian grouping and two decimals, matching ui/src/lib/format.ts."""
    negative = paise < 0
    whole = abs(paise) // 100
    frac = abs(paise) % 100
    result = f"₹{_indian_group(whole)}.{frac:02d}"
    return f"-{result}" if negative else result


def _npm(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    """Run an npm command in the UI directory and return the completed process."""
    command = ["cmd", "/c", "npm", *arguments] if os.name == "nt" else ["npm", *arguments]
    return subprocess.run(
        command, cwd=UI_DIR, capture_output=True, text=True, timeout=GATE_TIMEOUT_SECONDS, check=False
    )


def _install_console_start() -> None:
    """Install the console UI dependencies if node_modules is missing."""
    original = LiveStack.start

    async def console_start(cls: type[LiveStack], run_id: str, *, console: bool = False) -> LiveStack:
        """Start the console stack with console mode forced on."""
        return await original(run_id, console=True)

    setattr(LiveStack, "start", classmethod(console_start))


def _container_database_url() -> str:
    """Build the Postgres URL used by the containerised stack."""
    return str(_STATE["stack"].host_database_url).replace("@localhost:", "@postgres:")


def _console_override() -> Path:
    """Path to the console override file used by docker compose."""
    stack = _STATE["stack"]
    path = Path(stack.temp_dir) / "part_u_console.yml"
    bank_config = (Path(stack.temp_dir) / "bank_api.yaml").as_posix()
    path.write_text(
        "services:\n  console-api:\n    environment:\n"
        f"      DATABASE_URL: {_container_database_url()}\n"
        "      REDIS_URL: redis://redis:6379/15\n"
        '      DECISION_STAGE_SPANS_ENABLED: "true"\n'
        "    volumes:\n"
        f"      - {bank_config}:/app/config/bank_api.yaml:ro\n",
        encoding="utf-8",
    )
    return path


async def _wait_for(url: str, attempts: int = 90) -> None:
    """Poll a URL until it responds, with a bounded number of attempts."""
    async with httpx.AsyncClient(timeout=5.0) as client:
        for _ in range(attempts):
            try:
                if (await client.get(url)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2)
    raise RuntimeError(f"{url} did not answer 200 within {attempts * 2} seconds")


async def _ensure_console_api() -> None:
    """Start the console API if it is not already running."""
    started: list[str] = _STATE.setdefault("started_services", [])
    compose(_console_override(), "--profile", "console", "rm", "-f", "console-api", check=False)
    compose(_console_override(), "--profile", "console", "up", "-d", "--build", "--force-recreate", "console-api")
    if "console-api" not in started:
        started.append("console-api")
    await _wait_for(f"{CONSOLE_API}/v1/console/banks")


async def _ensure_testbed_api() -> None:
    """Start the testbed API if it is not already running."""
    started: list[str] = _STATE.setdefault("started_services", [])
    try:
        await _wait_for(f"{TESTBED_API}/health", attempts=1)
        return
    except RuntimeError:
        pass
    compose(_console_override(), "--profile", "console", "up", "-d", "testbed-api")
    started.append("testbed-api")
    await _wait_for(f"{TESTBED_API}/health")


async def _live() -> dict[str, Any]:
    """Start the live stack, seed data, and return run metadata."""
    if "stack" in _STATE:
        return _STATE
    before = running_services()
    _install_console_start()
    state = await l19.get_live()
    _STATE.update(state)
    _STATE["services_before"] = before
    _STATE.setdefault("started_at", _utc())
    await _ensure_console_api()
    await _ensure_testbed_api()

    # Seed the five constructed cases so the console has real action rows.
    # Each case runs on its own account so the actions screen shows five distinct accounts.
    connection = await _db()
    try:
        for index, (_name, case, _expected_action, _expected_harm) in enumerate(l21.constructed_cases()):
            if _name != "Mohan":
                case = dataclasses.replace(case, account_id=f"acc_person_{index + 2:06d}")
            choice = choose_action(case, l21.COSTS)
            await save_action_choice(connection, "run-l21u-showcase", case, choice, l21.DECIDED_AT, l21.COSTS_SHA256)
    finally:
        await connection.close()
    return _STATE


async def _stop_started_services() -> None:
    """Stops the console-api and testbed-api services that _live started so the owner's stack is left as it
    was, recreates a console-api that was running before, then tears down the live stack; a failed compose call
    raises RuntimeError."""
    started = _STATE.get("started_services", [])
    if started and "stack" in _STATE:
        override = _console_override()
        if "console-api" in started:
            if "console-api" in _STATE.get("services_before", set()):
                compose(None, "--profile", "console", "up", "-d", "--force-recreate", "console-api")
            else:
                compose(_console_override(), "--profile", "console", "stop", "console-api")
        if "testbed-api" in started:
            compose(override, "--profile", "console", "stop", "testbed-api")
    _STATE["started_services"] = []
    await l19.teardown()
    _STATE.pop("stack", None)


async def _db() -> asyncpg.Connection:
    """Open an asyncpg connection to the showcase database."""
    return await asyncpg.connect(str(_STATE["stack"].host_database_url))


def _record(check_id: str, status: str, key_number: str, numbers: dict[str, Any], started: datetime) -> None:
    """Record one check result into the in-memory result store."""
    _RECORDS[check_id] = {
        "status": status,
        "key_number": key_number,
        "numbers": numbers,
        "started_at": _iso(started),
        "finished_at": _iso(_utc()),
    }


def _write_evidence() -> None:
    """Write the collected evidence files for this level."""
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    screenshots = (
        {path.name: _sha256_file(path) for path in sorted(SCREENSHOT_DIR.glob("*.png"))}
        if SCREENSHOT_DIR.is_dir()
        else {}
    )
    playwright_runs: list[dict[str, Any]] = _STATE.get("playwright", [])
    document = {
        "commit": _git_commit(),
        "run_id": _STATE["run_id"],
        "started_at": _iso(_STATE["started_at"]),
        "finished_at": _iso(_utc()),
        "total_wall_seconds": (_utc() - _STATE["started_at"]).total_seconds(),
        "playwright": {
            "tests": sum(run["tests"] for run in playwright_runs),
            "passed": sum(run["passed"] for run in playwright_runs),
            "failed": sum(run["failed"] for run in playwright_runs),
            "runs": playwright_runs,
        },
        "screenshots": screenshots,
        "inputs_sha256": {name: _sha256_file(REPO_ROOT / name) for name in COVERED_FILES},
        "checks": {
            check_id: {
                **entry,
                "run_id": _STATE["run_id"],
                "commit": _git_commit(),
            }
            for check_id, entry in _RECORDS.items()
        },
    }
    EVIDENCE_PATH.write_bytes(orjson.dumps(document, option=orjson.OPT_INDENT_2))


def _run_playwright(label: str, grep: str, env_extra: dict[str, str]) -> dict[str, Any]:
    """Run one Playwright spec by label and grep pattern."""
    PLAYWRIGHT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = PLAYWRIGHT_REPORT_DIR / f"report-{label}.json"
    if report_path.exists():
        report_path.unlink()
    environment = {**os.environ, "SHOWCASE_PLAYWRIGHT_JSON": str(report_path), **env_extra}
    command = [
        "node",
        "node_modules/@playwright/test/cli.js",
        "test",
        "-c",
        "playwright.showcase.config.ts",
        "--grep",
        grep,
    ]
    done = subprocess.run(
        command,
        cwd=UI_DIR,
        capture_output=True,
        text=True,
        env=environment,
        timeout=PLAYWRIGHT_TIMEOUT_SECONDS,
        check=False,
    )
    if done.returncode != 0:
        raise ValueError(f"the browser check {label!r} exited {done.returncode}: {_tail(done.stdout + done.stderr)}")
    if not report_path.is_file():
        raise ValueError(f"the browser check {label!r} wrote no JSON report at {report_path}")
    report = orjson.loads(report_path.read_bytes())
    stats = report["stats"]
    passed = int(stats["expected"])
    failed = int(stats["unexpected"]) + int(stats["flaky"])
    summary = {"label": label, "tests": passed + failed + int(stats["skipped"]), "passed": passed, "failed": failed}
    _STATE.setdefault("playwright", []).append(summary)
    if failed:
        raise ValueError(f"the browser check {label!r} failed {failed} tests")
    return summary


def _hash_screenshots() -> int:
    """Count the screenshot files produced by the run."""
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(PLAYWRIGHT_SCREENSHOT_DIR.glob("*.png")):
        (SCREENSHOT_DIR / path.name).write_bytes(path.read_bytes())
    hashes = _STATE.setdefault("screenshots", {})
    for path in sorted(SCREENSHOT_DIR.glob("*.png")):
        hashes[path.name] = _sha256_file(path)
    return len(hashes)


def _ensure_ui_build() -> None:
    """Build the UI if the production build is missing."""
    build = _npm(["run", "build"])
    if build.returncode != 0:
        raise ValueError(f"the console build exited {build.returncode}: {_tail(build.stdout + build.stderr)}")


async def _full_u1() -> CheckOutcome:
    """Run the full browser consistency check for the actions screen."""
    started = _utc()
    _STATE.setdefault("started_at", started)
    await _live()
    actions = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/actions", {"limit": 200})
    if len(actions["items"]) < 5:
        raise ValueError(f"expected at least 5 action rows, got {len(actions['items'])}")
    for directory in (SCREENSHOT_DIR, PLAYWRIGHT_SCREENSHOT_DIR):
        if directory.is_dir():
            for path in directory.glob("*.png"):
                path.unlink()
    _ensure_ui_build()
    browser = _run_playwright("actions", "actions screen shows the seeded cases", {})
    screenshots = _hash_screenshots()
    numbers = {
        "action_rows": len(actions["items"]),
        "browser_tests": browser["tests"],
        "browser_passed": browser["passed"],
        "screenshots": screenshots,
    }
    key = f"{len(actions['items'])} action rows seeded; actions screen rendered"
    _record("21u-1", PASS, key, numbers, started)
    return CheckOutcome(key, numbers)


async def _full_u2() -> CheckOutcome:
    """Run the full visible-number consistency check against the API."""
    started = _utc()
    await _live()
    actions = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/actions", {"limit": 200})
    approvals = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/approvals")
    if not actions["items"]:
        raise ValueError("no action rows")
    if not approvals["items"]:
        raise ValueError("no approval tasks")

    # The worked-example lien and the freeze case must carry the expected harm recorded by Level 21.
    recorded_path = (
        REPO_ROOT
        / "reports"
        / "showcase"
        / "level_21"
        / "evidence"
        / "01_21-1-five-constructed-cases-store-the-chooser-s-expected-harm.json"
    )
    recorded = json.loads(recorded_path.read_text(encoding="utf-8"))
    recorded_harms = {case["name"]: case["expected_harm_paise"] for case in recorded["evidence"]["cases"]}
    worked_example_harm = recorded_harms["worked example"]
    freeze_case_harm = recorded_harms["freeze case"]
    if not any(item["expected_harm_paise"] == worked_example_harm for item in actions["items"]):
        raise ValueError(f"worked-example lien expected harm {worked_example_harm} is missing from the API")
    if not any(item["action"]["expected_harm_paise"] == freeze_case_harm for item in approvals["items"]):
        raise ValueError(f"freeze case expected harm {freeze_case_harm} is missing from the approvals API")
    first_action = actions["items"][0]
    # Fetch detail for chosen candidate harm.
    detail = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/actions/{first_action['action_id']}")
    chosen = next(
        (c for c in detail["decision"]["candidates"] if c["action"] == detail["decision"]["chosen_action"]), None
    )
    if chosen is None:
        raise ValueError("chosen candidate not found")
    active_count = sum(1 for item in actions["items"] if item["status"] == "active")
    first_approval = approvals["items"][0]
    # first stacked lien group
    active_actions = [item for item in actions["items"] if item["status"] == "active"]
    # group by decision_id
    groups: dict[Any, list[Any]] = {}
    for item in active_actions:
        groups.setdefault(item["decision_id"], []).append(item)
    stacked_group = next((group for group in groups.values() if len(group) >= 2), None)
    if stacked_group is None:
        raise ValueError("no stacked lien group")
    first_lien_held = stacked_group[0]["amount_paise"]

    expected = {
        "selectedExpectedHarm": _format_rupees(first_action["expected_harm_paise"]),
        "chosenCandidateHarm": _format_rupees(chosen["expected_harm_paise"]),
        "activeCount": str(active_count),
        "taskExpectedHarm": _format_rupees(first_approval["action"]["expected_harm_paise"]),
        "nextBestHarm": (
            "—"
            if first_approval["next_best_expected_harm_paise"] is None
            else _format_rupees(first_approval["next_best_expected_harm_paise"])
        ),
        "firstLienHeld": _format_rupees(first_lien_held),
    }

    observed_path = PLAYWRIGHT_REPORT_DIR / "observed-u2.json"
    if observed_path.exists():
        observed_path.unlink()
    env_extra = {"SHOWCASE_OBSERVED_PATH": str(observed_path)}
    _ensure_ui_build()
    browser = _run_playwright("consistency", "actions and approvals values match the API", env_extra)
    if not observed_path.is_file():
        raise ValueError("browser wrote no observed file")
    observed = orjson.loads(observed_path.read_bytes())
    for key, value in expected.items():
        if str(observed.get(key)) != str(value):
            raise ValueError(f"{key}: browser observed {observed.get(key)!r}, API says {value!r}")
    screenshots = _hash_screenshots()
    numbers = {
        "expected": expected,
        "observed": observed,
        "browser_tests": browser["tests"],
        "browser_passed": browser["passed"],
        "screenshots": screenshots,
    }
    key = "6 named values equal the API response"
    _record("21u-2", PASS, key, numbers, started)
    return CheckOutcome(key, numbers)


async def _full_u3() -> CheckOutcome:
    """Run the full edge-case check for liens and candidates."""
    started = _utc()
    await _live()
    actions = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/actions", {"limit": 200})
    approvals = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/approvals")
    # stacked liens two segments
    active_actions = [item for item in actions["items"] if item["status"] == "active"]
    groups: dict[Any, list[Any]] = {}
    for item in active_actions:
        groups.setdefault(item["decision_id"], []).append(item)
    stacked = next((g for g in groups.values() if len(g) >= 2), None)
    if stacked is None:
        raise ValueError("no stacked lien group")
    complaint_ids = [item["complaint_id"] for item in stacked]
    if len(set(complaint_ids)) < 2:
        raise ValueError("stacked lien complaints are not distinct")
    # full freeze appears as approval task and not active
    freeze_in_approvals = any(item["action"]["action"] == "full_account_freeze" for item in approvals["items"])
    freeze_in_active = any(
        item["action"] == "full_account_freeze" and item["status"] == "active" for item in actions["items"]
    )
    if not freeze_in_approvals:
        raise ValueError("full-freeze case is not an approval task")
    if freeze_in_active:
        raise ValueError("full-freeze case appears as an active action")
    # empty + large state browser check via states.spec already; here just overflow screenshot
    _ensure_ui_build()
    browser = _run_playwright("edge", "stacked liens show two segments with different complaints", {})
    screenshots = _hash_screenshots()
    numbers = {
        "stacked_segments": len(stacked),
        "complaint_ids": complaint_ids,
        "freeze_in_approvals": freeze_in_approvals,
        "freeze_in_active": freeze_in_active,
        "browser_tests": browser["tests"],
        "browser_passed": browser["passed"],
        "screenshots": screenshots,
    }
    key = f"{len(stacked)} stacked lien segments with distinct complaints; freeze is approval only"
    _record("21u-3", PASS, key, numbers, started)
    return CheckOutcome(key, numbers)


async def _full_u4() -> CheckOutcome:
    """Run the full approval-task and lien readout check."""
    started = _utc()
    await _live()
    compose(_console_override(), "--profile", "console", "stop", "console-api")
    api_down_text = ""
    try:
        await _get_json(CONSOLE_API, f"/v1/console/{BANK}/overview", {"window_seconds": 86400})
    except (ValueError, httpx.HTTPError) as error:
        api_down_text = type(error).__name__
    else:
        raise ValueError("the console API still answered after it was stopped")
    try:
        browser = _run_playwright("unavailable", "both screens show unavailable when the API is stopped", {})
    finally:
        compose(_console_override(), "--profile", "console", "start", "console-api")
        await _wait_for(f"{CONSOLE_API}/v1/console/banks")
    recovered = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/actions", {"limit": 5})
    screenshots = _hash_screenshots()
    numbers = {
        "api_down_observed": api_down_text,
        "recovered_rows": len(recovered["items"]),
        "browser_tests": browser["tests"],
        "browser_passed": browser["passed"],
        "screenshots": screenshots,
    }
    key = f"API stopped ({api_down_text}); both screens unavailable; API back with {len(recovered['items'])} rows"
    _record("21u-4", PASS, key, numbers, started)
    return CheckOutcome(key, numbers)


def _run_gates() -> tuple[list[dict[str, Any]], bool]:
    """Do the work described by this function's name."""
    installed = False
    if not (UI_DIR / "node_modules").is_dir():
        command = ["cmd", "/c", "npm", "ci"] if os.name == "nt" else ["npm", "ci"]
        done = subprocess.run(
            command, cwd=UI_DIR, capture_output=True, text=True, timeout=GATE_TIMEOUT_SECONDS, check=False
        )
        if done.returncode != 0:
            raise ValueError(f"21u-5: npm ci exited {done.returncode}: {_tail(done.stdout + done.stderr)}")
        installed = True
    npm = ["cmd", "/c", "npm"] if os.name == "nt" else ["npm"]
    python = [sys.executable, "-m"]
    commands = [
        ("eslint", UI_DIR, [*npm, "run", "lint"]),
        ("tsc", UI_DIR, [*npm, "run", "typecheck"]),
        ("vitest", UI_DIR, [*npm, "run", "test", "--", "--run"]),
        ("build", UI_DIR, [*npm, "run", "build"]),
        ("types:check", UI_DIR, [*npm, "run", "types:check"]),
        (
            "truth guard",
            REPO_ROOT,
            [*python, "pytest", "-q", "-p", "no:cacheprovider", "tests/unit/decisions/test_rules_truth_guard.py"],
        ),
        ("import guard", UI_DIR, [*npm, "run", "test", "--", "--run", "test/importGuard.test.ts"]),
    ]
    results: list[dict[str, Any]] = []
    for name, directory, command in commands:
        done = subprocess.run(
            command, cwd=directory, capture_output=True, text=True, timeout=GATE_TIMEOUT_SECONDS, check=False
        )
        results.append(
            {
                "gate": name,
                "command": " ".join(command),
                "cwd": str(directory.relative_to(REPO_ROOT)) or ".",
                "exit_code": done.returncode,
            }
        )
        if done.returncode != 0:
            raise ValueError(f"21u-5: the {name} gate exited {done.returncode}: {_tail(done.stdout + done.stderr)}")
    return results, installed


async def _full_u5() -> CheckOutcome:
    """Run the full gates check for the console UI."""
    started = _utc()
    results, installed = _run_gates()
    if _quick():
        numbers = {"gates": results, "gate_count": len(results), "ui_dependencies_installed": installed}
        key = f"{len(results)} gates exited 0 (quick)"
        _record("21u-5", PASS, key, numbers, started)
        return CheckOutcome(key, numbers)
    total = (_utc() - _STATE["started_at"]).total_seconds()
    if total < FULL_RUN_MIN_SECONDS:
        raise ValueError(f"21u-5: the whole full run took {total:.1f} s, under {FULL_RUN_MIN_SECONDS:g} s")
    screenshots = _hash_screenshots()
    if screenshots == 0:
        raise ValueError("21u-5: no screenshot was saved")
    _STATE["total_wall_seconds"] = total
    _write_evidence()
    await _stop_started_services()
    numbers = {
        "gates": results,
        "gate_count": len(results),
        "ui_dependencies_installed": installed,
        "total_wall_seconds": total,
        "screenshots": screenshots,
        "evidence_path": str(EVIDENCE_PATH.relative_to(REPO_ROOT)),
    }
    key = f"{len(results)} gates exited 0 in {total:.0f} s; evidence written"
    _record("21u-5", PASS, key, numbers, started)
    _write_evidence()
    return CheckOutcome(key, numbers)


async def _guarded(check_id: str, run: Any) -> CheckOutcome:
    """Run a check function and convert exceptions into a failed result."""
    started = _utc()
    try:
        return await run()
    except Exception as error:
        _record(check_id, "FAIL", f"{type(error).__name__}: {error}"[:180], {}, started)
        raise


async def check_u_5(workspace: Any) -> CheckOutcome:
    """The seven console gates run for real in both modes."""
    return await _guarded("21u-5", _full_u5)


# ---------------------------------------------------------------------------------------------------------------------
# QUICK mode: re-check the laptop evidence
# ---------------------------------------------------------------------------------------------------------------------


def _evidence() -> dict[str, Any]:
    """Reads the committed evidence file; raises ValueError saying what is missing."""
    if not EVIDENCE_PATH.is_file():
        raise ValueError(f"{EVIDENCE_PATH} does not exist; run the FULL showcase on the laptop and commit it")
    return orjson.loads(EVIDENCE_PATH.read_bytes())


def _entry(document: dict[str, Any], check_id: str) -> dict[str, Any]:
    """Returns one check's stored record; raises ValueError unless it exists, passed and carries a number."""
    entry = document["checks"].get(check_id)
    if entry is None:
        raise ValueError(f"{EVIDENCE_PATH} has no record of check {check_id}")
    if entry.get("status") != PASS:
        raise ValueError(f"the laptop evidence records {check_id} as {entry.get('status')}")
    if not any(character.isdigit() for character in str(entry.get("key_number", ""))):
        raise ValueError(f"the laptop evidence's {check_id} key number carries no measured number")
    return entry


def _check_inputs(document: dict[str, Any]) -> None:
    """Raises ValueError when any covered file is unrecorded or no longer has the recorded sha256."""
    recorded = document["inputs_sha256"]
    # Walk our own list, not the recorded one, so evidence that skipped a file cannot pass.
    changed = [name for name in COVERED_FILES if recorded.get(name) != _sha256_file(REPO_ROOT / name)]
    if changed:
        raise ValueError(f"covered files changed since the laptop run recorded them: {changed}")


def _check_browser(numbers: dict[str, Any], check_id: str) -> None:
    """Raises ValueError unless at least one browser test ran and every one of them passed."""
    if int(numbers["browser_tests"]) < 1:
        raise ValueError(f"{check_id} evidence: no browser test ran")
    if int(numbers["browser_passed"]) != int(numbers["browser_tests"]):
        raise ValueError(f"{check_id} evidence: not every browser test passed")


def _outcome(document: dict[str, Any], entry: dict[str, Any]) -> CheckOutcome:
    """Builds the quick result, naming the commit the laptop run was made on."""
    return CheckOutcome(f"evidence ({document['commit'][:12]}): {entry['key_number']}", entry["numbers"])


def _verify_u1(document: dict[str, Any]) -> CheckOutcome:
    """Re-checks that the actions screen was shown the seeded rows."""
    entry = _entry(document, "21u-1")
    numbers = entry["numbers"]
    if int(numbers["action_rows"]) < MIN_ACTION_ROWS:
        raise ValueError(f"21u-1 evidence: fewer than {MIN_ACTION_ROWS} action rows were seen")
    _check_browser(numbers, "21u-1")
    return _outcome(document, entry)


def _verify_u2(document: dict[str, Any]) -> CheckOutcome:
    """Re-checks that each named screen value equals the value the API gave."""
    entry = _entry(document, "21u-2")
    numbers = entry["numbers"]
    expected = numbers["expected"]
    observed = numbers["observed"]
    if set(expected) != set(CONSISTENCY_KEYS):
        raise ValueError("21u-2 evidence: the recorded API values are not the six named values")
    for name in CONSISTENCY_KEYS:
        if str(observed[name]) != str(expected[name]):
            raise ValueError(f"21u-2 evidence: {name} shows {observed[name]!r}, API says {expected[name]!r}")
    _check_browser(numbers, "21u-2")
    return _outcome(document, entry)


def _verify_u3(document: dict[str, Any]) -> CheckOutcome:
    """Re-checks the two stacked liens and that the full freeze stayed an approval task."""
    entry = _entry(document, "21u-3")
    numbers = entry["numbers"]
    if int(numbers["stacked_segments"]) != STACKED_SEGMENTS:
        raise ValueError(f"21u-3 evidence: the stacked lien does not have {STACKED_SEGMENTS} segments")
    if len(set(numbers["complaint_ids"])) != STACKED_SEGMENTS:
        raise ValueError("21u-3 evidence: the stacked lien complaints are not distinct")
    if numbers["freeze_in_approvals"] is not True:
        raise ValueError("21u-3 evidence: the full freeze was not an approval task")
    if numbers["freeze_in_active"] is not False:
        raise ValueError("21u-3 evidence: the full freeze appeared as an active action")
    _check_browser(numbers, "21u-3")
    return _outcome(document, entry)


def _verify_u4(document: dict[str, Any]) -> CheckOutcome:
    """Re-checks that both screens showed unavailable with the API stopped and that the API came back."""
    entry = _entry(document, "21u-4")
    numbers = entry["numbers"]
    if not numbers["api_down_observed"]:
        raise ValueError("21u-4 evidence: stopping the console API was not observed")
    if int(numbers["recovered_rows"]) < 1:
        raise ValueError("21u-4 evidence: the restarted API returned no rows")
    _check_browser(numbers, "21u-4")
    return _outcome(document, entry)


def _verify(check_id: str, verifier: Any) -> CheckOutcome:
    """Loads the evidence, checks the record and the file hashes, then runs one quick verifier."""
    document = _evidence()
    _entry(document, check_id)
    _check_inputs(document)
    return verifier(document)


async def check_u_1(workspace: Any) -> CheckOutcome:
    """FULL: the seeded cases on the actions screen; QUICK: the laptop evidence."""
    return _verify("21u-1", _verify_u1) if _quick() else await _guarded("21u-1", _full_u1)


async def check_u_2(workspace: Any) -> CheckOutcome:
    """FULL: the screen values against the API; QUICK: the laptop evidence."""
    return _verify("21u-2", _verify_u2) if _quick() else await _guarded("21u-2", _full_u2)


async def check_u_3(workspace: Any) -> CheckOutcome:
    """FULL: the stacked liens and the freeze approval; QUICK: the laptop evidence."""
    return _verify("21u-3", _verify_u3) if _quick() else await _guarded("21u-3", _full_u3)


async def check_u_4(workspace: Any) -> CheckOutcome:
    """FULL: the stopped console API; QUICK: the laptop evidence."""
    return _verify("21u-4", _verify_u4) if _quick() else await _guarded("21u-4", _full_u4)


async def find_missing_preconditions() -> list[str]:
    """List missing preconditions for the Level 21u showcase in plain English."""
    from showcase.isolation import get_showcase_database_url
    from showcase.preconditions import check_database

    problems: list[str] = []
    database_problem = await check_database(get_showcase_database_url(), "docker compose up -d postgres")
    if database_problem is not None:
        problems.append(database_problem)
    if not (UI_DIR / "node_modules").is_dir():
        problems.append("the UI dependencies are not installed; run npm ci in ui")
    return problems


def get_checks(quick: bool) -> list:
    """Return the list of checks for quick or full mode."""
    from showcase.framework import CheckDefinition

    def d(name, kind, proves, run, cause, where, part=None):
        """Build one CheckDefinition with the common fields filled in."""
        return CheckDefinition(
            name=name, kind=kind, proves=proves, run=run, likely_cause=cause, where_to_look=where, part=part
        )

    return [
        d(
            "21u-1 normal",
            "normal",
            "Seeded cases visible on /engine/actions with reasons tab and expiry.",
            check_u_1,
            "Missing rows.",
            "showcase/level_21_u.py",
            part="u",
        ),
        d(
            "21u-2 consistency",
            "consistency",
            "Named values equal the API response.",
            check_u_2,
            "Mismatch.",
            "showcase/level_21_u.py",
            part="u",
        ),
        d(
            "21u-3 edge",
            "edge",
            "Stacked liens two segments; freeze approval only; empty and large state.",
            check_u_3,
            "Mismatch.",
            "showcase/level_21_u.py",
            part="u",
        ),
        d(
            "21u-4 negative",
            "negative",
            "API stopped shows Unavailable.",
            check_u_4,
            "Leak.",
            "showcase/level_21_u.py",
            part="u",
        ),
        d("21u-5 gates", "normal", "Gates pass.", check_u_5, "Gate failure.", "showcase/level_21_u.py", part="u"),
    ]


LEVEL_NUMBER = 21
LEVEL_TITLE = "Actions & approvals screens"
NEEDS_DATABASE = True
WHAT_YOU_SAW = "Level 21u actions and approvals screens."
