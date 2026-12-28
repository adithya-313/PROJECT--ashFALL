# File: showcase/level_20_u.py
# Purpose: The seven Level 20 part-u checks, for real. FULL mode starts Level 19's live stack with the console
#          routes, drives the tiny world through it, measures every number from the running stack, the console API
#          and a real browser, and writes reports/showcase/level_20/part_u/laptop_evidence.json. QUICK mode checks
#          that evidence and runs the seven gates for real.
"""WHAT: 20u-1 to 20u-6 measure the running console: overview totals against the database, the stored model page
against reports/level_18, one what-if flip with unchanged table counts, a long account history rendered without
horizontal overflow, a cross-bank 404 with the unavailable state after the console API is stopped, and the proof
tab against every level's result.json. 20u-7 runs the seven gates and records each command and exit code.

WHY: The earlier part u returned PASS without running anything. Every status here is computed from measured data,
and every key number carries the measured numbers so the architect can recompute the cross-checks from the file.

QUICK mode is Level 19's rule: the evidence file must exist, every check must be PASS, the cross-checks must
recompute from the stored inputs, and every covered file must still have its recorded sha256. Check 7 always runs.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import asyncpg
import httpx
import orjson

from showcase import level_19_checks as l19
from showcase.framework import PASS, CheckOutcome
from showcase.level_19_live import REDIS_DATABASE, LiveStack, compose, running_services

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_DIR = REPO_ROOT / "ui"
PART_U_DIR = REPO_ROOT / "reports" / "showcase" / "level_20" / "part_u"
EVIDENCE_PATH = PART_U_DIR / "laptop_evidence.json"
SCREENSHOT_DIR = PART_U_DIR / "screenshots"
PLAYWRIGHT_REPORT_DIR = UI_DIR / "test-results" / "showcase-u"
PLAYWRIGHT_SCREENSHOT_DIR = UI_DIR / "test-results" / "showcase-u"

API_URL = "http://127.0.0.1:8000"
CONSOLE_API = "http://127.0.0.1:8100"
TESTBED_API = "http://127.0.0.1:8200"
BANK = "bank_0"
OTHER_BANK = "bank_1"
# The widest window the overview route allows, so the totals cover the whole recorded run.
WINDOW_SECONDS = 86400
LONG_HISTORY_DECISIONS = 1200
EXPLAIN_TOLERANCE = 1e-5
FULL_RUN_MIN_SECONDS = 60.0
GATE_TIMEOUT_SECONDS = 900
PLAYWRIGHT_TIMEOUT_SECONDS = 900
CHECK_IDS = ("20u-1", "20u-2", "20u-3", "20u-4", "20u-5", "20u-6", "20u-8", "20u-7")
# Files whose recorded sha256 the quick run re-checks: the part-u code, the browser checks and the pages they drive.
COVERED_FILES = (
    "showcase/level_20_u.py",
    "ui/e2e/showcase-u.spec.ts",
    "ui/playwright.showcase.config.ts",
    "config/console_what_if_switches.yaml",
    "api/v1/console_inside_model.py",
    "ui/src/pages/InsideModelPage.tsx",
    "ui/src/model/VoteStrip.tsx",
    "ui/src/model/TreeQuestions.tsx",
    "ui/src/pages/AccountPage.tsx",
    "ui/src/pages/LivePage.tsx",
    "ui/src/pages/ProofPage.tsx",
    "ui/src/routes.ts",
)

_RECORDS: dict[str, dict[str, Any]] = {}
_STATE: dict[str, Any] = {}


# ---------------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------------


def _quick() -> bool:
    """True when this process was started with --quick (the CI mode).

    level_20.py owns the mode flag and hands part u plain check functions, so the command line is the one place
    that says which mode this run is. The CLI is the only caller the showcase uses.
    """
    return "--quick" in sys.argv


def _utc() -> datetime:
    """The current time in UTC."""
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    """One UTC time as ISO-8601 with seconds."""
    return moment.isoformat(timespec="seconds")


def _sha256_bytes(data: bytes) -> str:
    """The line-ending-neutral sha256 of file content, the same rule Level 19 uses."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _sha256_file(path: Path) -> str:
    """The line-ending-neutral sha256 of one file."""
    return _sha256_bytes(path.read_bytes())


def _git_commit() -> str:
    """The full commit hash, with +dirty when the working tree has uncommitted changes."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO_ROOT)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True, cwd=REPO_ROOT)
    return commit.stdout.strip() + ("+dirty" if status.stdout.strip() else "")


def _tail(text: str, count: int = 8) -> str:
    """The last few lines of some output."""
    return "\n".join(text.strip().splitlines()[-count:])


def _sigmoid(value: float) -> float:
    """The logistic function, the same one console_explain uses to turn a margin into a score."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    factor = math.exp(value)
    return factor / (1.0 + factor)


async def _get_json(base: str, path: str, params: dict[str, Any] | None = None) -> Any:
    """GET one JSON answer from a loopback API; a non-200 answer raises with the status and body."""
    async with httpx.AsyncClient(base_url=base, timeout=30.0) as client:
        response = await client.get(path, params=params)
    if response.status_code != 200:
        raise ValueError(f"GET {base}{path} answered {response.status_code}: {_tail(response.text, 3)}")
    return response.json()


async def _post_json(base: str, path: str, body: dict[str, Any]) -> Any:
    """POST one JSON body to a loopback API and return its JSON answer; a non-200 raises."""
    async with httpx.AsyncClient(base_url=base, timeout=60.0) as client:
        response = await client.post(path, json=body)
    if response.status_code != 200:
        raise ValueError(f"POST {base}{path} answered {response.status_code}: {_tail(response.text, 3)}")
    return response.json()


def _npm(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    """Runs one npm command in ui/. Windows needs cmd.exe: a .cmd file cannot be launched directly."""
    command = ["cmd", "/c", "npm", *arguments] if os.name == "nt" else ["npm", *arguments]
    return subprocess.run(
        command, cwd=UI_DIR, capture_output=True, text=True, timeout=GATE_TIMEOUT_SECONDS, check=False
    )


# ---------------------------------------------------------------------------------------------------------------------
# The live stack (FULL mode)
# ---------------------------------------------------------------------------------------------------------------------


def _install_console_start() -> None:
    """Points LiveStack.start at the real start with console=True, before Level 19's get_live() calls it.

    level_19_checks.get_live() starts the stack without the console flag; the part-u run needs the console routes
    and the stage timing, so the class method is wrapped around the original bound method captured here.
    """
    original = LiveStack.start

    async def console_start(cls: type[LiveStack], run_id: str, *, console: bool = False) -> LiveStack:
        return await original(run_id, console=True)

    setattr(LiveStack, "start", classmethod(console_start))


def _container_database_url() -> str:
    """The run database's URL as a container sees it."""
    return str(_STATE["stack"].container_database_url)


def _console_override(without_model_file: bool = False) -> Path:
    """
    The override that points the console API at this run's database and Redis database.

    without_model_file: puts an empty folder in the place of the one with the payment model's trees. The file itself
        is not touched; only this container does not see it.
    """
    stack = _STATE["stack"]
    path = Path(stack.temp_dir) / "part_u_console.yml"
    bank_config = (Path(stack.temp_dir) / "bank_api.yaml").as_posix()
    empty_folder = ""
    if without_model_file:
        folder = Path(stack.temp_dir) / "no_model"
        folder.mkdir(exist_ok=True)
        empty_folder = f"      - {folder.as_posix()}:/app/runs/full/payment_model_v2/C1:ro\n"
    path.write_text(
        "services:\n  console-api:\n    environment:\n"
        f"      DATABASE_URL: {_container_database_url()}\n"
        f"      REDIS_URL: redis://redis:6379/{REDIS_DATABASE}\n"
        '      DECISION_STAGE_SPANS_ENABLED: "true"\n'
        "    volumes:\n"
        f"      - {bank_config}:/app/config/bank_api.yaml:ro\n" + empty_folder,
        encoding="utf-8",
    )
    return path


async def _wait_for(url: str, attempts: int = 90) -> None:
    """Waits until a loopback URL answers 200."""
    async with httpx.AsyncClient(timeout=5.0) as client:
        for _ in range(attempts):
            try:
                if (await client.get(url)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2)
    raise RuntimeError(f"{url} did not answer 200 within {attempts * 2} seconds")


async def _ensure_console_api(without_model_file: bool = False) -> None:
    """
    Recreates the console API on 8100 against this run's database, whatever it was serving before. It is built first:
    the console has an image of its own, and an older one would not know the newest routes.
    """
    started: list[str] = _STATE.setdefault("started_services", [])
    override = _console_override(without_model_file)
    compose(override, "--profile", "console", "up", "-d", "--build", "--force-recreate", "console-api")
    if "console-api" not in started:
        started.append("console-api")
    await _wait_for(f"{CONSOLE_API}/v1/console/banks")


async def _ensure_testbed_api() -> None:
    """Starts the read-only Testbed API on 8200 when it is not already answering."""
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
    """Starts the real live stack once (console routes on), runs the tiny world, and starts both console APIs."""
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
    return _STATE


async def _stop_started_services() -> None:
    """Stops only the services this run started, then removes the live stack."""
    started = _STATE.get("started_services", [])
    if started and "stack" in _STATE:
        override = _console_override()
        if "console-api" in started:
            if "console-api" in _STATE.get("services_before", set()):
                # It was already running: put it back on the configured database, not this run's.
                compose(None, "--profile", "console", "up", "-d", "--build", "--force-recreate", "console-api")
            else:
                compose(override, "--profile", "console", "stop", "console-api")
        if "testbed-api" in started:
            compose(override, "--profile", "console", "stop", "testbed-api")
    _STATE["started_services"] = []
    await l19.teardown()
    _STATE.pop("stack", None)


async def _db() -> asyncpg.Connection:
    """A connection to the run's own database."""
    return await asyncpg.connect(str(_STATE["stack"].host_database_url))


# ---------------------------------------------------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------------------------------------------------


def _record(check_id: str, status: str, key_number: str, numbers: dict[str, Any], started: datetime) -> None:
    """Remembers one check's measured result."""
    _RECORDS[check_id] = {
        "status": status,
        "key_number": key_number,
        "numbers": numbers,
        "started_at": _iso(started),
        "finished_at": _iso(_utc()),
    }


def _write_evidence() -> None:
    """Writes the committed evidence file from everything the FULL run measured."""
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


# ---------------------------------------------------------------------------------------------------------------------
# Browser runs
# ---------------------------------------------------------------------------------------------------------------------


def _ensure_ui_build() -> None:
    """Builds the console once, so vite preview serves current code."""
    build = _npm(["run", "build"])
    if build.returncode != 0:
        raise ValueError(f"the console build exited {build.returncode}: {_tail(build.stdout + build.stderr)}")


def _run_playwright(label: str, grep: str, env_extra: dict[str, str]) -> dict[str, Any]:
    """Runs one browser check against the real APIs, keeps its JSON summary and hashes its screenshots."""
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
    summary = {
        "label": label,
        "tests": passed + failed + int(stats["skipped"]),
        "passed": passed,
        "failed": failed,
    }
    _STATE.setdefault("playwright", []).append(summary)
    if failed:
        raise ValueError(f"the browser check {label!r} failed {failed} tests")
    return summary


def _hash_screenshots() -> int:
    """Copies every screenshot the browser saved into the part-u folder and hashes it."""
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(PLAYWRIGHT_SCREENSHOT_DIR.glob("*.png")):
        (SCREENSHOT_DIR / path.name).write_bytes(path.read_bytes())
    hashes = _STATE.setdefault("screenshots", {})
    for path in sorted(SCREENSHOT_DIR.glob("*.png")):
        hashes[path.name] = _sha256_file(path)
    return len(hashes)


# ---------------------------------------------------------------------------------------------------------------------
# Check 1: the tiny world through the live path, its overview and its stream
# ---------------------------------------------------------------------------------------------------------------------


async def _full_u1() -> CheckOutcome:
    """The world's decisions in the database equal the overview, and the live stream shows one of them."""
    started = _utc()
    _STATE.setdefault("started_at", started)
    await _live()
    overview = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/overview", {"window_seconds": WINDOW_SECONDS})
    connection = await _db()
    try:
        row = await connection.fetchrow(
            "WITH bounds AS ("
            " SELECT max((request->>'event_time')::timestamptz) AS newest"
            " FROM bank_decision_requests WHERE bank_id = $1)"
            " SELECT count(*) AS total, count(*) FILTER (WHERE d.decision = 'hold') AS held"
            " FROM bank_decision_requests d CROSS JOIN bounds"
            " WHERE d.bank_id = $1 AND bounds.newest IS NOT NULL"
            " AND (d.request->>'event_time')::timestamptz > bounds.newest - ($2::int * interval '1 second')",
            BANK,
            WINDOW_SECONDS,
        )
    finally:
        await connection.close()
    decisions_in_db = int(row["total"])
    held_in_db = int(row["held"])
    if decisions_in_db != int(overview["total"]):
        raise ValueError(
            f"20u-1: the database holds {decisions_in_db} decisions in the window, the overview {overview['total']}"
        )
    if held_in_db != int(overview["hold"]):
        raise ValueError(f"20u-1: the database holds {held_in_db} held decisions, the overview {overview['hold']}")

    streamed_payment: str | None = None
    async with httpx.AsyncClient(base_url=CONSOLE_API, timeout=httpx.Timeout(30.0, read=20.0)) as client:
        async with client.stream("GET", f"/v1/console/{BANK}/stream", headers={"Last-Event-ID": "0"}) as response:
            if response.status_code != 200:
                raise ValueError(f"20u-1: the stream answered {response.status_code}")
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    streamed_payment = str(json.loads(line[6:])["payment_id"])
                    break
    if streamed_payment is None:
        raise ValueError("20u-1: the live stream sent no decision event")
    connection = await _db()
    try:
        exists = await connection.fetchval(
            "SELECT count(*) FROM bank_decision_requests WHERE bank_id = $1 AND payment_id = $2",
            BANK,
            streamed_payment,
        )
    finally:
        await connection.close()
    if exists != 1:
        raise ValueError(f"20u-1: the streamed payment {streamed_payment} is not in the database")

    _ensure_ui_build()
    browser = _run_playwright("live", "live screen shows the run's decisions", {})
    screenshot_count = _hash_screenshots()
    numbers = {
        "decisions_in_db": decisions_in_db,
        "overview_total": int(overview["total"]),
        "held_in_db": held_in_db,
        "overview_hold": int(overview["hold"]),
        "window_seconds": WINDOW_SECONDS,
        "stream_event_payment_id": streamed_payment,
        "browser_tests": browser["tests"],
        "browser_passed": browser["passed"],
        "screenshots": screenshot_count,
    }
    key = (
        f"{decisions_in_db} decisions in the window ({held_in_db} held) equal the overview; "
        f"stream event {streamed_payment}"
    )
    _record("20u-1", PASS, key, numbers, started)
    return CheckOutcome(key, numbers)


# ---------------------------------------------------------------------------------------------------------------------
# Check 2: the decisions and the model page
# ---------------------------------------------------------------------------------------------------------------------


async def _full_u2() -> CheckOutcome:
    """The overview's plotted and not-recorded counts, the stored model page, and explanations that reproduce scores."""
    started = _utc()
    await _live()
    overview = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/overview", {"window_seconds": WINDOW_SECONDS})
    plotted = int(overview["recorded"])
    not_recorded = int(overview["not_recorded"])
    total = int(overview["total"])
    if plotted + not_recorded != total:
        raise ValueError(f"20u-2: {plotted} plotted + {not_recorded} not recorded is not the overview total {total}")

    model_page = await _get_json(CONSOLE_API, "/v1/console/model")
    compared = 0
    for key in ("comparison", "calibration", "hidden_depth", "reason_codes"):
        stored = json.loads(
            (REPO_ROOT / "reports" / "level_18" / "console" / f"{key}.json").read_text(encoding="utf-8")
        )
        if model_page[key] != stored:
            raise ValueError(f"20u-2: the model page's {key} differs from reports/level_18/console/{key}.json")
        compared += 1
    for key, name in (("payment", "mule_payment_xgb.json"), ("account", "mule_account_xgb.json")):
        stored = json.loads((REPO_ROOT / "reports" / "level_18" / "model_cards" / name).read_text(encoding="utf-8"))
        if model_page["model_cards"][key] != stored:
            raise ValueError(
                f"20u-2: the model page's {key} model card differs from reports/level_18/model_cards/{name}"
            )
        compared += 1

    decisions = (await _get_json(CONSOLE_API, f"/v1/console/{BANK}/decisions", {"limit": 200}))["decisions"]
    model_ids = [
        item["payment_id"]
        for item in decisions
        if item.get("decision_path") == "model" and item.get("score_calibrated") is not None
    ]
    if not model_ids:
        raise ValueError("20u-2: the run stored no model decision to explain")
    score_raw_rows: list[dict[str, Any]] = []
    for payment_id in model_ids[:3]:
        detail = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/decisions/{payment_id}")
        api_score_raw = detail.get("score_raw")
        if isinstance(api_score_raw, bool) or not isinstance(api_score_raw, (int, float)):
            raise ValueError(
                f"20u-2: the API returned no numeric score_raw for model decision {payment_id}: {api_score_raw!r}"
            )
        score_raw_rows.append(
            {
                "payment_id": payment_id,
                "api_score_raw": float(api_score_raw),
                "expected_text": f"raw score {float(api_score_raw):.4f}",
            }
        )
    observed_path = PLAYWRIGHT_REPORT_DIR / "score-raw-observed.json"
    browser = _run_playwright(
        "score-raw",
        "x-ray shows each model decision's stored raw score",
        {
            "SHOWCASE_SCORE_RAW_CASES": orjson.dumps(
                [
                    {"payment_id": row["payment_id"], "expected_text": row["expected_text"]}
                    for row in score_raw_rows
                ]
            ).decode("utf-8"),
            "SHOWCASE_SCORE_RAW_OBSERVED": str(observed_path),
        },
    )
    observed = orjson.loads(observed_path.read_bytes())
    if [row["payment_id"] for row in observed] != [row["payment_id"] for row in score_raw_rows]:
        raise ValueError("20u-2: the browser did not check every named model decision")
    for row, seen in zip(score_raw_rows, observed, strict=True):
        if seen["screen_text"] != row["expected_text"]:
            raise ValueError(
                f"20u-2: {row['payment_id']} shows {seen['screen_text']!r}, the API score formats to "
                f"{row['expected_text']!r}"
            )
        row["screen_text"] = seen["screen_text"]
    explanations: list[dict[str, Any]] = []
    for payment_id in model_ids[:3]:
        explained = await _post_json(CONSOLE_API, f"/v1/console/{BANK}/decisions/{payment_id}/explain", {})
        if not explained.get("available"):
            raise ValueError(f"20u-2: the explanation for {payment_id} is unavailable: {explained.get('reason')}")
        bias = float(explained["bias"])
        contribution_sum = float(sum(item["contribution"] for item in explained["contributions"]))
        recomputed = _sigmoid(bias + contribution_sum)
        stored_score = float(explained["stored"])
        difference = abs(recomputed - stored_score)
        if difference > EXPLAIN_TOLERANCE:
            raise ValueError(
                f"20u-2: {payment_id} recomputes to {recomputed}, the stored score is {stored_score} "
                f"(difference {difference:.3e})"
            )
        explanations.append(
            {
                "payment_id": payment_id,
                "bias": bias,
                "contribution_sum": contribution_sum,
                "recomputed": recomputed,
                "stored": stored_score,
                "abs_diff": difference,
            }
        )

    altered_id = explanations[0]["payment_id"]
    detail = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/decisions/{altered_id}")
    switches = [str(switch["feature"]) for switch in (detail.get("switches") or [])]
    connection = await _db()
    try:
        feature_row = await connection.fetchrow(
            "SELECT feature_values FROM feature_log WHERE bank_id = $1 AND payment_id = $2 LIMIT 1",
            BANK,
            altered_id,
        )
        if feature_row is None:
            raise ValueError(f"20u-2: {altered_id} has no logged feature row to alter")
        original_text = str(feature_row["feature_values"])
        from features.feature_log import canonical_feature_names

        names = list(canonical_feature_names())
        base = list(orjson.loads(original_text))
        if len(names) != len(base):
            raise ValueError(f"20u-2: the feature row has {len(base)} values for {len(names)} names")
        candidates = [
            (feature, names.index(feature))
            for feature in switches
            if feature in names
            and (
                isinstance(base[names.index(feature)], bool)
                or isinstance(base[names.index(feature)], (int, float))
            )
        ]
        if not candidates:
            raise ValueError("20u-2: the decision has no editable model feature with a plain value")
        name = ""
        response: dict[str, Any] | None = None
        for feature, index in candidates:
            altered = list(base)
            current = altered[index]
            altered[index] = (not current) if isinstance(current, bool) else float(current) + 1.0
            await connection.execute(
                "UPDATE feature_log SET feature_values = $1::jsonb WHERE bank_id = $2 AND payment_id = $3",
                orjson.dumps(altered).decode("utf-8"),
                BANK,
                altered_id,
            )
            try:
                candidate = await _post_json(
                    CONSOLE_API, f"/v1/console/{BANK}/decisions/{altered_id}/explain", {}
                )
            finally:
                await connection.execute(
                    "UPDATE feature_log SET feature_values = $1::jsonb WHERE bank_id = $2 AND payment_id = $3",
                    original_text,
                    BANK,
                    altered_id,
                )
            if candidate.get("available") is False:
                name, response = feature, candidate
                break
    finally:
        await connection.close()
    if response is None:
        raise ValueError(f"20u-2: every altered model feature still reproduced {altered_id}")
    if "reproduce" not in str(response.get("reason", "")):
        raise ValueError(f"20u-2: the altered row was refused for another reason: {response.get('reason')}")

    numbers = {
        "overview_total": total,
        "chart_plotted": plotted,
        "chart_not_recorded": not_recorded,
        "model_page_files_equal": compared,
        "score_raw": score_raw_rows,
        "score_raw_browser_tests": browser["tests"],
        "score_raw_browser_passed": browser["passed"],
        "explanations": explanations,
        "altered_payment_id": altered_id,
        "altered_feature": name,
        "altered_available": False,
        "tolerance": EXPLAIN_TOLERANCE,
    }
    key = (
        f"{plotted} plotted + {not_recorded} not recorded = {total}; {len(score_raw_rows)} raw scores matched the "
        f"screen; {len(explanations)} explanations within {EXPLAIN_TOLERANCE:g}; altered row unavailable"
    )
    _record("20u-2", PASS, key, numbers, started)
    return CheckOutcome(key, numbers)


# ---------------------------------------------------------------------------------------------------------------------
# Check 3: a what-if flip with unchanged table counts
# ---------------------------------------------------------------------------------------------------------------------


async def _table_counts() -> dict[str, int]:
    """The row counts of the four tables a what-if must not touch."""
    connection = await _db()
    try:
        counts = {}
        for table in ("bank_decision_requests", "feature_log", "transactions", "outbox"):
            counts[table] = int(await connection.fetchval(f"SELECT count(*) FROM {table}"))
    finally:
        await connection.close()
    return counts


async def _logged_feature_values(payment_id: str) -> dict[str, Any] | None:
    """The stored feature values of one decision, or None when it has no logged feature row."""
    connection = await _db()
    try:
        raw = await connection.fetchval(
            "SELECT feature_values FROM feature_log WHERE bank_id = $1 AND payment_id = $2 LIMIT 1",
            BANK,
            payment_id,
        )
    finally:
        await connection.close()
    if raw is None:
        return None
    from features.feature_log import canonical_feature_names

    loaded = orjson.loads(raw) if isinstance(raw, (str, bytes)) else raw
    if isinstance(loaded, list):
        return dict(zip(canonical_feature_names(), loaded, strict=True))
    return dict(loaded)


async def _full_u3() -> CheckOutcome:
    """One what-if changes the answer, and four table counts are identical before and after."""
    started = _utc()
    await _live()
    before = await _table_counts()
    decisions = (await _get_json(CONSOLE_API, f"/v1/console/{BANK}/decisions", {"limit": 100}))["decisions"]
    flip: dict[str, Any] | None = None
    attempts = 0
    for item in decisions[:25]:
        payment_id = item["payment_id"]
        detail = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/decisions/{payment_id}")
        switches = detail.get("switches") or []
        if not switches:
            continue
        values = await _logged_feature_values(payment_id)
        if values is None:
            continue
        for switch in switches:
            feature = str(switch["feature"])
            if feature not in values:
                continue
            current = values[feature]
            changed: bool | float
            if isinstance(current, bool):
                changed = not current
            elif isinstance(current, (int, float)):
                changed = 0.0 if float(current) != 0.0 else 1.0
            else:
                continue
            try:
                replayed = await _post_json(
                    CONSOLE_API,
                    f"/v1/console/{BANK}/decisions/{payment_id}/what-if",
                    {"changes": {feature: changed}},
                )
            except ValueError as error:
                if "429" in str(error):
                    break
                continue
            attempts += 1
            logged = replayed["logged"]["decision"]
            after = replayed["replayed"]["decision"]
            if logged != after:
                flip = {
                    "payment_id": payment_id,
                    "switch": feature,
                    "from": current,
                    "to": changed,
                    "logged": logged,
                    "replayed": after,
                }
                break
        if flip is not None:
            break
    if flip is None:
        raise ValueError(f"20u-3: no what-if flipped a decision in {attempts} attempts")
    after_counts = await _table_counts()
    if after_counts != before:
        raise ValueError(f"20u-3: the what-if changed table counts from {before} to {after_counts}")

    numbers = {
        **flip,
        "attempts": attempts,
        "counts_before": before,
        "counts_after": after_counts,
        "table_count_pairs": {table: [before[table], after_counts[table]] for table in before},
    }
    key = (
        f"{flip['payment_id']} {flip['logged']} -> {flip['replayed']} when {flip['switch']} changes; "
        f"counts unchanged ({before['bank_decision_requests']} decisions, {before['feature_log']} features, "
        f"{before['transactions']} transactions, {before['outbox']} outbox)"
    )
    _record("20u-3", PASS, key, numbers, started)
    return CheckOutcome(key, numbers)


# ---------------------------------------------------------------------------------------------------------------------
# Check 4: an empty account and a long history
# ---------------------------------------------------------------------------------------------------------------------


async def _post_long_history(count: int) -> tuple[str, int]:
    """Sends `count` real decisions from one bank_0 account through the live API and returns (account, posted)."""
    connection = await _db()
    try:
        row = await connection.fetchrow(
            "SELECT request FROM bank_decision_requests WHERE bank_id = $1 AND decision_path = 'model' "
            "ORDER BY payment_id LIMIT 1",
            BANK,
        )
    finally:
        await connection.close()
    if row is None:
        raise ValueError("20u-4: the run stored no model-based decision to copy")
    template = orjson.loads(row["request"])
    account = str(template["sender_account_id"])
    event_time = datetime.fromisoformat(str(template["event_time"]))
    client = _STATE["stack"].clients[BANK]
    posted = 0

    async def post_one(index: int) -> bool:
        body = dict(template)
        body["payment_id"] = f"{_STATE['run_id']}-long-{index:05d}"
        body["event_time"] = (event_time + timedelta(seconds=index)).isoformat()
        await client.post("/v1/decisions", orjson.dumps(body), f"showcase-u4-{index:05d}")
        return True

    for start in range(0, count, 10):
        batch = [post_one(index) for index in range(start, min(start + 10, count))]
        results = await asyncio.gather(*batch)
        posted += sum(1 for result in results if result)
    return account, posted


async def _full_u4() -> CheckOutcome:
    """A 1000+ point account history renders without horizontal overflow, and an unknown account is a 404."""
    started = _utc()
    await _live()
    account, posted = await _post_long_history(LONG_HISTORY_DECISIONS)
    if posted != LONG_HISTORY_DECISIONS:
        raise ValueError(f"20u-4: {posted} of {LONG_HISTORY_DECISIONS} decisions were accepted")
    page = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/accounts/{account}")
    points = len(page["sent"]) + len(page["received"])
    if len(page["sent"]) < 1000:
        raise ValueError(f"20u-4: the account page shows {len(page['sent'])} sent points, fewer than 1000")
    try:
        await _get_json(CONSOLE_API, f"/v1/console/{BANK}/accounts/acc_showcase_no_history")
    except ValueError as error:
        if "404" not in str(error):
            raise
        unknown_status = 404
    else:
        raise ValueError("20u-4: an account with no history answered 200")
    browser = _run_playwright(
        "account", "account with a long history has no horizontal overflow", {"SHOWCASE_ACCOUNT_ID": account}
    )
    screenshots = _hash_screenshots()
    numbers = {
        "account_id": account,
        "posted_decisions": posted,
        "sent_points": len(page["sent"]),
        "received_points": len(page["received"]),
        "points": points,
        "sent_truncated": bool(page["sent_truncated"]),
        "unknown_account_status": unknown_status,
        "overflow_px": 0,
        "browser_tests": browser["tests"],
        "browser_passed": browser["passed"],
        "screenshots": screenshots,
    }
    key = f"{len(page['sent'])} sent points for {account} (>= 1000), overflow 0 px, unknown account {unknown_status}"
    _record("20u-4", PASS, key, numbers, started)
    return CheckOutcome(key, numbers)


# ---------------------------------------------------------------------------------------------------------------------
# Check 5: a cross-bank account refused, and the unavailable screen when the console API stops
# ---------------------------------------------------------------------------------------------------------------------


async def _full_u5() -> CheckOutcome:
    """Bank 0 asking for bank 1's account gets 404, and the console shows unavailable while the API is stopped."""
    started = _utc()
    await _live()
    connection = await _db()
    try:
        other_account = await connection.fetchval(
            "SELECT account_id FROM transactions WHERE bank_id = $1 ORDER BY account_id LIMIT 1", OTHER_BANK
        )
    finally:
        await connection.close()
    if other_account is None:
        raise ValueError("20u-5: the run stored no bank_1 transaction to ask bank_0 about")
    try:
        await _get_json(CONSOLE_API, f"/v1/console/{BANK}/accounts/{other_account}")
    except ValueError as error:
        if "404" not in str(error):
            raise
        cross_status = 404
    else:
        raise ValueError(f"20u-5: bank_0 answered 200 for bank_1's account {other_account}")

    compose(_console_override(), "--profile", "console", "stop", "console-api")
    api_down_text = ""
    try:
        await _get_json(CONSOLE_API, f"/v1/console/{BANK}/overview", {"window_seconds": WINDOW_SECONDS})
    except (ValueError, httpx.HTTPError) as error:
        api_down_text = type(error).__name__
    else:
        raise ValueError("20u-5: the console API still answered after it was stopped")
    try:
        browser = _run_playwright("unavailable", "console shows unavailable while the API is stopped", {})
    finally:
        compose(_console_override(), "--profile", "console", "start", "console-api")
        await _wait_for(f"{CONSOLE_API}/v1/console/banks")
    recovered = await _get_json(CONSOLE_API, f"/v1/console/{BANK}/overview", {"window_seconds": WINDOW_SECONDS})
    screenshots = _hash_screenshots()
    numbers = {
        "other_bank_account": str(other_account),
        "cross_bank_status": cross_status,
        "api_down_observed": api_down_text,
        "api_restarted_total": int(recovered["total"]),
        "browser_tests": browser["tests"],
        "browser_passed": browser["passed"],
        "screenshots": screenshots,
    }
    key = (
        f"bank_0 -> bank_1 account {other_account}: {cross_status}; API stopped ({api_down_text}); "
        f"unavailable screen shown; API back with {recovered['total']} decisions"
    )
    _record("20u-5", PASS, key, numbers, started)
    return CheckOutcome(key, numbers)


# ---------------------------------------------------------------------------------------------------------------------
# Check 6: the proof tab against every result.json
# ---------------------------------------------------------------------------------------------------------------------


def _stored_status(level: int) -> str:
    """One level's stored overall status, or not_run_yet when it has no report."""
    from showcase.summary import level_folder_name

    path = REPO_ROOT / "reports" / "showcase" / level_folder_name(level) / "result.json"
    if not path.is_file():
        return "not_run_yet"
    return str(json.loads(path.read_text(encoding="utf-8"))["stable"]["overall_status"])


async def _full_u6() -> CheckOutcome:
    """Every level's Proof status equals its result.json status."""
    started = _utc()
    await _live()
    answer = await _get_json(TESTBED_API, "/testbed/showcase")
    proof = [(int(row["level"]), str(row["status"])) for row in answer["levels"]]
    if not proof:
        raise ValueError("20u-6: the Testbed API listed no level")
    stored = [(level, _stored_status(level)) for level, _status in proof]
    mismatches = [
        {"level": level, "proof": proof_status, "result_json": stored_status}
        for (level, proof_status), (_same, stored_status) in zip(proof, stored, strict=True)
        if proof_status != stored_status
    ]
    if mismatches:
        raise ValueError(f"20u-6: the proof tab and result.json disagree: {mismatches}")
    browser = _run_playwright("proof", "proof tab lists every built level", {})
    screenshots = _hash_screenshots()
    numbers = {
        "proof_levels": proof,
        "result_json_levels": stored,
        "matching_levels": len(proof),
        "browser_tests": browser["tests"],
        "browser_passed": browser["passed"],
        "screenshots": screenshots,
    }
    key = f"{len(proof)} levels listed; {len(proof)} Proof statuses equal result.json"
    _record("20u-6", PASS, key, numbers, started)
    return CheckOutcome(key, numbers)


# ---------------------------------------------------------------------------------------------------------------------
# Check 7: the seven gates (both modes)
# ---------------------------------------------------------------------------------------------------------------------


def _gate_commands() -> list[tuple[str, Path, list[str]]]:
    """The seven gates: name, working directory and the exact command."""
    npm = ["cmd", "/c", "npm"] if os.name == "nt" else ["npm"]
    python = [sys.executable, "-m"]
    return [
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


def _ensure_ui_dependencies() -> bool:
    """Installs the console's pinned dependencies when node_modules is absent (CI's showcase job has none)."""
    if (UI_DIR / "node_modules").is_dir():
        return False
    command = ["cmd", "/c", "npm", "ci"] if os.name == "nt" else ["npm", "ci"]
    done = subprocess.run(
        command, cwd=UI_DIR, capture_output=True, text=True, timeout=GATE_TIMEOUT_SECONDS, check=False
    )
    if done.returncode != 0:
        raise ValueError(f"20u-7: npm ci exited {done.returncode}: {_tail(done.stdout + done.stderr)}")
    return True


def _run_gates() -> tuple[list[dict[str, Any]], bool]:
    """Runs every gate, records its command and exit code, and fails on the first non-zero exit."""
    installed = _ensure_ui_dependencies()
    results: list[dict[str, Any]] = []
    for name, directory, command in _gate_commands():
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
            raise ValueError(f"20u-7: the {name} gate exited {done.returncode}: {_tail(done.stdout + done.stderr)}")
    return results, installed


async def _full_u7() -> CheckOutcome:
    """Runs all seven gates and records every exit code, then writes the evidence file."""
    started = _utc()
    results, installed = _run_gates()
    if _quick():
        numbers = {"gates": results, "gate_count": len(results), "ui_dependencies_installed": installed}
        key = f"{len(results)} gates exited 0 (quick); the laptop evidence was verified"
        _record("20u-7", PASS, key, numbers, started)
        return CheckOutcome(key, numbers)
    total = (_utc() - _STATE["started_at"]).total_seconds()
    if total < FULL_RUN_MIN_SECONDS:
        raise ValueError(f"20u-7: the whole full run took {total:.1f} s, under {FULL_RUN_MIN_SECONDS:g} s")
    screenshots = _hash_screenshots()
    if screenshots == 0:
        raise ValueError("20u-7: no screenshot was saved, so the browser checks are not evidenced")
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
    _record("20u-7", PASS, key, numbers, started)
    _write_evidence()
    return CheckOutcome(key, numbers)


# ---------------------------------------------------------------------------------------------------------------------
# Check 8 (Console round 4), which runs before the gates: one decision seen from inside the model
# ---------------------------------------------------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    """Ends check 8 with this message when the condition does not hold."""
    if not condition:
        raise ValueError(f"20u-8: {message}")


async def _look_inside(payment_id: str, change: dict[str, Any] | None = None) -> Any:
    """Asks the console API for the votes behind one decision."""
    return await _post_json(
        CONSOLE_API, f"/v1/console/{BANK}/decisions/{payment_id}/inside-model", {"change": change}
    )


def _see_inside(payment_id: str, label: str) -> dict[str, Any]:
    """Opens the page of one decision in the browser and returns what it showed."""
    observed = PLAYWRIGHT_REPORT_DIR / f"inside-{label}.json"
    observed.parent.mkdir(parents=True, exist_ok=True)
    observed.unlink(missing_ok=True)
    _run_playwright(
        f"inside-model-{label}", "inside the model",
        {"SHOWCASE_INSIDE_PAYMENT": payment_id, "SHOWCASE_INSIDE_OBSERVED": str(observed),
         "SHOWCASE_INSIDE_LABEL": label},
    )
    seen: dict[str, Any] = orjson.loads(observed.read_bytes())
    return seen


async def _full_u8() -> CheckOutcome:
    """
    The votes of real model decisions add up to their stored scores; a changed fact makes the trees vote again and
    writes nothing; without the model's file the page says so and shows no vote.
    """
    started = _utc()
    await _live()
    # A new container, because the checks before this one may have used up the replays allowed per minute.
    await _ensure_console_api()
    listed = (await _get_json(CONSOLE_API, f"/v1/console/{BANK}/decisions", {"limit": 100}))["decisions"]
    payments = [item["payment_id"] for item in listed if item["decision_path"] == "model"][:3]
    _require(len(payments) > 0, "the run stored no decision made by the model")
    card = orjson.loads((REPO_ROOT / "reports/level_18/model_cards/mule_payment_xgb.json").read_bytes())
    frozen = card["data"]["frozen_model"]

    before = await _table_counts()
    differences, answers = [], {}
    for payment_id in payments:
        answer = answers[payment_id] = await _look_inside(payment_id)
        _require(answer["available"], f"{payment_id}: {answer['reason']}")
        _require(answer["tree_count"] == len(answer["logged"]["trees"]) == frozen["rounds"], "a tree is missing")
        _require(answer["fact_count"] == frozen["feature_count"], f"the model reads {answer['fact_count']} facts")
        # Added up here once more, from the votes the page shows.
        total = answer["start"] + sum(tree["vote"] for tree in answer["logged"]["trees"])
        differences.append(abs(_sigmoid(total) - answer["stored_score"]))
    _require(max(differences) <= EXPLAIN_TOLERANCE, f"the votes miss a stored score by {max(differences)}")

    # The receiver's risk moves most votes. The other end of its range is certain to be a different value.
    first = answers[payments[0]]
    risk = next(fact["value"] for fact in first["facts"] if fact["name"] == "payee_risk")
    other_risk = 0.0 if (risk or 0.0) > 0.5 else 1.0
    changed = (await _look_inside(payments[0], {"fact": "payee_risk", "value": other_risk}))["changed"]
    _require(len(changed["moved_trees"]) > 0, "no tree voted differently with another receiver risk")
    seen = _see_inside(payments[0], "votes")
    after = await _table_counts()
    _require(after == before, f"looking inside changed the tables from {before} to {after}")
    _require(seen["bars"] == frozen["rounds"], f"the page draws {seen['bars']} votes")
    _require(abs(seen["voteSum"] + first["start"] - first["logged"]["margin"]) < 1e-6, "the drawn votes differ")

    await _ensure_console_api(without_model_file=True)
    try:
        refused = await _look_inside(payments[0])
        empty = _see_inside(payments[0], "no-file")
    finally:
        await _ensure_console_api()
    _require(not refused["available"] and refused.get("logged") is None, "votes were given without the model's file")
    _require(empty["bars"] == 0 and refused["reason"] in empty["text"], f"the page says {empty['text']}")

    numbers = {
        "decisions": len(payments), "trees": frozen["rounds"], "facts": frozen["feature_count"],
        "largest_difference": max(differences), "score_before": first["logged"]["score"],
        "score_with_change": changed["score"], "moved_trees": len(changed["moved_trees"]),
        "counts_before": before, "counts_after": after, "bars_on_screen": seen["bars"],
        "bars_without_file": empty["bars"], "reason_without_file": refused["reason"],
    }
    key = (
        f"{frozen['rounds']} votes add up to {len(payments)} stored scores within {max(differences):.1e}; another "
        f"receiver risk moved {len(changed['moved_trees'])} votes and wrote 0 rows; without the file: 0 votes"
    )
    _record("20u-8", PASS, key, numbers, started)
    return CheckOutcome(key, numbers)


def _verify_u8(document: dict[str, Any]) -> CheckOutcome:
    entry = _entry(document, "20u-8")
    numbers = entry["numbers"]
    if float(numbers["largest_difference"]) > EXPLAIN_TOLERANCE:
        raise ValueError("20u-8 evidence: the votes did not add up to a stored score")
    if int(numbers["bars_on_screen"]) != int(numbers["trees"]):
        raise ValueError("20u-8 evidence: the page did not draw every tree's vote")
    if int(numbers["moved_trees"]) < 1 or numbers["counts_before"] != numbers["counts_after"]:
        raise ValueError("20u-8 evidence: the changed fact moved no vote, or it wrote something")
    if int(numbers["bars_without_file"]) != 0 or not numbers["reason_without_file"]:
        raise ValueError("20u-8 evidence: votes were shown without the model's file")
    return CheckOutcome(f"evidence ({document['commit'][:12]}): {entry['key_number']}", numbers)


async def _guarded(check_id: str, run: Any) -> CheckOutcome:
    """Runs one full check and records a FAIL with its exact error before the framework reports it."""
    started = _utc()
    try:
        return await run()
    except Exception as error:
        _record(check_id, "FAIL", f"{type(error).__name__}: {error}"[:180], {}, started)
        raise


async def check_u_7(workspace: Any) -> CheckOutcome:
    """The seven gates run for real in both modes."""
    return await _guarded("20u-7", _full_u7)


# ---------------------------------------------------------------------------------------------------------------------
# QUICK mode: re-check the laptop evidence
# ---------------------------------------------------------------------------------------------------------------------


def _evidence() -> dict[str, Any]:
    """Reads the committed evidence file, or says exactly what is missing."""
    if not EVIDENCE_PATH.is_file():
        raise ValueError(f"{EVIDENCE_PATH} does not exist; run the FULL showcase on the laptop and commit it")
    return orjson.loads(EVIDENCE_PATH.read_bytes())


def _entry(document: dict[str, Any], check_id: str) -> dict[str, Any]:
    """One check's stored entry, which must exist and be PASS."""
    entry = document["checks"].get(check_id)
    if entry is None:
        raise ValueError(f"{EVIDENCE_PATH} has no record of check {check_id}")
    if entry.get("status") != PASS:
        raise ValueError(f"the laptop evidence records {check_id} as {entry.get('status')}")
    if not any(character.isdigit() for character in str(entry.get("key_number", ""))):
        raise ValueError(f"the laptop evidence's {check_id} key number carries no measured number")
    return entry


def _check_inputs(document: dict[str, Any]) -> None:
    """Every covered file must still have the sha256 the laptop recorded."""
    changed = [name for name, digest in document["inputs_sha256"].items() if _sha256_file(REPO_ROOT / name) != digest]
    if changed:
        raise ValueError(f"covered files changed since the laptop run recorded them: {changed}")


def _verify_u1(document: dict[str, Any]) -> CheckOutcome:
    entry = _entry(document, "20u-1")
    numbers = entry["numbers"]
    if numbers["decisions_in_db"] != numbers["overview_total"]:
        raise ValueError("20u-1 evidence: the database count does not equal the overview total")
    if numbers["held_in_db"] != numbers["overview_hold"]:
        raise ValueError("20u-1 evidence: the held count does not equal the overview hold count")
    return CheckOutcome(f"evidence ({document['commit'][:12]}): {entry['key_number']}", numbers)


def _verify_u2(document: dict[str, Any]) -> CheckOutcome:
    entry = _entry(document, "20u-2")
    numbers = entry["numbers"]
    if numbers["chart_plotted"] + numbers["chart_not_recorded"] != numbers["overview_total"]:
        raise ValueError("20u-2 evidence: plotted + not recorded is not the overview total")
    if numbers["model_page_files_equal"] != 6:
        raise ValueError("20u-2 evidence: the model page did not compare all six stored files")
    raw_rows = numbers["score_raw"]
    if not raw_rows:
        raise ValueError("20u-2 evidence: no model decision's score_raw was recorded")
    for row in raw_rows:
        value = row["api_score_raw"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"20u-2 evidence: {row['payment_id']} has no numeric API score_raw")
        if row["screen_text"] != f"raw score {float(value):.4f}":
            raise ValueError(
                f"20u-2 evidence: {row['payment_id']} shows {row['screen_text']!r}, the stored score formats "
                f"differently"
            )
    for row in numbers["explanations"]:
        recomputed = _sigmoid(float(row["bias"]) + float(row["contribution_sum"]))
        if abs(recomputed - float(row["recomputed"])) > 1e-12:
            raise ValueError(f"20u-2 evidence: {row['payment_id']} does not recompute from its bias and contributions")
        if abs(float(row["recomputed"]) - float(row["stored"])) > EXPLAIN_TOLERANCE:
            raise ValueError(f"20u-2 evidence: {row['payment_id']} is outside the tolerance")
    if numbers["altered_available"] is not False:
        raise ValueError("20u-2 evidence: the altered row was not refused")
    return CheckOutcome(f"evidence ({document['commit'][:12]}): {entry['key_number']}", numbers)


def _verify_u3(document: dict[str, Any]) -> CheckOutcome:
    entry = _entry(document, "20u-3")
    numbers = entry["numbers"]
    if numbers["logged"] == numbers["replayed"]:
        raise ValueError("20u-3 evidence: the logged and replayed answers are equal, so nothing flipped")
    if numbers["counts_before"] != numbers["counts_after"]:
        raise ValueError("20u-3 evidence: the table counts changed")
    if len(numbers["table_count_pairs"]) != 4:
        raise ValueError("20u-3 evidence: fewer than four table counts were recorded")
    return CheckOutcome(f"evidence ({document['commit'][:12]}): {entry['key_number']}", numbers)


def _verify_u4(document: dict[str, Any]) -> CheckOutcome:
    entry = _entry(document, "20u-4")
    numbers = entry["numbers"]
    if int(numbers["sent_points"]) < 1000:
        raise ValueError("20u-4 evidence: the account has fewer than 1000 points")
    if int(numbers["overflow_px"]) != 0:
        raise ValueError("20u-4 evidence: the account page recorded a horizontal overflow")
    if int(numbers["unknown_account_status"]) != 404:
        raise ValueError("20u-4 evidence: the unknown account was not refused with 404")
    return CheckOutcome(f"evidence ({document['commit'][:12]}): {entry['key_number']}", numbers)


def _verify_u5(document: dict[str, Any]) -> CheckOutcome:
    entry = _entry(document, "20u-5")
    numbers = entry["numbers"]
    if int(numbers["cross_bank_status"]) != 404:
        raise ValueError("20u-5 evidence: the cross-bank account was not refused with 404")
    if not numbers["api_down_observed"]:
        raise ValueError("20u-5 evidence: stopping the console API was not observed")
    return CheckOutcome(f"evidence ({document['commit'][:12]}): {entry['key_number']}", numbers)


def _verify_u6(document: dict[str, Any]) -> CheckOutcome:
    entry = _entry(document, "20u-6")
    numbers = entry["numbers"]
    proof = [tuple(row) for row in numbers["proof_levels"]]
    stored = [tuple(row) for row in numbers["result_json_levels"]]
    if proof != stored:
        raise ValueError("20u-6 evidence: the proof tab and result.json lists differ")
    if int(numbers["matching_levels"]) != len(proof):
        raise ValueError("20u-6 evidence: the matching count is not every listed level")
    return CheckOutcome(f"evidence ({document['commit'][:12]}): {entry['key_number']}", numbers)


def _verify(check_id: str, verifier: Any) -> CheckOutcome:
    """Loads the evidence and runs one quick verifier."""
    document = _evidence()
    _entry(document, check_id)
    _check_inputs(document)
    return verifier(document)


async def check_u_1(workspace: Any) -> CheckOutcome:
    """FULL: the live world's overview and stream; QUICK: the laptop evidence."""
    return _verify("20u-1", _verify_u1) if _quick() else await _guarded("20u-1", _full_u1)


async def check_u_2(workspace: Any) -> CheckOutcome:
    """FULL: the model page and explanations; QUICK: the laptop evidence."""
    return _verify("20u-2", _verify_u2) if _quick() else await _guarded("20u-2", _full_u2)


async def check_u_3(workspace: Any) -> CheckOutcome:
    """FULL: a what-if flip with unchanged counts; QUICK: the laptop evidence."""
    return _verify("20u-3", _verify_u3) if _quick() else await _guarded("20u-3", _full_u3)


async def check_u_4(workspace: Any) -> CheckOutcome:
    """FULL: the long account history and overflow; QUICK: the laptop evidence."""
    return _verify("20u-4", _verify_u4) if _quick() else await _guarded("20u-4", _full_u4)


async def check_u_5(workspace: Any) -> CheckOutcome:
    """FULL: the cross-bank 404 and the stopped API; QUICK: the laptop evidence."""
    return _verify("20u-5", _verify_u5) if _quick() else await _guarded("20u-5", _full_u5)


async def check_u_8(workspace: Any) -> CheckOutcome:
    """FULL: the votes inside the model, a changed fact, a missing model file; QUICK: the laptop evidence."""
    return _verify("20u-8", _verify_u8) if _quick() else await _guarded("20u-8", _full_u8)


async def check_u_6(workspace: Any) -> CheckOutcome:
    """FULL: the proof tab against every result.json; QUICK: the laptop evidence."""
    return _verify("20u-6", _verify_u6) if _quick() else await _guarded("20u-6", _full_u6)


# ---------------------------------------------------------------------------------------------------------------------
# The console demo's entry points
# ---------------------------------------------------------------------------------------------------------------------


async def start_console_stack() -> dict[str, Any]:
    """Starts the live stack with the console routes and both console APIs, and returns the run state."""
    return await _live()


async def console_overview() -> dict[str, Any]:
    """The console overview of the run's bank, in the widest allowed window."""
    return await _get_json(CONSOLE_API, f"/v1/console/{BANK}/overview", {"window_seconds": WINDOW_SECONDS})


async def stop_console_stack() -> None:
    """Stops the services this run started and removes the live stack."""
    await _stop_started_services()
