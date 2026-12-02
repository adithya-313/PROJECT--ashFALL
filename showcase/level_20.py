# File: showcase/level_20.py
# Purpose: Level 20 showcase: the e-commerce path is retired. Four checks prove the legacy scoring endpoint, its
#          e-commerce generator and models/dnn are gone, that the moved TransactionRequest kept its contract, that the
#          old paths are refused, and that every earlier level's result came from the same show-all run.
"""
WHAT: Level 20 retires the e-commerce path: the /score stub, the script that generated e-commerce transactions for it,
and the unused models/dnn folder. This showcase proves the retirement is complete and did not quietly break anything.

WHY: A retired path is only really gone when three things hold: the public API no longer describes it, nothing in the
tree still needs it, and asking for it fails loudly instead of half working. The fourth check adds the reason the whole
level can be trusted: it only passes when the reports of Levels 7 to 19 were written after this show-all run started.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from showcase.framework import CheckDefinition, CheckOutcome

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports" / "showcase"
# run_all sets this before the first level runs, so a report can prove it belongs to that command.
STARTED_AT_VARIABLE = "ASHFALL_SHOWALL_STARTED_AT"
LEGACY_ROUTE = "/score"
REPLACEMENT_ROUTE = "/v1/decisions"
# These four paths made up the e-commerce path. models/dnn held only a .gitkeep and is gone with it.
RETIRED_PATHS = [
    "api/routers/scoring.py",
    "scripts/ecommerce_store.py",
    "data/schemas/ecommerce_transactions.py",
    "models/dnn",
]
RETIRED_MODULES = ["api.routers.scoring", "data.schemas.ecommerce_transactions"]
# The five frozen API-boundary payment fields plus the optional retry key, exactly as the model was moved.
TRANSACTION_FIELDS = {
    "amount", "account_id", "merchant_id", "device_fingerprint", "geo_coordinates", "idempotency_key",
}
EARLIER_LEVELS = list(range(7, 20))

LEVEL_NUMBER = 20
LEVEL_TITLE = "Retire the e-commerce path"
NEEDS_DATABASE = False  # every check reads the code, the app's own schema or the reports already on disk
WHAT_YOU_SAW = (
    "The e-commerce path is gone. The API's own OpenAPI schema no longer publishes /score or a ScoreResponse "
    "component, while /v1/decisions and DecisionResponse are there. The four files that made up the retired path are "
    "absent from the tree, and TransactionRequest, now in api/schemas/transactions.py, kept its six fields and is the "
    "very class the outbox writer imports. Asking for the old endpoint gives a 404, and importing either retired "
    "module is refused. Last, every earlier level's result was written after this run started (quick mode reads the "
    "reports show-all just wrote; full mode reruns Levels 7 to 19 itself), so the retirement is proven against the "
    "whole practice, not one level."
)


def last_lines(text: str, count: int = 6) -> str:
    """The last few lines of some output."""
    return "\n".join(text.strip().splitlines()[-count:])


def existing_earlier_levels() -> list[int]:
    """The levels from 7 to 19 that have a showcase module on disk."""
    return [number for number in EARLIER_LEVELS if (REPO_ROOT / "showcase" / f"level_{number:02d}.py").is_file()]


async def find_missing_preconditions() -> list[str]:
    """Nothing external is needed: the checks read the code, the app's schema and the report files."""
    return []


# ---------------------------------------------------------------------------
# Check 1: the retired route is gone from the API's public shape
# ---------------------------------------------------------------------------

async def run_check_one(workspace: Any) -> CheckOutcome:
    """Read the app's own OpenAPI schema, the same source the API baseline is built from."""
    from api.main import app

    schema = app.openapi()
    paths = schema["paths"]
    components = schema.get("components", {}).get("schemas", {})
    assert LEGACY_ROUTE not in paths, f"the retired {LEGACY_ROUTE} route is still published by the API"
    assert REPLACEMENT_ROUTE in paths, f"{REPLACEMENT_ROUTE} is missing from the API"
    assert "ScoreResponse" not in components, "ScoreResponse is still a published component schema"
    assert "DecisionResponse" in components, "DecisionResponse is missing from the component schemas"
    return CheckOutcome(
        key_number=f"1 retired route gone, {len(paths)} routes published",
        evidence={
            "routes": sorted(paths),
            "legacy_route_present": False,
            "score_response_present": False,
            "component_schemas": sorted(components),
        },
    )


# ---------------------------------------------------------------------------
# Check 2: the retired files stay gone and the moved model kept its contract
# ---------------------------------------------------------------------------

async def run_check_two(workspace: Any) -> CheckOutcome:
    """Nothing on disk still provides the retired path, and the moved request model is unchanged and still used."""
    still_there = [path for path in RETIRED_PATHS if (REPO_ROOT / path).exists()]
    assert not still_there, f"the retired paths still exist: {still_there}"
    from api.schemas.transactions import TransactionRequest
    from api.services import outbox

    fields = set(TransactionRequest.model_fields)
    assert fields == TRANSACTION_FIELDS, f"the moved model's fields changed: {sorted(fields)}"
    assert TransactionRequest.model_fields["idempotency_key"].default is None, "the retry key stopped being optional"
    assert outbox.TransactionRequest is TransactionRequest, "the outbox writer does not use the moved model"
    return CheckOutcome(
        key_number=f"{len(fields)} fields kept, {len(RETIRED_PATHS)} retired paths gone",
        evidence={
            "retired_paths_absent": RETIRED_PATHS,
            "transaction_fields": sorted(fields),
            "idempotency_key_optional": True,
            "outbox_uses_moved_model": True,
        },
    )


# ---------------------------------------------------------------------------
# Check 3: asking for the retired path fails loudly
# ---------------------------------------------------------------------------

async def run_check_three(workspace: Any) -> CheckOutcome:
    """POST /score must be a 404, and the two retired modules must refuse to import."""
    import httpx

    from api.main import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://showcase") as client:
        response = await client.post(LEGACY_ROUTE, json={})
    assert response.status_code == 404, f"{LEGACY_ROUTE} answered {response.status_code} instead of 404"
    refused = []
    for module_name in RETIRED_MODULES:
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError:
            refused.append(module_name)
    still_importable = sorted(set(RETIRED_MODULES) - set(refused))
    assert not still_importable, f"these retired modules still import: {still_importable}"
    return CheckOutcome(
        key_number=f"404 on {LEGACY_ROUTE}, {len(refused)} retired modules refused",
        evidence={"legacy_route_status": response.status_code, "modules_refused": refused},
    )


# ---------------------------------------------------------------------------
# Check 4: every earlier level's result came from this same run
# ---------------------------------------------------------------------------

def read_level_result(level_number: int) -> tuple[tuple[str, datetime] | None, str | None]:
    """Read one earlier level's overall status and finished_at, or say in words what is wrong with its report."""
    path = REPORTS_DIR / f"level_{level_number:02d}" / "result.json"
    if not path.is_file():
        return None, "missing report"
    data = json.loads(path.read_text(encoding="utf-8"))
    status = data.get("stable", {}).get("overall_status")
    finished_text = data.get("run_info", {}).get("finished_at")
    if status is None or finished_text is None:
        return None, "report has no overall_status or finished_at"
    return (status, datetime.fromisoformat(finished_text)), None


def freshness_problems(levels: list[int], started: datetime | None) -> list[str]:
    """For every level: missing report, not passed, or finished before `started` (None skips the time test)."""
    problems = []
    for level_number in levels:
        result, problem = read_level_result(level_number)
        if problem is not None:
            problems.append(f"level {level_number}: {problem}")
            continue
        assert result is not None  # read_level_result returns one or the other
        status, finished = result
        if status != "PASSED":
            problems.append(f"level {level_number}: overall status is {status}")
        elif started is not None and finished < started:
            problems.append(f"level {level_number}: finished before this run started")
    return problems


def summary_key(passed: int, checked: int) -> str:
    """The one number this check shows."""
    return f"{passed} / {checked} levels passed"


async def run_check_four_quick(workspace: Any) -> CheckOutcome:
    """Inside show-all: every earlier report must be passed and newer than the run's start time."""
    started_text = os.environ.get(STARTED_AT_VARIABLE)
    assert started_text, "quick check 4 only runs inside show-all (make show-all QUICK=1)"
    started = datetime.fromisoformat(started_text)
    levels = existing_earlier_levels()
    assert levels, "no earlier level modules were found"
    problems = freshness_problems(levels, started)
    assert not problems, "results are not from this run: " + "; ".join(problems)
    return CheckOutcome(
        key_number=summary_key(len(levels), len(levels)),
        evidence={"run_started_at": started_text, "levels_checked": levels, "mode": "read show-all reports"},
    )


async def run_check_four_full(workspace: Any) -> CheckOutcome:
    """Outside show-all: run every earlier level again in quick mode and require exit code 0."""
    levels = existing_earlier_levels()
    assert levels, "no earlier level modules were found"
    problems = []
    for level_number in levels:
        command = [sys.executable, "-m", "showcase", "--level", str(level_number), "--quick"]
        completed = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, timeout=1800)
        if completed.returncode != 0:
            tail = last_lines(completed.stdout + completed.stderr, 4)
            problems.append(f"level {level_number} exited {completed.returncode}: {tail}")
    assert not problems, "these earlier levels did not pass: " + "; ".join(problems)
    return CheckOutcome(
        key_number=summary_key(len(levels), len(levels)),
        evidence={"levels_checked": levels, "mode": "rerun each earlier level in quick mode"},
    )


def get_checks(quick: bool) -> list[CheckDefinition]:
    """The four Level 20 checks, in order."""
    return [
        CheckDefinition(
            "20-1 the retired /score surface is gone from the API",
            "normal",
            f"The app's own OpenAPI schema has no {LEGACY_ROUTE} route and no ScoreResponse component, while "
            f"{REPLACEMENT_ROUTE} and DecisionResponse are published.",
            run_check_one,
            "The retired router was wired back in, or the replacement route lost its response model.",
            "api/main.py, api/v1/bank_router.py, api/v1/models.py",
        ),
        CheckDefinition(
            "20-2 the retired files stay gone and TransactionRequest kept its fields",
            "edge",
            "The four retired paths do not exist, and TransactionRequest (now in api/schemas/transactions.py) still "
            "has its six fields with an optional retry key and is still the class the outbox writer imports.",
            run_check_two,
            "A retired file came back, the moved model changed, or the outbox stopped importing it.",
            "api/schemas/transactions.py, api/services/outbox.py",
        ),
        CheckDefinition(
            "20-3 /score is refused and the retired modules cannot be imported",
            "negative",
            "A POST to the retired endpoint answers 404, and importing the retired scoring router or the e-commerce "
            "schema module is refused, so nothing can half-use the removed path.",
            run_check_three,
            "The route still answers, or a retired module is still importable.",
            "api/main.py, api/routers/, data/schemas/",
        ),
        CheckDefinition(
            "20-4 every earlier level's result comes from this same run",
            "edge",
            "Quick mode, only inside show-all: Level 7 to 19 reports are all PASSED and finished after this run "
            "started. Full mode reruns each of those levels in quick mode and requires exit code 0.",
            run_check_four_quick if quick else run_check_four_full,
            "An earlier level failed, a report is missing, or a report is left over from an older run.",
            "reports/showcase/, showcase/__main__.py (run_all), showcase/level_20.py",
        ),
    ]
