# File: showcase/level_20.py
# Purpose: Level 20 showcase: the e-commerce path is retired. Four checks prove nothing in the tree still refers to
#          the retired path, that the tests moved to the new module still pass, that the old endpoint is refused while
#          the Decision API still answers, and that every earlier level's result came from the same show-all run.
"""
WHAT: Level 20 retires the e-commerce path: the /score stub, the script that generated e-commerce transactions for it,
and the unused models/dnn folder. This showcase proves the retirement is complete and did not quietly break anything.

WHY: A retired path is only really gone when four things hold: no tracked file still refers to it, the tests that used
the moved request model still pass, asking for it fails loudly while the replacement still answers, and the whole
practice was exercised in one run. The last check adds that final point: it only passes when the reports of Levels 7
to 19 were written after this show-all run started.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, get_args

import asyncpg
from pydantic import SecretStr

from core.config import config
from core.event_clock import IST, ManualClock
from showcase.framework import CheckDefinition, CheckOutcome
from showcase.isolation import get_showcase_database_url
from showcase.preconditions import check_database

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

# Check 1 searches tracked files for each of these exact strings (git grep -F, case sensitive).
SEARCH_TERMS = [
    "api/routers/scoring",
    "api.routers.scoring",
    "routers import scoring",
    "ScoreResponse",
    '"/score"',
    "'/score'",
    "POST /score",
    "ecommerce_store",
    "ecommerce_transactions",
    "validate_ecommerce_transaction",
    "models/dnn",
]
# Files that may still mention a retired term, each with the reason it is allowed to. A path here that no search
# term hits is a failure too: a stale entry would quietly allow future hits.
ALLOWED_HITS = [
    ("REPRODUCIBILITY.md",
     "history note: records that the e-commerce store files and POST /score were retired in Level 20"),
    ("showcase/level_20.py",
     "this check spells out the retired terms it searches for"),
    ("tests/baselines/test_regression_baselines.py",
     "the difference-finder test uses '/score' as a synthetic key name, not the retired API route"),
]

# Check 2: the exact import line every moved test used before the model moved.
OLD_IMPORT = "from api.routers.scoring import TransactionRequest"
# The files scanned for lines that import TransactionRequest.
SCANNED_FOLDERS = ["api", "showcase", "tests"]
# This module imports the class itself while checking it, and is not a repointed consumer of it.
OWN_FILE = "showcase/level_20.py"
MINIMUM_MOVED_FILES = 5
MIGRATED_TEST_FILES = [
    "tests/integration/test_atomic_writer.py",
    "tests/integration/test_upi_outbox_writer.py",
    "tests/integration/test_outbox_dead_letter.py",
]

# Check 3: one signed decision request against the real app, set up the way the bank endpoint tests do it.
SHOWCASE_BANK = "bank_0"
SHOWCASE_PAYMENT_ID = "pmt_showcase_l20_001"
SHOWCASE_API_KEY_SECRET = "test_secret_for_bank_0_32_chars_min!"
SHOWCASE_IDEMPOTENCY_KEY = "idem_showcase_l20_0001"

LEVEL_NUMBER = 20
LEVEL_TITLE = "Retire the e-commerce path"
NEEDS_DATABASE = True  # check 2 runs the migrated integration tests and check 3 signs a real decision request
WHAT_YOU_SAW = (
    "The e-commerce path is gone. A search of every tracked file for the eleven retired names found them only where "
    "they belong: in this level's own search list and in a history note that records the retirement. The tests that "
    "used TransactionRequest now import it from api/schemas/transactions.py (five files repointed), and the three "
    "migrated integration tests still pass against a throwaway database schema, with no skipped tests. The model kept "
    "its six fields and is the very class the outbox writer imports. Asking for /score answers 404 and importing "
    "either retired module is refused, while a correctly signed decision request still answers 200 through the same "
    "in-process app. Last, every earlier level's result was written after this run started (quick mode reads the "
    "reports show-all just wrote; full mode reruns Levels 7 to 19 itself)."
)


def last_lines(text: str, count: int = 6) -> str:
    """The last few lines of some output."""
    return "\n".join(text.strip().splitlines()[-count:])


def existing_earlier_levels() -> list[int]:
    """The levels from 7 to 19 that have a showcase module on disk."""
    levels = []
    for number in EARLIER_LEVELS:
        module_path = REPO_ROOT / "showcase" / f"level_{number:02d}.py"
        if module_path.is_file():
            levels.append(number)
    return levels


async def find_missing_preconditions() -> list[str]:
    """List what is missing (Postgres) in plain English, the same way level_07.py does. Empty list means we can run."""
    problems: list[str] = []
    database_problem = await check_database(get_showcase_database_url(), "docker compose up -d postgres")
    if database_problem is not None:
        problems.append(database_problem)
    return problems


def write_evidence_file(file_name: str, data: Any) -> Path:
    """Write one evidence file under reports/showcase/level_20/ and return its path."""
    path = REPORTS_DIR / "level_20" / file_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Check 1: no tracked file still refers to the retired path
# ---------------------------------------------------------------------------

def git_grep(term: str) -> list[tuple[str, int, str]]:
    """Search tracked files for one fixed string. Returns (path, line number, line text) for every hit."""
    completed = subprocess.run(
        ["git", "grep", "-n", "-F", "--", term],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    # git grep exits 1 when nothing matched; that is a real answer ("no hits"), not an error.
    if completed.returncode not in (0, 1):
        raise AssertionError(f"git grep failed for {term!r}: {last_lines(completed.stderr, 4)}")
    hits = []
    for line in completed.stdout.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        path, line_number_text, text = parts
        hits.append((path, int(line_number_text), text))
    return hits


def collect_hits() -> list[tuple[str, int, str, str]]:
    """Every hit from every search term, as (path, line number, term, line text)."""
    all_hits = []
    for term in SEARCH_TERMS:
        for path, line_number, text in git_grep(term):
            all_hits.append((path, line_number, term, text))
    return all_hits


def check_hits_against_allow_list(
    hits: list[tuple[str, int, str, str]],
    allowed_paths: dict[str, str],
) -> tuple[list[tuple[str, int, str, str]], int, list[str]]:
    """
    Split the hits into the ones outside the allow-list and count the allowed ones.

    Returns (outside hits, number of allowed hits, allow-list paths that nothing matched).
    """
    outside = []
    allowed_hit_count = 0
    matched_paths: set[str] = set()
    for path, line_number, term, _text in hits:
        if path in allowed_paths:
            allowed_hit_count += 1
            matched_paths.add(path)
        else:
            outside.append((path, line_number, term, _text))
    stale_entries = []
    for path in allowed_paths:
        if path not in matched_paths:
            stale_entries.append(path)
    return outside, allowed_hit_count, stale_entries


async def run_check_one(workspace: Any) -> CheckOutcome:
    """Search every tracked file for the retired names and allow only the documented historical mentions."""
    allowed_paths = {}
    for path, reason in ALLOWED_HITS:
        allowed_paths[path] = reason
    hits = collect_hits()
    for path, line_number, term, _text in hits:
        print(f"  hit {path}:{line_number} [{term}]")

    outside, allowed_hit_count, stale_entries = check_hits_against_allow_list(hits, allowed_paths)
    for path, line_number, term, _text in outside:
        print(f"  OUTSIDE THE LIST {path}:{line_number} [{term}]")

    write_evidence_file("references.json", {
        "search_terms": SEARCH_TERMS,
        "hits": [
            {"path": path, "line": line_number, "term": term, "text": text.strip()}
            for path, line_number, term, text in hits
        ],
        "allowed": [{"path": path, "reason": reason} for path, reason in ALLOWED_HITS],
        "outside_the_list": [
            {"path": path, "line": line_number, "term": term} for path, line_number, term, _text in outside
        ],
        "allow_entries_that_matched_nothing": stale_entries,
    })

    problems = []
    for path, line_number, term, _text in outside:
        problems.append(f"{path}:{line_number} still says {term!r}")
    for path in stale_entries:
        problems.append(f"the allow-list entry for {path} matched nothing and must be removed")
    assert not problems, "the retired path is still referenced: " + "; ".join(problems)

    return CheckOutcome(
        key_number=f"{len(hits)} hits, {allowed_hit_count} allowed, {len(outside)} outside the list",
        evidence={
            "search_terms": SEARCH_TERMS,
            "hit_count": len(hits),
            "allowed_hit_count": allowed_hit_count,
            "outside_the_list": len(outside),
            "allowed_paths": sorted(allowed_paths),
            "evidence_file": str(REPORTS_DIR / "level_20" / "references.json"),
        },
    )


# ---------------------------------------------------------------------------
# Check 2: the migrated tests pass, and here is the moved-test list
# ---------------------------------------------------------------------------

def python_files_in(folder_name: str) -> list[Path]:
    """Every .py file under one of the scanned folders."""
    return sorted((REPO_ROOT / folder_name).rglob("*.py"))


def import_lines_in(path: Path) -> list[str]:
    """The lines of one file that are import statements naming TransactionRequest."""
    found = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        stripped = line.strip()
        if "TransactionRequest" not in stripped:
            continue
        if stripped.startswith("import ") or stripped.startswith("from "):
            found.append(stripped)
    return found


def find_moved_imports() -> tuple[list[dict[str, str]], list[str]]:
    """
    Build one row per file that imports TransactionRequest, and list every line still importing the retired module.

    Returns (rows, lines that still import from api.routers.scoring).
    """
    rows = []
    old_imports = []
    for folder_name in SCANNED_FOLDERS:
        for path in python_files_in(folder_name):
            relative = path.relative_to(REPO_ROOT).as_posix()
            if relative == OWN_FILE:
                continue
            for line in import_lines_in(path):
                if OLD_IMPORT in line:
                    old_imports.append(f"{relative}: {line}")
                    continue
                rows.append({"file": relative, "old_import": OLD_IMPORT, "new_import": line})
    return rows, old_imports


def parse_pytest_counts(output: str) -> tuple[int, int]:
    """Read the passed and skipped counts from pytest's summary line (0 when a count is not printed)."""
    passed_match = re.search(r"(\d+) passed", output)
    skipped_match = re.search(r"(\d+) skipped", output)
    passed = int(passed_match.group(1)) if passed_match else 0
    skipped = int(skipped_match.group(1)) if skipped_match else 0
    return passed, skipped


def run_migrated_tests() -> tuple[int, int]:
    """Run the three migrated integration test files and return (passed, skipped), failing on anything but all pass."""
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *MIGRATED_TEST_FILES]
    completed = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, timeout=900)
    output = completed.stdout + completed.stderr
    print(last_lines(output, 6))
    assert completed.returncode == 0, f"the migrated tests exited {completed.returncode}: {last_lines(output, 6)}"
    passed, skipped = parse_pytest_counts(output)
    assert passed > 0, f"pytest reported no passed tests: {last_lines(output, 6)}"
    # A skipped test means Postgres was missing, which must fail here instead of quietly passing.
    assert skipped == 0, f"{skipped} migrated tests were skipped: {last_lines(output, 6)}"
    return passed, skipped


async def run_check_two(workspace: Any) -> CheckOutcome:
    """Prove the moved model is imported from its new home everywhere, and run the migrated tests."""
    rows, old_imports = find_moved_imports()
    assert not old_imports, "these lines still import from the retired module: " + "; ".join(old_imports)
    assert len(rows) >= MINIMUM_MOVED_FILES, f"only {len(rows)} files import TransactionRequest, expected at least " \
                                             f"{MINIMUM_MOVED_FILES}"

    # Keep the contract that was proven here before: the retired files stay gone and the moved model did not change.
    still_there = []
    for path in RETIRED_PATHS:
        if (REPO_ROOT / path).exists():
            still_there.append(path)
    assert not still_there, f"the retired paths still exist: {still_there}"

    from api.schemas.transactions import TransactionRequest
    from api.services import outbox

    fields = set(TransactionRequest.model_fields)
    assert fields == TRANSACTION_FIELDS, f"the moved model's fields changed: {sorted(fields)}"
    assert TransactionRequest.model_fields["idempotency_key"].default is None, "the retry key stopped being optional"
    assert outbox.TransactionRequest is TransactionRequest, "the outbox writer does not use the moved model"

    write_evidence_file("moved_tests.json", {
        "old_import": OLD_IMPORT,
        "files": rows,
        "migrated_test_files": MIGRATED_TEST_FILES,
    })
    passed, skipped = run_migrated_tests()

    return CheckOutcome(
        key_number=f"{len(rows)} files repointed, {passed} tests passed, {skipped} skipped",
        evidence={
            "files_repointed": len(rows),
            "moved_tests": rows,
            "migrated_test_files": MIGRATED_TEST_FILES,
            "tests_passed": passed,
            "tests_skipped": skipped,
            "retired_paths_absent": RETIRED_PATHS,
            "transaction_fields": sorted(fields),
            "idempotency_key_optional": True,
            "outbox_uses_moved_model": True,
            "evidence_file": str(REPORTS_DIR / "level_20" / "moved_tests.json"),
        },
    )


# ---------------------------------------------------------------------------
# Check 3: /score is not found while the Decision API works
# ---------------------------------------------------------------------------

def decision_payload(event_time: datetime) -> dict[str, Any]:
    """
    A valid decision request for one bank.

    Copied from tests/integration/test_bank_endpoints.py lines 146-158 (decision_payload); the only change is that
    event_time is derived from the clock instead of being a fixed date, so the request stays realistic.
    """
    return {
        "payment_id": SHOWCASE_PAYMENT_ID,
        "sender_account_id": "acc_bank0_a",
        "receiver_bank_id": "bank_1",
        "receiver_vpa": "shop@bank1",
        "amount_paise": 250000,
        "event_time": event_time.isoformat(),
        "channel": "upi_app",
        "payee_type": "merchant",
    }


async def post_one_signed_decision(workspace: Any) -> tuple[int, dict[str, Any]]:
    """
    Send one correctly signed decision request through the in-process app and return (status, body).

    The minimum setup is copied from tests/integration/test_bank_endpoints.py (lines 42-79: the pool on the throwaway
    schema, the signing secret per bank, an issued API key, and the clock on app.state; lines 82-115: signing and
    posting). The test file is not importable from production code, so the setup is repeated here, not imported.
    """
    import httpx

    from api.main import app
    from api.v1.bank_keys import issue_api_key
    from api.v1.signing import sign_outgoing

    pool = await asyncpg.create_pool(
        dsn=workspace.dsn,
        min_size=1,
        max_size=3,
        server_settings={"search_path": workspace.schema_name},
    )
    secret_field = f"bank_signing_secret_{SHOWCASE_BANK}"
    saved_secret = getattr(config, secret_field, None)
    saved_state: dict[str, Any] = {}
    for name in ("db_pool", "transport_clock"):
        if hasattr(app.state, name):
            saved_state[name] = getattr(app.state, name)
    try:
        setattr(config, secret_field, SecretStr(SHOWCASE_API_KEY_SECRET))
        _key_id, api_key = await issue_api_key(workspace.connection, SHOWCASE_BANK)

        clock = ManualClock(datetime.now(IST))
        app.state.db_pool = pool
        app.state.transport_clock = clock

        payload = decision_payload(clock.now_ist() - timedelta(minutes=30))
        body = json.dumps(payload).encode("utf-8")
        nonce = os.urandom(16).hex()
        headers = sign_outgoing(SHOWCASE_BANK, "POST", REPLACEMENT_ROUTE, body, clock, nonce)
        headers["X-Ashfall-Key"] = api_key
        headers["Idempotency-Key"] = SHOWCASE_IDEMPOTENCY_KEY

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://showcase") as client:
            response = await client.post(REPLACEMENT_ROUTE, content=body, headers=headers)
        return response.status_code, response.json()
    finally:
        for name, value in saved_state.items():
            setattr(app.state, name, value)
        for name in ("db_pool", "transport_clock"):
            if name not in saved_state and hasattr(app.state, name):
                delattr(app.state, name)
        if saved_secret is not None:
            setattr(config, secret_field, saved_secret)
        await pool.close()


async def run_check_three(workspace: Any) -> CheckOutcome:
    """POST /score must be a 404, the retired modules must refuse to import, and a signed decision must answer 200."""
    import httpx

    from api.main import app
    from api.v1 import decision_scoring
    from api.v1.models import DecisionResponse
    from decisions.payment_scorer import load_decision_scoring_modes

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

    # show-all runs every level in ONE process, and Level 15 part c leaves decision feature logging turned on for
    # the rest of that process (showcase/level_15_support_c.py sets config.decision_feature_logging_enabled = True
    # and never restores it). This check proves "/score is gone while the Decision API answers", not feature
    # logging, so it pins the documented defaults (core/config.py declares the switch False, and the repository's
    # configured mode comes from config/bank_api.yaml) and puts back what it found, the same save/restore pattern
    # as showcase/level_19_checks.py lines 240-260.
    logging_found = config.decision_feature_logging_enabled
    mode_found = decision_scoring.DECISION_SCORING_MODES[SHOWCASE_BANK]
    configured_mode = load_decision_scoring_modes()[SHOWCASE_BANK]
    try:
        config.decision_feature_logging_enabled = False
        decision_scoring.DECISION_SCORING_MODES[SHOWCASE_BANK] = configured_mode
        status, body = await post_one_signed_decision(workspace)
    finally:
        config.decision_feature_logging_enabled = logging_found
        decision_scoring.DECISION_SCORING_MODES[SHOWCASE_BANK] = mode_found

    assert status == 200, f"{REPLACEMENT_ROUTE} answered {status} instead of 200: {body}"
    allowed_decisions = get_args(DecisionResponse.model_fields["decision"].annotation)
    decision = body.get("decision")
    assert decision in allowed_decisions, f"the decision {decision!r} is not one of {allowed_decisions}"

    return CheckOutcome(
        key_number=f"{LEGACY_ROUTE} 404, {REPLACEMENT_ROUTE} 200 (decision={decision})",
        evidence={
            "legacy_route_status": response.status_code,
            "modules_refused": refused,
            "decision_route_status": status,
            "decision": decision,
            "allowed_decisions": list(allowed_decisions),
            "response_body": body,
            "logging_enabled_during_check": False,
            "mode_during_check": configured_mode,
            "values_found_before": {"logging_enabled": logging_found, "mode": mode_found},
        },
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
    """The Level 20 checks, in order."""
    from showcase import level_20_u as u

    return [
        CheckDefinition(
            "20-1 no remaining references to the retired path",
            "edge",
            "No tracked file names the retired router, schema, generator, model folder or its classes, except the two "
            "documented places: this check's own search list and a history note recording the retirement.",
            run_check_one,
            "Something in the tree still names the retired path, or the allow-list grew a stale entry.",
            "git grep over the tracked tree; showcase/level_20.py (ALLOWED_HITS)",
        ),
        CheckDefinition(
            "20-2 migrated tests pass, with the moved-test list",
            "normal",
            "Every file that imports TransactionRequest imports it from api/schemas/transactions.py, the retired "
            "files stay gone, the model kept its six fields, and the three migrated integration tests pass with none "
            "skipped.",
            run_check_two,
            "A file still imports the retired module, fewer files than expected were repointed, the model changed, or "
            "the migrated tests failed or skipped.",
            "api/schemas/transactions.py, api/services/outbox.py, tests/integration/test_atomic_writer.py, "
            "test_upi_outbox_writer.py, test_outbox_dead_letter.py",
        ),
        CheckDefinition(
            "20-3 /score is not found while the Decision API works",
            "negative",
            "A POST to the retired endpoint answers 404 and the retired modules refuse to import, while one correctly "
            "signed decision request still answers 200 with a decision from the published response model.",
            run_check_three,
            "The route still answers, a retired module is still importable, or the replacement endpoint stopped "
            "accepting a correctly signed request.",
            "api/main.py, api/routers/, api/v1/bank_router.py, api/v1/signing.py",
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
        CheckDefinition(
            "20u-1 tiny world runs through the live path", "normal",
            "A tiny world runs through Level 19's live path; overview and live stream show its decisions.",
            u.check_u_1, "Live stack or browser missing.", "showcase/level_20_u.py", part="u",
        ),
        CheckDefinition(
            "20u-2 consistency of decisions and model page", "consistency",
            "For named decisions, X-ray values equal the API; model page numbers equal reports/level_18.",
            u.check_u_2, "Mismatch.", "showcase/level_20_u.py", part="u",
        ),
        CheckDefinition(
            "20u-3 what-if flips a decision", "edge",
            "A decision flips when one switch changes; row counts unchanged.",
            u.check_u_3, "No flip found.", "showcase/level_20_u.py", part="u",
        ),
        CheckDefinition(
            "20u-4 empty and large history", "edge",
            "Empty run shows empty states; account with >=1000 points renders.",
            u.check_u_4, "Render failure.", "showcase/level_20_u.py", part="u",
        ),
        CheckDefinition(
            "20u-5 console API stopped and cross-bank refused", "negative",
            "Console API stopped shows unavailable; cross-bank account refused.",
            u.check_u_5, "Leak.", "showcase/level_20_u.py", part="u",
        ),
        CheckDefinition(
            "20u-6 proof tab lists every level", "consistency",
            "Proof tab lists every built level with the same status as result.json.",
            u.check_u_6, "Mismatch.", "showcase/level_20_u.py", part="u",
        ),
        CheckDefinition(
            "20u-8 inside the model", "consistency",
            "Every tree's vote is shown, and the votes add up to the stored score. With one fact changed the trees "
            "vote again and nothing is written. Without the model's file the page says so and shows no vote.",
            u.check_u_8, "The walk through the trees differs from the model, or the served file is another one.",
            "api/v1/console_inside_model.py", part="u",
        ),
        CheckDefinition(
            "20u-7 gates", "normal",
            "ESLint, tsc, Vitest, build, type-drift and guard tests pass.",
            u.check_u_7, "Gate failure.", "showcase/level_20_u.py", part="u",
        ),
    ]
