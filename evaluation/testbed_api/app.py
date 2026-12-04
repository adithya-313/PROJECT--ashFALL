"""Read-only Testbed API for the showcase board.

WHAT: A tiny FastAPI application with three read-only routes:
    GET /health                      -> a liveness answer, used by Compose.
    GET /testbed/showcase            -> one row per built showcase level.
    GET /testbed/showcase/{level}    -> one row for a single level (an integer).

WHY: The showcase board needs the stored results in a machine-readable form
without asking the operational API for anything. This service therefore lives
under evaluation/, reads only reports/showcase/, and never touches the truth
store, a database, Redis, or any bank data.

HOW: Level numbers come from the files showcase/level_NN.py, using the same
two-digit file pattern the showcase package uses. The report folder comes from
showcase.summary.level_folder_name so this app and the showcase writer cannot
disagree about where result.json lives.

WHY NOT showcase.summary.discover_level_modules(): that function imports every
level module, which would pull in databases and services this small report
reader must not need. We list the level file names instead, without importing
them.

LIMITS: Run manifests (the replay inputs and outputs behind each level) are
deferred to Part 28u. This app reports only what is already stored in a level's
result.json and never recomputes or renames a status.

ERRORS: A level with no result.json is "not_run_yet". A result.json that cannot
be read or does not contain the expected keys is "unreadable" with the parse
error text. A level with no showcase module is 404, and a non-integer level is
422.
"""

import re
from pathlib import Path
from typing import Any

import orjson
from fastapi import FastAPI, HTTPException

from showcase.summary import REPORTS_DIR as SHOWCASE_REPORTS_DIR
from showcase.summary import level_folder_name

# Where the showcase writer stores reports. Tests replace this module constant
# with a temporary folder so they never read or write the real reports.
REPORTS_DIR: Path = SHOWCASE_REPORTS_DIR

# The folder holding showcase/level_NN.py. This is found from this file rather
# than from the current working directory, so the service works from any cwd.
SHOWCASE_DIR: Path = Path(__file__).resolve().parents[2] / "showcase"

# The showcase package names level files level_07.py, level_18.py, and so on.
LEVEL_FILE_PATTERN = re.compile(r"^level_(\d{2})\.py$")

app = FastAPI(title="ashFALL Testbed API", version="1.0.0")


def discover_levels() -> list[int]:
    """Return every built level number once, in ascending order.

    Inputs: none; the showcase folder is read from SHOWCASE_DIR.
    Outputs: a sorted list of integers such as [7, 8, 9, ...].
    Key steps: glob level_*.py, keep only the two-digit names, convert the
    number in the file name to an int, and use a set so a name cannot appear
    twice.
    """
    levels: set[int] = set()
    for path in SHOWCASE_DIR.glob("level_*.py"):
        match = LEVEL_FILE_PATTERN.match(path.name)
        if match is not None:
            levels.add(int(match.group(1)))
    return sorted(levels)


def read_level_summary(level_number: int) -> dict[str, Any]:
    """Return one level's stored summary, or a clearly-labelled absence.

    Inputs: level_number, an int naming a built showcase level.
    Outputs: a dict with "level" and "status", plus the stored run details when
    result.json exists. Existing files are copied exactly as stored: the status,
    finished_at, code_version and checks are not recomputed or renamed.
    Errors: a missing file gives status "not_run_yet"; an unreadable or
    malformed file gives status "unreadable" and an "error" string.
    """
    result_path = REPORTS_DIR / level_folder_name(level_number) / "result.json"
    if not result_path.exists():
        return {"level": level_number, "status": "not_run_yet"}
    try:
        stored = orjson.loads(result_path.read_bytes())
        stable = stored["stable"]
        run_info = stored["run_info"]
        return {
            "level": level_number,
            "status": stable["overall_status"],
            "finished_at": run_info["finished_at"],
            "code_version": run_info["code_version"],
            "checks": stable["checks"],
        }
    except (OSError, orjson.JSONDecodeError, KeyError, TypeError) as error:
        # The report is present but cannot be trusted; say so instead of
        # guessing a status, and never turn a broken file into a pass.
        return {"level": level_number, "status": "unreadable", "error": str(error)}


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe used by the Compose healthcheck. Reads nothing."""
    return {"status": "ok"}


@app.get("/testbed/showcase")
async def read_showcase() -> dict[str, list[dict[str, Any]]]:
    """Return one row per built level, in ascending level order."""
    return {"levels": [read_level_summary(level) for level in discover_levels()]}


@app.get("/testbed/showcase/{level}")
async def read_showcase_level(level: int) -> dict[str, Any]:
    """Return one level's row. A level with no showcase module is 404."""
    if level not in discover_levels():
        raise HTTPException(status_code=404, detail=f"No showcase exists for level {level}")
    return read_level_summary(level)
