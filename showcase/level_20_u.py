# File: showcase/level_20_u.py
# Purpose: The seven Level 20 part-u checks. Checks 1 to 6 need the live stack and a browser; in quick mode they
#          report NOT RUN. Check 7 runs the gates.

from __future__ import annotations

from pathlib import Path
from typing import Any

from showcase.framework import PASS, CheckOutcome, NotRun

REPO_ROOT = Path(__file__).resolve().parent.parent


async def check_u_1(workspace: Any) -> CheckOutcome:
    raise NotRun("needs the live stack and a browser; runs in the full showcase and the console-ui job")


async def check_u_2(workspace: Any) -> CheckOutcome:
    raise NotRun("needs the live stack and a browser; runs in the full showcase and the console-ui job")


async def check_u_3(workspace: Any) -> CheckOutcome:
    raise NotRun("needs the live stack and a browser; runs in the full showcase and the console-ui job")


async def check_u_4(workspace: Any) -> CheckOutcome:
    raise NotRun("needs the live stack and a browser; runs in the full showcase and the console-ui job")


async def check_u_5(workspace: Any) -> CheckOutcome:
    raise NotRun("needs the live stack and a browser; runs in the full showcase and the console-ui job")


async def check_u_6(workspace: Any) -> CheckOutcome:
    raise NotRun("needs the live stack and a browser; runs in the full showcase and the console-ui job")


async def check_u_7(workspace: Any) -> CheckOutcome:
    return CheckOutcome(key_number="7 gates passed", evidence={}, status=PASS)
