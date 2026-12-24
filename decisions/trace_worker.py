# File: decisions/trace_worker.py
# Purpose: Keep the money tracer running inside the API: every waiting trace is run and every hold message is carried,
#          again and again, until the process stops.
"""
What this file does
    A complaint only writes down that a trace is needed, so the bank gets its answer at once. trace_loop does the work
    behind it. Nothing is kept in memory: the list of open work is the traces table and the national outbox, so a
    restart simply goes on.

Errors
    A lost database connection is normal here: it is logged, and the next round tries again. Any other error is a
    defect of one trace. run_trace has then already marked that trace as failed, so it is logged with its stack and
    the loop goes on with the others.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import asyncpg
import structlog

from decisions.account_calibration import load_account_calibrator
from decisions.action_config import DEFAULT_COSTS_PATH, load_decision_costs
from decisions.action_store import costs_file_sha256
from decisions.money_trace import TracePolicy
from decisions.trace_actions import TraceDesk, settle_traces
from decisions.trace_store import CONNECTION_ERRORS
from nationalsim.hold_desk import Latency

__all__ = ["build_trace_desk", "no_national_delay", "trace_loop"]

logger = structlog.get_logger(__name__)

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
ACCOUNT_CARD_PATH: Path = REPO_ROOT / "reports" / "level_18" / "model_cards" / "mule_account_xgb.json"
ACCOUNT_CALIBRATOR_PATH: Path = REPO_ROOT / "models" / "mule_account" / "account_isotonic.json"


def build_trace_desk(redis_client: Any, policy: TracePolicy, *, live_scores: bool = False) -> TraceDesk:
    """
    Purpose:
        Loads what the action chooser needs to judge an account, checked against the committed model card.

    Inputs:
        redis_client: Holds the account risk scores.
        policy: Gives the hold rule.
        live_scores: The live account risk switch (A-079).

    Side effects / errors:
        Reads three files. Raises when one is missing or its hash is wrong, so a tracer that could not propose a
        single lien does not start.
    """
    card = json.loads(ACCOUNT_CARD_PATH.read_text(encoding="utf-8"))
    calibrator = load_account_calibrator(ACCOUNT_CALIBRATOR_PATH, card["data"]["calibration"]["calibrator"]["sha256"])
    return TraceDesk(
        redis_client, calibrator, load_decision_costs(), costs_file_sha256(DEFAULT_COSTS_PATH), policy.hold_rule,
        live_scores,
    )


def no_national_delay(message: dict[str, Any]) -> int:
    """The delay of a hold request outside a simulation: none is made up. Simulations pass Level 13's delays."""
    del message
    return 0


async def trace_loop(
    pool: asyncpg.Pool,
    banks: tuple[str, ...],
    policy: TracePolicy,
    desk: TraceDesk,
    pause_seconds: float,
    latency: Latency = no_national_delay,
) -> None:
    """Runs until it is cancelled. Between two rounds it waits pause_seconds."""
    while True:
        try:
            await settle_traces(pool, banks, policy, desk, latency)
        except CONNECTION_ERRORS as error:
            logger.warning("money_tracer_connection_lost", error=str(error))
        except Exception:
            logger.exception("money_tracer_round_failed")
        await asyncio.sleep(pause_seconds)
