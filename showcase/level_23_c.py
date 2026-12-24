# File: showcase/level_23_c.py
# Purpose: The Level 23 part c showcase: a complaint in the middle of the day is answered without waiting for the
#          day to close, and only when live account risk is switched on.
"""
WHAT: FULL mode runs one SIMULATED day twice through the real pipeline (showcase/level_23_live_day.py), with live
account risk on and off, and judges both against each other. A run in which both checks passed writes
reports/showcase/level_23/part_c/evidence.json. QUICK mode (CI has no Triton) reads the committed evidence and refuses
it when a file it covers has changed. The latency check reads the report of benchmarks/live_risk_latency.py in both
modes, because that measurement takes minutes and belongs on the author's laptop.

WHY: On 120 test worlds, 50 of 498 mule accounts had no score at all when their first complaint came in, because the
day in which the money moved had not closed yet (A-079). The bank could not act on them until the next day.
"""

from __future__ import annotations

import asyncio
import platform
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import orjson

from benchmarks.decision_latency import load_latency_budget
from benchmarks.latency_stats import load_latency_method
from benchmarks.live_risk_latency import REPORT_PATH
from features.account_keys import get_default_settings
from features.day_close import TritonAccountScorer
from showcase.framework import PASS, CheckDefinition, CheckOutcome
from showcase.level_19_live import require_services, running_services
from showcase.level_22_u import file_sha256, is_quick
from showcase.level_23_checks import require, rupees
from showcase.level_23_live_day import (
    DayOutcome,
    hours_until_day_close,
    record_world,
    run_live_day,
    same_day,
)

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
EVIDENCE_PATH: Path = REPO_ROOT / "reports" / "showcase" / "level_23" / "part_c" / "evidence.json"
RUN_COMMAND = "python -m showcase --level 23 --part c"
CHECK_IDS: tuple[str, ...] = ("23c-1", "23c-2")
#: The files the evidence speaks for.
COVERED_FILES: tuple[str, ...] = (
    "showcase/level_23_c.py",
    "showcase/level_23_live_day.py",
    "showcase/fixtures/level_23/gang_same_day_complaint.yaml",
    "replay/engine_day.py",
    "api/v1/bank_service.py",
    "features/live_account_risk.py",
    "features/live_risk_store.py",
    "features/day_close.py",
    "decisions/action_cases.py",
    "decisions/trace_actions.py",
)
LIEN = "lien_on_disputed_amount"

_RECORDS: dict[str, dict[str, Any]] = {}
_STATE: dict[str, Any] = {}


async def the_day(live_scores: bool) -> DayOutcome:
    """Runs the day with the switch in this position, once per showcase run. The world is recorded only once."""
    if "world" not in _STATE:
        require_services(await asyncio.to_thread(running_services))
        _STATE["world"] = record_world()
    key = f"live={live_scores}"
    if key not in _STATE:
        recorded, feed = _STATE["world"]
        scorer = TritonAccountScorer(get_default_settings().payee_risk_triton_http_url)
        _STATE[key] = await run_live_day(recorded, feed, scorer, live_scores=live_scores)
    outcome: DayOutcome = _STATE[key]
    return outcome


def judge_the_complaint(day: DayOutcome) -> None:
    """
    What must hold in both runs for the comparison to mean anything: the account first moved on the day of the
    complaint, the days before were really closed, and the answer was given before this day closed.
    """
    received = day.complaint["received_at"]
    require(same_day(day.first_activity, received), "the accused account had already moved on an earlier day")
    require(same_day(received, day.traced_at), "the day closed before the complaint was answered")
    require(day.day_close_scores > 0, "no day close ran before the complaint, so its absence proves nothing")
    require(day.accused_day_close_score is None, "the accused account already had a day-close score")
    require(day.disputed_paise > 0, "the disputed payments are worth nothing")


def judge_switched_on(day: DayOutcome) -> None:
    """With live scores: a score from before the complaint, a lien on the disputed money and a case in the queue."""
    judge_the_complaint(day)
    received = datetime.fromisoformat(day.complaint["received_at"])
    live, scored_at = day.accused_live_score, day.scored_at
    require(day.live_scores and live is not None and scored_at is not None, "the accused account got no live score")
    assert live is not None and scored_at is not None
    require(datetime.fromisoformat(live["moment"]) < received, "the score is not older than the complaint")
    require(datetime.fromisoformat(scored_at) < received, "the account was only scored after the complaint")
    held = day.proposal["held_paise"]
    require(day.proposal["skip_reason"] is None, f"no lien was proposed: {day.proposal['skip_reason']}")
    require(0 < held <= day.disputed_paise, f"{held} paise held of {day.disputed_paise} disputed")
    account = day.complaint["accused_account"]
    require([account, LIEN] in [list(case) for case in day.queue], f"no lien case for {account} in {day.queue}")


def judge_switched_off(day: DayOutcome) -> None:
    """Without live scores: exactly what happened before Level 23c."""
    judge_the_complaint(day)
    require(not day.live_scores and day.accused_live_score is None, "a live score was written with the switch off")
    require(day.proposal["skip_reason"] == "no_prior_day_score", f"the skip reason is {day.proposal['skip_reason']}")
    require(day.proposal["held_paise"] == 0, "money was held without a score")
    require(not day.queue, f"a case was opened: {day.queue}")


async def full_c1() -> CheckOutcome:
    """23c-1 normal: the mule is judged by its live score, the money is held and an analyst gets a case."""
    day = await the_day(live_scores=True)
    judge_switched_on(day)
    assert day.accused_live_score is not None
    hours = hours_until_day_close(day.complaint["received_at"])
    return CheckOutcome(
        f"complaint {day.complaint['received_at'][11:16]}, live raw score {day.accused_live_score['raw_score']:.3f}, "
        f"{rupees(day.proposal['held_paise'])} held and in the queue, {hours:.1f} h before the day closes",
        {**day.as_numbers(), "hours_before_day_close": hours},
    )


async def full_c2() -> CheckOutcome:
    """23c-2 negative: the same day with the switch off gives no_prior_day_score and no case."""
    day = await the_day(live_scores=False)
    judge_switched_off(day)
    return CheckOutcome(f"{day.proposal['skip_reason']}, nothing held, no case", day.as_numbers())


async def check_latency(workspace: Any) -> CheckOutcome:
    """23c-3 consistency: the committed measurement is complete, had live scoring beside it, and keeps the budgets."""
    del workspace
    require(REPORT_PATH.is_file(), f"{REPORT_PATH} is missing; run python -m benchmarks.live_risk_latency")
    numbers = judge_latency(orjson.loads(REPORT_PATH.read_bytes()))
    return CheckOutcome(
        f"with live scoring: decision p99 {numbers['decision_p99_ms']:.1f} ms of {numbers['decision_budget_ms']:.0f}, "
        f"features p99 {numbers['feature_p99_ms']:.1f} ms of {numbers['feature_budget_ms']:.0f}",
        numbers,
    )


def judge_latency(report: dict[str, Any]) -> dict[str, Any]:
    """
    Purpose:
        Checks a report of benchmarks/live_risk_latency.py and returns its main numbers.

    Key logic:
        Budgets and method come from config/evaluation.yaml, not from the report, so a report measured with fewer calls
        or against a softer budget is refused. The verdict is worked out again from the medians.

    Side effects / errors:
        Raises ValueError with the reason when anything is missing or over budget.
    """
    method, budget = load_latency_method(), load_latency_budget()
    for name in ("without_live_scoring", "with_live_scoring"):
        result = report[name]
        counts = [run["timed_count"] for run in result["runs"]]
        require(counts == [method["measured_calls"]] * method["runs"], f"{name}: {counts} measured calls")
        require(result["runtime"] == "container", f"{name} was not measured in the Linux container")
        require(result["models"]["model_scored"] > 0, f"{name}: the model scored no decision")
    beside, load = report["with_live_scoring"]["medians_of_run_p99_ms"], report["live_scoring_load"]
    require(load["accounts_scored"] > 0 and load["rounds"] > 1, "live scoring did nothing during the measurement")
    decision, features = beside["decision"], beside["feature_compute"]
    require(decision <= budget["max_ms"], f"decision p99 {decision:.1f} ms is over {budget['max_ms']} ms")
    limit = budget["feature_computation_max_ms"]
    require(features <= limit, f"features p99 {features:.1f} ms is over {limit} ms")
    alone = report["without_live_scoring"]["medians_of_run_p99_ms"]
    return {
        "decision_p99_ms": decision, "decision_budget_ms": budget["max_ms"],
        "feature_p99_ms": features, "feature_budget_ms": limit,
        "decision_p99_ms_without": alone["decision"], "feature_p99_ms_without": alone["feature_compute"],
        "accounts_scored_per_second": load["accounts_scored_per_second"], "measured_at": report["started_at"],
    }


def write_evidence() -> None:
    """Writes the evidence of a run in which both days passed. A partly failed run leaves the old record alone."""
    if any(_RECORDS.get(check_id, {}).get("status") != PASS for check_id in CHECK_IDS):
        return
    document = {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "recorded_on": platform.platform(),
        "simulated": True,
        "checks": _RECORDS,
        "inputs_sha256": {name: file_sha256(REPO_ROOT / name) for name in COVERED_FILES},
    }
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_bytes(orjson.dumps(document, option=orjson.OPT_INDENT_2) + b"\n")


def read_evidence(check_id: str) -> CheckOutcome:
    """
    The quick form of a check: the committed record, refused when it is missing or older than the code it speaks for.
    What was recorded is judged again by the same rules as a fresh run.
    """
    require(EVIDENCE_PATH.is_file(), f"{EVIDENCE_PATH} is missing; run {RUN_COMMAND}")
    document = orjson.loads(EVIDENCE_PATH.read_bytes())
    record = document["checks"].get(check_id, {})
    require(record.get("status") == PASS, f"the evidence has no passed run of {check_id}")
    recorded = document["inputs_sha256"]
    # Our own list is walked, not the recorded one, so evidence that skipped a file cannot pass.
    changed = [name for name in COVERED_FILES if recorded.get(name) != file_sha256(REPO_ROOT / name)]
    require(not changed, f"changed since the evidence was recorded, run {RUN_COMMAND} again: {changed}")
    numbers = record["numbers"]
    day = DayOutcome(**{name: value for name, value in numbers.items() if name in DayOutcome.__dataclass_fields__})
    (judge_switched_on if check_id == "23c-1" else judge_switched_off)(day)
    return CheckOutcome(f"recorded {document['recorded_at'][:10]}: {record['key_number']}", numbers)


def checked(check_id: str, full: Callable[[], Awaitable[CheckOutcome]]) -> Callable[[Any], Awaitable[CheckOutcome]]:
    """Wraps a full check: quick mode reads the evidence instead, and a full pass is recorded."""

    async def run(workspace: Any) -> CheckOutcome:
        """Runs the check in the mode the showcase was started in."""
        del workspace
        if is_quick():
            return read_evidence(check_id)
        outcome = await full()
        _RECORDS[check_id] = {"status": PASS, "key_number": outcome.key_number, "numbers": outcome.evidence}
        write_evidence()
        return outcome

    return run


def get_checks() -> list[CheckDefinition]:
    """Returns the three part c checks."""
    return [
        CheckDefinition(
            name="23c-1 a complaint in the middle of the day is answered the same day",
            kind="normal",
            proves="A mule that first moved today is judged by its live score; the disputed money is held and the "
            "case is in the analyst's queue hours before the day closes.",
            run=checked("23c-1", full_c1),
            likely_cause="The account was not scored before the complaint, or its live score was not read.",
            where_to_look="features/live_account_risk.py, features/live_risk_store.py (read_newest_risk)",
            part="c",
        ),
        CheckDefinition(
            name="23c-2 the same day with the switch off",
            kind="negative",
            proves="Without live account risk nothing changed: the account is skipped as no_prior_day_score and no "
            "case is opened.",
            run=checked("23c-2", full_c2),
            likely_cause="A live score is written or read although the switch is off.",
            where_to_look="decisions/action_cases.py, decisions/trace_worker.py (build_trace_desk)",
            part="c",
        ),
        CheckDefinition(
            name="23c-3 payment decisions keep their latency budgets beside live scoring",
            kind="consistency",
            proves="The pre-registered benchmark, run on the author's laptop with live scoring busy on the same "
            "Postgres, Redis and Triton, stays under 100 ms per decision and 50 ms for features.",
            run=check_latency,
            likely_cause="Live scoring takes too much of Redis, Triton or the processor.",
            where_to_look="benchmarks/live_risk_latency.py, reports/latency/level_23_live_account_risk.json",
            part="c",
        ),
    ]
