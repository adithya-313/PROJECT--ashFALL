# File: showcase/level_19.py
# Purpose: Level 19 showcase: payment decisions served by the model, with the rules as the fallback.
"""
WHAT: Level 19 answers every payment decision from the frozen payment model (through Triton) and falls back to the
rules when the model cannot answer. This showcase has two modes. FULL mode (on the laptop, with the compose stack
up) starts a private live stack, runs a tiny live world through the container API and records its numbers in
reports/showcase/level_19/laptop_evidence.json. QUICK mode (CI, no Triton) runs check 7 for real and verifies that
the committed laptop evidence is complete, passed, and still matches the files it was made from.

WHY: The model path needs Triton, which CI does not have. The laptop run is the proof; the CI run keeps the proof
attached to the code and reports it was made from. Every check about the model path fails when no decision was
actually scored by the model, so an empty run can never pass.
"""

from __future__ import annotations

from typing import Any

from core.config import config
from showcase import level_19_checks as c
from showcase.framework import CheckDefinition
from showcase.isolation import get_showcase_database_url
from showcase.level_16_support import host_side_redis_url
from showcase.level_19_live import REDIS_DATABASE, SERVICES_THAT_MUST_RUN, running_services
from showcase.preconditions import check_database, check_redis, check_tcp_port

LEVEL_NUMBER = 19
LEVEL_TITLE = "Payment decisions served by the model, with the rules as fallback (SIMULATED)"
NEEDS_DATABASE = True

WHAT_YOU_SAW = (
    "Level 19's results are SIMULATED. A tiny live world was run through the container API with bank_0 on "
    "models_with_fallback: the frozen payment model answered through Triton, decisions came back within the "
    "latency budget, the stored score matched the native model on the same feature rows, a stopped Triton moved "
    "decisions to the rules and back, an overload burst did the same, a live bank's hold stopped payments in the "
    "world, and every stage of a decision was timed by spans that cover 90 to 100 percent of it. With no live "
    "pipeline every decision is no_watermark and answered by the rules without error. Quick (CI) runs verify the "
    "laptop's evidence file and run the no-pipeline check for real."
)


async def find_missing_preconditions() -> list[str]:
    """What the current mode needs: Postgres and Redis always; the whole compose stack for the FULL run."""
    problems: list[str] = []
    database_problem = await check_database(get_showcase_database_url(), "docker compose up -d postgres")
    if database_problem is not None:
        problems.append(database_problem)
    redis_problem = check_redis(host_side_redis_url(), "docker compose up -d redis")
    if redis_problem is not None:
        problems.append(redis_problem)
    if c._STATE.get("quick", True):
        return problems
    host, _, port = config.kafka_bootstrap_servers.split(",")[0].partition(":")
    kafka_problem = check_tcp_port(host, int(port or 9092), "Redpanda (Kafka)", "docker compose up -d redpanda")
    if kafka_problem is not None:
        problems.append(kafka_problem)
    triton_problem = check_tcp_port("localhost", 8003, "Triton", "docker compose --profile serving up -d triton")
    if triton_problem is not None:
        problems.append(triton_problem)
    if not problems:
        missing = [name for name in SERVICES_THAT_MUST_RUN if name not in running_services()]
        if missing:
            problems.append(f"compose services not running: {missing} - run: docker compose --profile serving up -d")
        import redis

        client = redis.Redis.from_url(host_side_redis_url().rsplit("/", 1)[0] + f"/{REDIS_DATABASE}")
        if client.dbsize() != 0:
            problems.append(f"Redis database {REDIS_DATABASE} is not empty; the showcase would delete its keys")
    return problems


def get_checks(quick: bool = False) -> list[CheckDefinition]:
    """Returns the seven Level 19 checks. QUICK verifies the laptop evidence for 1 to 6 and runs 7 for real."""
    c._STATE["quick"] = quick

    def d(name: str, kind: str, proves: str, run: Any, cause: str, where: str) -> CheckDefinition:
        """One check definition."""
        return CheckDefinition(name=name, kind=kind, proves=proves, run=run, likely_cause=cause, where_to_look=where)

    return [
        d(
            "19-1 live world: model decisions within the latency budget",
            "normal",
            "A tiny live world runs through the container API; the model scores decisions (the status breakdown and "
            "the model-scored count are shown and the count must be above 0), none fails, and the stored stage "
            "times stay within the latency budget.",
            c.make_check("19-1", c.full_check_1, quick),
            "No decision reached the model (no watermark or an incomplete request), or a stage got slower.",
            "showcase/level_19_checks.py, api/v1/decision_scoring.py, config/evaluation.yaml",
        ),
        d(
            "19-2 stored score equals the native frozen model",
            "consistency",
            "The score_raw stored for logged model decisions equals the native frozen v2 model on the same logged "
            "feature rows, within the tolerance in config/showcase_level_19.yaml.",
            c.make_check("19-2", c.full_check_2, quick),
            "The serving path changed a value or the column order between the log and the model.",
            "decisions/payment_scorer.py, decisions/payment_encoding.py, config/mule_payment_feature_order.yaml",
        ),
        d(
            "19-3 Triton stopped mid-run: decisions continue on the rules",
            "negative",
            "While Triton is stopped every decision still gets an answer from the rules with a counted fallback "
            "reason and no error; after Triton restarts the model answers again.",
            c.make_check("19-3", c.full_check_3, quick),
            "A model error was not turned into a rules answer, or the scorer did not recover.",
            "decisions/payment_scorer.py (decide_payment), api/v1/decision_scoring.py",
        ),
        d(
            "19-4 overload burst: rules, then back to the model",
            "edge",
            "A burst above overload_max_in_flight answers some decisions from the rules with reason overload, "
            "none is refused, and calm requests afterwards are all answered by the model.",
            c.make_check("19-4", c.full_check_4, quick),
            "The in-flight cap does not act, or it never lets go.",
            "decisions/payment_scorer.py (PaymentScorer.score), config/serving_limits.yaml",
        ),
        d(
            "19-5 live hold stops a payment in the world",
            "edge",
            "With bank_0 live, payments the bank answered hold are listed as held by the world and none of them "
            "was executed.",
            c.make_check("19-5", c.full_check_5, quick),
            "The hook's hold answer is not carried out, or no payment reached a hold.",
            "world/bank_connectors.py (make_hook), world/interactive_loop.py",
        ),
        d(
            "19-6 stage spans cover 90 to 100 percent of a decision; p99 with spans within budget",
            "consistency",
            "In the committed container measurement every decision's stage spans cover between the minimum and "
            "maximum share of its measured time (A-077), and the median-of-run p99 is within the budget.",
            c.make_check("19-6", c.full_check_6, quick),
            "Spans were moved, or the measurement was re-run on a different clock.",
            "reports/latency/level_19_decision_with_spans.json, core/decision_spans.py, A-077",
        ),
        d(
            "19-7 no pipeline: every decision is no_watermark, answered by the rules, no error",
            "edge",
            "An in-process run with no live pipeline has no watermark, so every bank_0 decision is no_watermark "
            "and answered by the rules, the model is never called and there is no error.",
            c.check_19_7,
            "A decision reached the model without a watermark, or errored.",
            "api/v1/decision_scoring.py, features/decision_features.py",
        ),
    ]
