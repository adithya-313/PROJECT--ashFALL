# File: showcase/level_19_checks.py
# Purpose: The seven Level 19 checks. FULL mode (the laptop) runs checks 1 to 6 against a live container stack and
#          writes reports/showcase/level_19/laptop_evidence.json; QUICK mode (CI) checks that evidence file and runs
#          check 7 for real.
"""
WHAT: Each check_19_N function is one showcase check. In FULL mode it measures and records its numbers in the
evidence file; in QUICK mode, checks 1 to 6 verify what the laptop recorded (the file exists, parses, the check
passed, and the reports it read still have the recorded sha256), and check 7 runs for real because it needs no
model and no Docker.

WHY: The model path needs Triton, which CI does not have. The laptop run is the proof; the CI run proves that the
proof is still attached to the files it was made from.

ANTI-CHEAT: every check that is about the model path prints its feature-status breakdown (ok, no_watermark,
incomplete_request, error) and its model-scored count, and FAILS when the model-scored count is 0.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import subprocess
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import asyncpg
import httpx
import numpy as np
import orjson
import pyarrow as pa
import yaml
from aiokafka.errors import KafkaConnectionError, UnknownTopicOrPartitionError

from api.v1 import decision_scoring
from api.v1.bank_clients import BankCallError
from api.v1.bank_service import InProcessBankClient
from api.v1.models import DecisionRequest
from core.config_validator import load_yaml
from core.event_clock import ManualClock
from decisions.payment_scorer import PaymentScorer
from showcase.framework import KNOWN_LIMIT, PASS, CheckOutcome, NotRun
from showcase.level_19_live import (
    BANKS,
    TRITON_READY_URL,
    LiveStack,
    compose,
)
from world.bank_connectors import BankTransport, MockBankConnectors, run_world_through_banks
from world.bank_feed import resolve_bank_id
from world.bank_feed_config import load_bank_feed_config
from world.interactive_records import PaymentView, RunnerSettings
from world.interactive_runner import FastRunSettings, prepare_world, run_interactive_world

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = "config/showcase_level_19.yaml"
LATENCY_REPORT = "reports/latency/level_19_decision_with_spans.json"
MODEL_PATH = "serving/model_repository/mule_payment_xgb/1/model.onnx"
STATUSES = ("ok", "no_watermark", "incomplete_request", "error")
PRELOAD_ATTEMPTS = 3
CHECK_IDS = ("19-1", "19-2", "19-3", "19-4", "19-5", "19-6", "19-7")
SCORING_MODES = {"bank_0": "models_with_fallback", "bank_1": "unscored", "bank_2": "unscored"}
LIVE_MODES = {"bank_0": "live", "bank_1": "shadow", "bank_2": "shadow"}

# What the FULL run has recorded so far; the last check writes it to the evidence file.
_RECORDS: dict[str, dict[str, Any]] = {}
_INPUTS: dict[str, str] = {}
_STATE: dict[str, Any] = {}


# ---------------------------------------------------------------------------------------------------------------------
# Settings and small helpers
# ---------------------------------------------------------------------------------------------------------------------


def setting(name: str) -> Any:
    """The value of one showcase setting from config/showcase_level_19.yaml."""
    return load_yaml(REPO_ROOT / CONFIG_PATH)["showcase_level_19"][name]["value"]


def world_settings(name: str) -> FastRunSettings:
    """The tiny world named in the showcase config ("live_world" or "quick_world")."""
    block = setting(name)
    return FastRunSettings(
        block["seed"], block["n_people"], block["n_shops"], block["n_days"], block["range_name"]
    )


def evidence_path() -> Path:
    """The evidence file's path."""
    return REPO_ROOT / setting("evidence_file")


def sha256_of_bytes(data: bytes) -> str:
    """
    The sha256 of file content with Windows line endings turned into Unix ones, so the same committed file gives
    the same digest on the laptop (CRLF working tree) and on the Linux CI runner (LF).
    """
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def sha256_of(relative_path: str) -> str:
    """The line-ending-neutral sha256 of one repository file; a missing file raises."""
    return sha256_of_bytes((REPO_ROOT / relative_path).read_bytes())


def read_input(relative_path: str) -> bytes:
    """Reads a file the checks depend on and remembers its sha256 for the evidence file."""
    data = (REPO_ROOT / relative_path).read_bytes()
    _INPUTS[relative_path] = sha256_of_bytes(data)
    return data


def percentile_99(values: list[float]) -> float:
    """The 99th percentile (linear), the same rule as the latency method."""
    return float(np.percentile(values, 99))


def breakdown_text(statuses: dict[str, int], model_scored: int, total: int) -> str:
    """One line: the status counts and the model-scored count."""
    parts = ", ".join(f"{name} {statuses.get(name, 0)}" for name in STATUSES)
    return f"{parts}; model-scored {model_scored} of {total}"


def require_model_scored(label: str, statuses: dict[str, int], model_scored: int, total: int) -> None:
    """The anti-cheat rule: "0 of 0" and "0 of N" never pass."""
    if total == 0 or model_scored == 0:
        line = breakdown_text(statuses, model_scored, total)
        raise ValueError(f"{label}: no decision was scored by the model ({line})")


def record(check_id: str, status: str, key_number: str, numbers: dict[str, Any]) -> None:
    """Remembers one check's result for the evidence file."""
    _RECORDS[check_id] = {"status": status, "key_number": key_number, "numbers": numbers}


def git_commit() -> str:
    """The full commit hash, with +dirty when the working tree has uncommitted changes."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO_ROOT)
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True, cwd=REPO_ROOT)
    return commit.stdout.strip() + ("+dirty" if status.stdout.strip() else "")


def write_evidence() -> None:
    """Writes the evidence file from everything recorded so far."""
    path = evidence_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "commit": git_commit(),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs_sha256": dict(sorted(_INPUTS.items())),
        "checks": {check_id: _RECORDS[check_id] for check_id in CHECK_IDS if check_id in _RECORDS},
    }
    path.write_bytes(orjson.dumps(document, option=orjson.OPT_INDENT_2))


# ---------------------------------------------------------------------------------------------------------------------
# The live stack and its world (FULL mode)
# ---------------------------------------------------------------------------------------------------------------------


async def get_live() -> dict[str, Any]:
    """
    Starts the live stack, preloads the payee risk and runs the tiny live world through it, once; later checks reuse
    the result. It is all or nothing: when any step fails the stack is removed and nothing is kept, so the next
    check starts again from a clean state instead of finding a half-built one.
    """
    if "report" in _STATE:
        return _STATE
    settings = world_settings("live_world")
    runner = RunnerSettings(fraud_enabled=True)
    run_id = run_interactive_world(settings, runner).result.run_id
    stack = await LiveStack.start(run_id)
    try:
        preload = await preload_payee_risk(stack, settings, runner, run_id)
        report = await run_world_through_banks(
            settings, runner, transports=cast(dict[str, BankTransport], dict(stack.clients)),
            bank_modes=dict(LIVE_MODES), scoring_modes=dict(SCORING_MODES),
        )
        _STATE.update({"stack": stack, "preload": preload, "report": report, "run_id": run_id,
                       "host_url": stack.host_database_url})
        await wait_until_relay_drained(stack)
    except BaseException:
        for name in ("stack", "preload", "report", "run_id", "host_url"):
            _STATE.pop(name, None)
        await stack.stop()
        raise
    return _STATE


async def preload_payee_risk(
    stack: LiveStack, settings: FastRunSettings, runner: RunnerSettings, run_id: str
) -> dict[str, Any]:
    """
    OPERATOR STEP, recorded in the evidence: replays the SAME world (same run id) with bank_0 on models_with_fallback
    and replay_payee_risk_scoring switched on, so the real day-close step writes the payee-risk keys of every day,
    then copies those payee-risk keys, under the same names, into the live stack's Redis. A live run cannot write
    them itself within a day (a day closes by real arrival time plus the allowed lateness), so without this step the
    live model never sees a payee risk.

    Raises: ValueError when the replay's run id differs from the live run id; keys would then belong to another run.
    """
    from features.account_keys import get_default_settings
    from replay import runner as replay_runner
    from replay.pipeline import feed_with_labels
    from showcase.isolation import get_showcase_database_url
    from showcase.level_16_support import RejectingTransport, host_redis_factory, host_side_redis_url
    from world.bank_connectors import load_bank_modes
    from world.replay_recording import record_world_for_replay

    prepared = prepare_world(settings, None)
    modes = load_bank_modes()
    feed_config = load_bank_feed_config()
    accounts = {
        account: resolve_bank_id(ledger.bank_index, feed_config)
        for ledger in prepared.world.ledgers for account in ledger.accounts
    }
    connectors = MockBankConnectors(
        transports={bank: RejectingTransport() for bank in modes}, modes=modes, account_bank_map=accounts,
        clock_start=prepared.plan.clock.start_date, feed_config=feed_config, decision_timeout_seconds=5.0,
        loop=asyncio.get_running_loop(), scoring_modes={bank: "unscored" for bank in modes},
    )
    recorded = record_world_for_replay(settings, runner, connectors)
    replay_run_id = recorded.output.result.run_id
    if replay_run_id != run_id:
        raise ValueError(f"19-5: the replay run id {replay_run_id} differs from the live run id {run_id}")
    copied = {"keys": 0}

    async def copy_keys(context: Any) -> None:
        """Copies every payee-risk key of the replay workspace into the live Redis, name for name."""
        source = host_redis_factory(context.workspace)
        for key in source.scan_iter("*:payee_risk:*"):
            ttl_ms = max(int(source.pttl(key)), 0)
            stack.store.restore(key, ttl_ms, source.dump(key), replace=True)
            copied["keys"] += 1

    saved_mode = decision_scoring.DECISION_SCORING_MODES["bank_0"]
    decision_scoring.DECISION_SCORING_MODES["bank_0"] = "models_with_fallback"
    attempts = 0
    try:
        # A topic the replay has just created is sometimes not yet known to the broker (or the host's connection to
        # it resets). Those two named errors are retried; the replay drops its own workspace each time.
        for attempts in range(1, PRELOAD_ATTEMPTS + 1):
            copied["keys"] = 0
            try:
                await replay_runner.run_replay(
                    recorded, feed_with_labels(recorded), admin_pg=get_showcase_database_url(),
                    base_redis_url=host_side_redis_url(), redis_client_factory=host_redis_factory,
                    decisions_per_event_payment=True, before_drop_hook=copy_keys,
                    account_settings=replace(get_default_settings(), replay_payee_risk_scoring=True),
                )
                break
            except (UnknownTopicOrPartitionError, KafkaConnectionError):
                if attempts == PRELOAD_ATTEMPTS:
                    raise
    finally:
        decision_scoring.DECISION_SCORING_MODES["bank_0"] = saved_mode
    if copied["keys"] == 0:
        raise ValueError("19-5: the replay wrote no payee-risk keys")
    return {"live_run_id": run_id, "replay_run_id": replay_run_id, "payee_risk_keys_copied": copied["keys"],
            "replay_attempts": attempts}


async def real_payee_risk_counts(prefix: str) -> dict[str, int]:
    """
    Counts the bank_0 decisions of the world whose payee_risk input was a real number and those where it was missing,
    by asking the production payee-view function the same question the decision asked (same Redis, same time).
    """
    connection = await asyncpg.connect(_STATE["host_url"])
    try:
        rows = await connection.fetch(
            "SELECT request FROM bank_decision_requests WHERE bank_id = 'bank_0' AND payment_id LIKE $1", prefix + "%")
    finally:
        await connection.close()
    real = missing = 0
    for row in rows:
        request = DecisionRequest.model_validate(orjson.loads(row["request"]))
        view = decision_scoring.payee_view_for_request("bank_0", request, _STATE["stack"].store)
        if math.isnan(view.raw_score):
            missing += 1
        else:
            real += 1
    return {"real": real, "missing": missing}


async def wait_until_relay_drained(stack: LiveStack) -> None:
    """Waits until the outbox relay has published everything, so the pipeline has seen every payment."""
    connection = await asyncpg.connect(stack.host_database_url)
    try:
        previous = -1
        for _ in range(120):
            waiting = await connection.fetchval("SELECT count(*) FROM outbox WHERE processed_at IS NULL")
            if waiting == 0 and previous == 0:
                return
            previous = waiting
            await asyncio.sleep(5)
        raise RuntimeError("the outbox relay did not drain within ten minutes")
    finally:
        await connection.close()


async def bank_0_stats(prefix: str) -> dict[str, Any]:
    """
    The bank_0 decisions whose payment id starts with `prefix`: feature statuses, decision paths with reasons,
    the model-scored count and the stored stage times.
    """
    connection = await asyncpg.connect(_STATE["host_url"])
    try:
        statuses = Counter({
            row["status"]: row["n"] for row in await connection.fetch(
                "SELECT status, count(*) n FROM feature_log WHERE bank_id = 'bank_0' AND payment_id LIKE $1 "
                "GROUP BY 1", prefix + "%")
        })
        paths = {
            f"{row['decision_path']}:{row['fallback_reason']}": row["n"] for row in await connection.fetch(
                "SELECT decision_path, fallback_reason, count(*) n FROM bank_decision_requests "
                "WHERE bank_id = 'bank_0' AND payment_id LIKE $1 GROUP BY 1, 2", prefix + "%")
        }
        scored = await connection.fetchval(
            "SELECT count(*) FROM bank_decision_requests WHERE bank_id = 'bank_0' AND payment_id LIKE $1 "
            "AND score_raw IS NOT NULL", prefix + "%")
        stage_rows = await connection.fetch(
            "SELECT f.stage_times_ms FROM feature_log f JOIN bank_decision_requests d "
            "ON d.bank_id = f.bank_id AND d.payment_id = f.payment_id "
            "WHERE f.bank_id = 'bank_0' AND f.payment_id LIKE $1 AND d.decision_path = 'model' "
            "AND f.stage_times_ms IS NOT NULL", prefix + "%")
    finally:
        await connection.close()
    stages = [orjson.loads(row["stage_times_ms"]) for row in stage_rows]
    return {
        "statuses": dict(statuses),
        "paths": paths,
        "model_scored": int(scored),
        "total": int(sum(paths.values())),
        "stage_times": stages,
    }


async def bank_0_score_summary(prefix: str) -> dict[str, Any]:
    """The highest stored raw score of the world's bank_0 decisions and how many reached the warn and hold cuts."""
    thresholds = load_yaml(REPO_ROOT / "config/decision_thresholds.yaml")
    read_input("config/decision_thresholds.yaml")
    connection = await asyncpg.connect(_STATE["host_url"])
    try:
        row = await connection.fetchrow(
            "SELECT max(score_raw) AS highest, count(*) FILTER (WHERE score_raw >= $2) AS at_warn, "
            "count(*) FILTER (WHERE score_raw >= $3) AS at_hold FROM bank_decision_requests "
            "WHERE bank_id = 'bank_0' AND payment_id LIKE $1", prefix + "%",
            thresholds["warn"]["value"], thresholds["hold"]["value"])
    finally:
        await connection.close()
    return {"highest_raw": row["highest"], "at_or_above_warn": row["at_warn"], "at_or_above_hold": row["at_hold"],
            "warn_cut": thresholds["warn"]["value"], "hold_cut": thresholds["hold"]["value"]}


def synthetic_calls(count: int, tag: str) -> list[tuple[bytes, str]]:
    """
    `count` decision requests (body, idempotency key) between bank_0 accounts of the live world, with fresh
    payment ids that carry the world's run id.
    """
    run_id = _STATE["run_id"]
    settings = world_settings("live_world")
    prepared = prepare_world(settings, None)
    feed_config = load_bank_feed_config()
    account_bank_map = {
        account: resolve_bank_id(ledger.bank_index, feed_config)
        for ledger in prepared.world.ledgers
        for account in ledger.accounts
    }
    person_prefix = next(p for p, kind in feed_config.payee_type_by_account_prefix.items() if kind == "person")
    bank_0_people = sorted(
        account for account, bank in account_bank_map.items() if bank == "bank_0" and account.startswith(person_prefix)
    )
    connectors = MockBankConnectors(
        transports={}, modes=dict(LIVE_MODES), account_bank_map=account_bank_map,
        clock_start=prepared.plan.clock.start_date, feed_config=feed_config, decision_timeout_seconds=5.0,
        loop=asyncio.get_running_loop(), scoring_modes=dict(SCORING_MODES),
    )
    calls = []
    for index in range(count):
        payer = bank_0_people[index % len(bank_0_people)]
        payee = bank_0_people[(index + 1) % len(bank_0_people)]
        view = PaymentView(f"{run_id}-s{tag}-{index:06d}", 60 * 24 * 3 + index, payer, payee, 100000 + index)
        call = connectors.build_decision_request(view)
        calls.append((call.body_bytes, f"showcase-{tag}-{index}"))
    return calls


async def post_calls(calls: list[tuple[bytes, str]], concurrent: bool) -> list[dict[str, Any] | str]:
    """Sends the requests to bank_0; each answer is its response body, or the error code text on a refusal."""
    client = _STATE["stack"].clients["bank_0"]

    async def one(body: bytes, key: str) -> dict[str, Any] | str:
        try:
            outcome = await client.post("/v1/decisions", body, key)
        except BankCallError as error:
            return f"error:{error.status}:{error.code}"
        except httpx.HTTPError as error:
            # The connection itself failed (a burst can exhaust the server's connections): a refusal, counted.
            return f"error:transport:{type(error).__name__}"
        return outcome.body

    if concurrent:
        return list(await asyncio.gather(*(one(body, key) for body, key in calls)))
    return [await one(body, key) for body, key in calls]


def answer_counts(answers: list[dict[str, Any] | str]) -> dict[str, int]:
    """Counts answers as 'path:reason', with refusals counted under their error text."""
    counts: Counter[str] = Counter()
    for answer in answers:
        if isinstance(answer, str):
            counts[answer] += 1
        else:
            counts[f"{answer.get('decision_path')}:{answer.get('fallback_reason')}"] += 1
    return dict(counts)


# ---------------------------------------------------------------------------------------------------------------------
# Checks 1 to 6 (FULL mode)
# ---------------------------------------------------------------------------------------------------------------------


async def full_check_1() -> CheckOutcome:
    """The tiny live world on model decisions, and its server-side latency against the budget."""
    await get_live()
    report = _STATE["report"]
    stats = await bank_0_stats(_STATE["run_id"] + "-p-")
    require_model_scored("19-1", stats["statuses"], stats["model_scored"], stats["total"])
    if report.decision_failures:
        raise ValueError(f"19-1: {len(report.decision_failures)} decisions failed, first {report.decision_failures[0]}")
    budget = load_yaml(REPO_ROOT / "config/evaluation.yaml")["latency"]
    read_input("config/evaluation.yaml")
    before_insert = [
        stage["decision.feature_compute"] + stage["decision.payee_risk_read"] + stage.get("decision.model_scoring", 0.0)
        for stage in stats["stage_times"]
    ]
    features = [stage["decision.feature_compute"] for stage in stats["stage_times"]]
    p99_before_insert = percentile_99(before_insert)
    p99_features = percentile_99(features)
    if p99_before_insert > float(budget["max_ms"]):
        raise ValueError(f"19-1: p99 of the stored stages {p99_before_insert:.2f} ms is over {budget['max_ms']} ms")
    if p99_features > float(budget["feature_computation_max_ms"]):
        raise ValueError(f"19-1: feature p99 {p99_features:.2f} ms is over {budget['feature_computation_max_ms']} ms")
    numbers = {
        "statuses": stats["statuses"], "paths": stats["paths"], "model_scored": stats["model_scored"],
        "decisions": stats["total"], "p99_ms_stored_stages": p99_before_insert, "p99_ms_feature_compute": p99_features,
        "budget_ms": budget["max_ms"], "feature_budget_ms": budget["feature_computation_max_ms"],
        "decision_failures": 0, "pipeline_start_attempts": _STATE["stack"].pipeline_start_attempts,
    }
    line = breakdown_text(stats["statuses"], stats["model_scored"], stats["total"])
    key = f"{line}; stored-stage p99 {p99_before_insert:.1f} ms"
    record("19-1", "PASS", key, numbers)
    return CheckOutcome(key, numbers)


async def full_check_2() -> CheckOutcome:
    """Stored score_raw equals the native frozen v2 model on the logged feature rows."""
    import onnxruntime

    from decisions.payment_encoding import build_matrix, load_payment_feature_order
    from decisions.payment_scorer import DEFAULT_FEATURE_ORDER_PATH
    from features.feature_log import canonical_feature_names

    await get_live()
    stack = _STATE["stack"]
    sample = setting("consistency_sample_rows")
    tolerance = setting("consistency_tolerance")
    connection = await asyncpg.connect(_STATE["host_url"])
    try:
        rows = await connection.fetch(
            "SELECT f.feature_values, d.score_raw, d.request FROM feature_log f JOIN bank_decision_requests d "
            "ON d.bank_id = f.bank_id AND d.payment_id = f.payment_id "
            "WHERE f.bank_id = 'bank_0' AND d.decision_path = 'model' AND f.payment_id LIKE $1 "
            "ORDER BY f.payment_id LIMIT $2", _STATE["run_id"] + "-p-%", sample)
    finally:
        await connection.close()
    stats = await bank_0_stats(_STATE["run_id"] + "-p-")
    require_model_scored("19-2", stats["statuses"], len(rows), len(rows))
    order = load_payment_feature_order(DEFAULT_FEATURE_ORDER_PATH)
    read_input("config/mule_payment_feature_order.yaml")
    names = canonical_feature_names()
    logged = [dict(zip(names, orjson.loads(row["feature_values"]), strict=True)) for row in rows]
    # payee_risk is not in the feature log: it comes from the payee view, which the production function gives back.
    payee_risk = []
    for row in rows:
        request = DecisionRequest.model_validate(orjson.loads(row["request"]))
        raw = decision_scoring.payee_view_for_request("bank_0", request, stack.store).raw_score
        payee_risk.append(None if math.isnan(raw) else raw)
    table = pa.table({
        name: pa.array(payee_risk if name == "payee_risk" else [values[name] for values in logged])
        for name in order["features"]
    })
    encodings = {name: list(values) for name, values in order["categorical_encodings"].items()}
    matrix = build_matrix(table, tuple(order["features"]), encodings)
    session = onnxruntime.InferenceSession(str(REPO_ROOT / MODEL_PATH), providers=["CPUExecutionProvider"])
    native = [float(p[1]) for p in session.run(["probabilities"], {"input": np.asarray(matrix, dtype=np.float32)})[0]]
    stored = [float(row["score_raw"]) for row in rows]
    worst = max(abs(a - b) for a, b in zip(stored, native, strict=True))
    if worst > tolerance:
        raise ValueError(f"19-2: stored and native scores differ by up to {worst:.3e}, above {tolerance}")
    numbers = {
        "rows_compared": len(rows), "max_abs_difference": worst, "tolerance": tolerance,
        "statuses": stats["statuses"], "model_scored": len(rows),
        "rows_with_real_payee_risk": sum(value is not None for value in payee_risk),
    }
    key = (f"{len(rows)} model-scored rows ({numbers['rows_with_real_payee_risk']} with a real payee_risk) "
           f"re-scored natively; max difference {worst:.2e}")
    record("19-2", "PASS", key, numbers)
    return CheckOutcome(key, numbers)


async def full_check_3() -> CheckOutcome:
    """Triton stopped mid-run: decisions continue on the rules, with their reasons counted."""
    await get_live()
    stack = _STATE["stack"]
    before = answer_counts(await post_calls(synthetic_calls(10, "pre"), concurrent=False))
    model_before = before.get("model:None", 0)
    if model_before == 0:
        raise ValueError(f"19-3: no model answer before the outage ({before})")
    compose(stack.override, "stop", "triton")
    try:
        outage = answer_counts(await post_calls(synthetic_calls(setting("outage_requests"), "out"), concurrent=False))
    finally:
        compose(stack.override, "start", "triton")
    await _wait_for_triton()
    after = answer_counts(await post_calls(synthetic_calls(10, "post"), concurrent=False))
    errors = {key: n for key, n in outage.items() if key.startswith("error") or key.startswith("model:")}
    if errors:
        raise ValueError(f"19-3: during the outage, answers other than rules fallbacks: {errors}")
    if sum(outage.values()) != setting("outage_requests"):
        raise ValueError(f"19-3: {sum(outage.values())} answers for {setting('outage_requests')} requests")
    model_after = after.get("model:None", 0)
    if model_after == 0:
        raise ValueError(f"19-3: the model did not come back after Triton restarted ({after})")
    numbers = {"before": before, "during_outage_by_reason": outage, "after_restart": after,
               "model_scored_before": model_before, "model_scored_after": model_after}
    key = f"outage {outage}; model before {model_before}, after restart {model_after}"
    record("19-3", "PASS", key, numbers)
    return CheckOutcome(key, numbers)


async def _wait_for_triton() -> None:
    """Waits until Triton answers again, and a little longer for the API's connection to recover."""
    async with httpx.AsyncClient() as client:
        for _ in range(60):
            try:
                if (await client.get(TRITON_READY_URL)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2)
    raise RuntimeError("Triton did not come back within two minutes")


async def full_check_4() -> CheckOutcome:
    """
    Bursts through the full decision path at 1, 2 and 4 times the in-flight cap: some decisions fall to the rules,
    and the model resumes after every burst. If the API itself drops connections at the largest burst, that is the
    documented KNOWN LIMIT of A-078 (capacity belongs to Level 24); any other shortfall is a FAIL.

    Measured (A-077): under real bursts the model timeout and the registry fire before the scorer's overload cap, so
    this check verifies graceful fallback and recovery, not the cap (the cap is proven by the scorer's unit tests).
    """
    await get_live()
    cap = load_yaml(REPO_ROOT / "config/serving_limits.yaml")["overload_max_in_flight"]["value"]
    read_input("config/serving_limits.yaml")
    bursts: dict[str, dict[str, int]] = {}
    recovery: dict[str, int] = {}
    errors_by_burst: dict[str, int] = {}
    for multiple in setting("burst_multiples"):
        size = cap * multiple
        burst = answer_counts(await post_calls(synthetic_calls(size, f"burst{size}"), concurrent=True))
        await asyncio.sleep(2)
        after = answer_counts(await post_calls(synthetic_calls(10, f"calm{size}"), concurrent=False))
        bursts[str(size)] = burst
        recovery[str(size)] = after.get("model:None", 0)
        errors_by_burst[str(size)] = sum(n for key, n in burst.items() if key.startswith("error"))
        if sum(burst.values()) != size:
            raise ValueError(f"19-4: {sum(burst.values())} answers for {size} requests")
        if recovery[str(size)] == 0:
            raise ValueError(f"19-4: the model did not resume after the burst of {size} ({after})")
    rules_total = sum(n for burst in bursts.values() for key, n in burst.items() if key.startswith("rules:"))
    if rules_total == 0:
        raise ValueError(f"19-4: no decision in any burst fell back to the rules ({bursts})")
    largest = str(cap * max(setting("burst_multiples")))
    numbers = {
        "cap": cap, "bursts": bursts, "errors_by_burst": errors_by_burst, "model_scored_after_burst": recovery,
        "rules_decisions_total": rules_total, "largest_burst": int(largest),
        "transport_errors_at_largest_burst": errors_by_burst[largest],
    }
    summary = (f"bursts {bursts}; errors by burst {errors_by_burst}; "
               f"model-scored after each burst {recovery}")
    if errors_by_burst[largest] > 0:
        numbers["limit"] = "A-078"
        key = f"KNOWN LIMIT (A-078): the API dropped {errors_by_burst[largest]} of {largest} connections; {summary}"
        record("19-4", KNOWN_LIMIT, key, numbers)
        return CheckOutcome(key, numbers, status=KNOWN_LIMIT)
    key = f"no errors; {summary}"
    record("19-4", PASS, key, numbers)
    return CheckOutcome(key, numbers)


async def full_check_5() -> CheckOutcome:
    """
    A live bank's hold stops a payment in the world: the held payments never happened. The payee-risk history was
    preloaded from a replay of the same world (run ids equal), so the live decisions see real payee risks.
    """
    await get_live()
    report = _STATE["report"]
    preload = _STATE["preload"]
    stats = await bank_0_stats(_STATE["run_id"] + "-p-")
    require_model_scored("19-5", stats["statuses"], stats["model_scored"], stats["total"])
    scores = await bank_0_score_summary(_STATE["run_id"] + "-p-")
    payee_inputs = await real_payee_risk_counts(_STATE["run_id"] + "-p-")
    if payee_inputs["real"] == 0:
        raise ValueError(f"19-5: no live decision saw a real payee_risk ({payee_inputs}; preload {preload})")
    result = report.output.result
    held_ids = {view.planned_payment_id for view in result.held_payments}
    executed_ids = set(result.planned_payment_ids)
    if report.live_holds == 0:
        numbers = {"limit": "A-078", "live_holds": 0, "payee_risk_inputs": payee_inputs, "preload": preload,
                   "scores": scores, "statuses": stats["statuses"], "model_scored": stats["model_scored"],
                   "decisions": stats["total"]}
        if scores["highest_raw"] >= scores["hold_cut"]:
            raise ValueError(f"19-5: a score reached the hold cut but no payment was held ({numbers})")
        key = (f"KNOWN LIMIT (A-078): preload gave a real payee_risk to {payee_inputs['real']} of {stats['total']} "
               f"decisions; max raw score {scores['highest_raw']} < hold cut {scores['hold_cut']}; 0 holds")
        record("19-5", KNOWN_LIMIT, key, numbers)
        return CheckOutcome(key, numbers, status=KNOWN_LIMIT)
    if not held_ids:
        raise ValueError("19-5: the bank answered hold but the world lists no held payment")
    leaked = sorted(held_ids & executed_ids)
    if leaked:
        raise ValueError(f"19-5: held payments were executed anyway: {leaked[:3]}")
    numbers = {"live_holds": report.live_holds, "live_warnings": report.live_warnings,
               "held_payments": len(held_ids), "held_that_executed": 0, "payee_risk_inputs": payee_inputs,
               "preload": preload, "scores": scores,
               "statuses": stats["statuses"], "model_scored": stats["model_scored"]}
    key = (f"preload {preload['payee_risk_keys_copied']} keys (run id {preload['replay_run_id']}); "
           f"{payee_inputs['real']} decisions with a real payee_risk; {report.live_holds} holds, "
           f"{len(held_ids)} held payments, none executed; model-scored {stats['model_scored']}")
    record("19-5", PASS, key, numbers)
    return CheckOutcome(key, numbers)


async def full_check_6() -> CheckOutcome:
    """Stage spans cover 90 to 100 percent of the measured time, and p99 with spans stays within the budget."""
    report = orjson.loads(read_input(LATENCY_REPORT))
    budget = load_yaml(REPO_ROOT / "config/evaluation.yaml")["latency"]
    read_input("config/evaluation.yaml")
    models = report["models"]
    require_model_scored("19-6", models["feature_statuses"], models["model_scored"], sum(models["paths"].values()))
    coverage = models["span_coverage"]
    low, high = setting("span_coverage_min"), setting("span_coverage_max")
    if coverage["min"] < low or coverage["max"] > high:
        raise ValueError(
            f"19-6: span coverage runs from {coverage['min']:.4f} to {coverage['max']:.4f}, outside {low} to {high}"
        )
    medians = report["medians_of_run_p99_ms"]
    decision_limit = float(budget["max_ms"])
    feature_limit = float(budget["feature_computation_max_ms"])
    if medians["decision"] > decision_limit or medians["feature_compute"] > feature_limit:
        raise ValueError(
            f"19-6: p99 {medians['decision']:.2f} / {medians['feature_compute']:.2f} ms is over the budget"
        )
    numbers = {"coverage_min": coverage["min"], "coverage_median": coverage["p50"], "coverage_max": coverage["max"],
               "decision_median_p99_ms": medians["decision"], "feature_median_p99_ms": medians["feature_compute"],
               "budget_ms": budget["max_ms"], "feature_budget_ms": budget["feature_computation_max_ms"],
               "statuses": models["feature_statuses"], "model_scored": models["model_scored"]}
    key = (f"coverage {coverage['min']:.4f} to {coverage['max']:.4f}; p99 {medians['decision']:.1f} ms "
           f"(budget {budget['max_ms']}); model-scored {models['model_scored']}")
    record("19-6", "PASS", key, numbers)
    return CheckOutcome(key, numbers)


# ---------------------------------------------------------------------------------------------------------------------
# Check 7 (both modes) and the quick-mode evidence checks
# ---------------------------------------------------------------------------------------------------------------------


class UncalledScorer:
    """A scorer that must never be asked: with no watermark every decision answers from the rules."""

    def __init__(self) -> None:
        order = yaml.safe_load((REPO_ROOT / "config/mule_payment_feature_order.yaml").read_text(encoding="utf-8"))
        self.feature_names = tuple(order["features"])
        self.categorical_encodings = {name: list(values) for name, values in order["categorical_encodings"].items()}
        self.enforces_latency_limits = False
        self.calls = 0

    async def score(self, matrix: Any) -> list[float]:
        """Counts the call and refuses it."""
        self.calls += 1
        raise AssertionError("the model was asked although the bank has no watermark")


async def check_19_7(workspace: Any) -> CheckOutcome:
    """An in-process run with no pipeline: every decision is no_watermark, answered by the rules, with no error."""
    import redis

    from showcase.level_14_support_c import START_TIME, workspace_bank_env
    from showcase.level_16_support import host_side_redis_url

    database = setting("no_pipeline_redis_db")
    store = redis.Redis.from_url(host_side_redis_url().rsplit("/", 1)[0] + f"/{database}")
    if store.dbsize() != 0:
        raise NotRun(f"Redis database {database} is not empty, so a watermark might exist")
    settings = world_settings("quick_world")
    # The bank role may not create tables, so the owner makes the daily partitions first, as the tests do.
    start_date = prepare_world(settings, None).plan.clock.start_date
    await workspace.connection.execute(
        "SELECT create_feature_log_partition(d::date) FROM generate_series($1::date, $2::date, interval '1 day') AS d",
        start_date - timedelta(days=1), start_date + timedelta(days=settings.n_days + 2),
    )
    scorer = UncalledScorer()
    saved_mode = decision_scoring.DECISION_SCORING_MODES["bank_0"]
    decision_scoring.DECISION_SCORING_MODES["bank_0"] = "models_with_fallback"
    try:
        async with workspace_bank_env(workspace) as (_keys, clock, pool):
            transports = {
                bank: InProcessBankClient(
                    pool=pool, bank_id=bank, clock=clock, redis_client=store,
                    decision_clock=ManualClock(START_TIME),
                    payment_scorer=cast(PaymentScorer, scorer) if bank == "bank_0" else None,
                )
                for bank in BANKS
            }
            report = await run_world_through_banks(
                settings,
                RunnerSettings(fraud_enabled=True),
                transports=cast(dict[str, BankTransport], dict(transports)),
                scoring_modes=dict(SCORING_MODES),
            )
        statuses = Counter({
            row["status"]: row["n"] for row in await workspace.connection.fetch(
                "SELECT status, count(*) n FROM feature_log WHERE bank_id = 'bank_0' GROUP BY 1")
        })
        paths = {
            f"{row['decision_path']}:{row['fallback_reason']}": row["n"] for row in await workspace.connection.fetch(
                "SELECT decision_path, fallback_reason, count(*) n FROM bank_decision_requests "
                "WHERE bank_id = 'bank_0' GROUP BY 1, 2")
        }
    finally:
        decision_scoring.DECISION_SCORING_MODES["bank_0"] = saved_mode
        store.close()
    total = sum(paths.values())
    if report.decision_failures:
        raise ValueError(f"19-7: {len(report.decision_failures)} decisions failed, first {report.decision_failures[0]}")
    if total == 0:
        raise ValueError("19-7: bank_0 made no decision, so the check proves nothing")
    if set(statuses) != {"no_watermark"} or paths != {"rules:no_watermark": total}:
        raise ValueError(f"19-7: expected every decision no_watermark on the rules, got {dict(statuses)} / {paths}")
    if scorer.calls != 0:
        raise ValueError(f"19-7: the model was asked {scorer.calls} times")
    numbers = {"statuses": dict(statuses), "paths": paths, "decisions": total, "model_calls": 0, "errors": 0}
    key = f"{total} of {total} decisions no_watermark, all answered by the rules, 0 errors, 0 model calls"
    record("19-7", "PASS", key, numbers)
    if not _STATE.get("quick", True):
        write_evidence()
    return CheckOutcome(key, numbers)


KNOWN_LIMIT_CHECKS = ("19-4", "19-5")


def known_limit_problem(check_id: str, entry: dict[str, Any]) -> str | None:
    """
    Why a recorded KNOWN LIMIT is not acceptable, or None when it is (A-078). Only 19-4 and 19-5 may be a known limit,
    and only when the evidence carries the A-078 numbers.
    """
    if check_id not in KNOWN_LIMIT_CHECKS:
        return f"KNOWN LIMIT is not allowed for check {check_id}"
    numbers = entry.get("numbers", {})
    if numbers.get("limit") != "A-078":
        return "the record does not carry the A-078 marker"
    if check_id == "19-4":
        bursts, recovery = numbers.get("bursts"), numbers.get("model_scored_after_burst")
        errors = numbers.get("transport_errors_at_largest_burst")
        if not isinstance(bursts, dict) or len(bursts) < 3 or not isinstance(recovery, dict):
            return "19-4 lacks the burst counts"
        if not isinstance(errors, int) or errors <= 0:
            return "19-4 records no dropped connections, so it is not the A-078 limit"
        if any(count <= 0 for count in recovery.values()):
            return "19-4 records a burst after which the model did not resume"
        return None
    inputs, scores, preload = numbers.get("payee_risk_inputs"), numbers.get("scores"), numbers.get("preload")
    if not isinstance(inputs, dict) or not isinstance(scores, dict) or not isinstance(preload, dict):
        return "19-5 lacks the payee-risk, score or preload numbers"
    if numbers.get("live_holds") != 0 or inputs.get("real", 0) <= 0:
        return "19-5 does not record zero holds with a preloaded payee risk"
    if preload.get("live_run_id") != preload.get("replay_run_id"):
        return "19-5's replay and live run ids differ"
    if not scores.get("highest_raw", 1.0) < scores.get("hold_cut", 0.0):
        return "19-5's highest raw score is not below the hold cut"
    return None


def verify_evidence(check_id: str) -> CheckOutcome:
    """
    QUICK mode, checks 1 to 6: the laptop evidence file must exist, parse, hold this check as PASS (or, for 19-4 and
    19-5 only, as a KNOWN LIMIT with its A-078 numbers), hold no FAIL anywhere, and every input it read must still
    have the recorded sha256. A-078 must exist in the amendments.
    """
    path = evidence_path()
    if not path.is_file():
        raise ValueError(f"{path} does not exist; run the FULL showcase on the laptop and commit it")
    document = orjson.loads(path.read_bytes())
    entry = document["checks"].get(check_id)
    if entry is None:
        raise ValueError(f"{path} has no record of check {check_id}")
    bad = {}
    for name, record_ in document["checks"].items():
        if record_["status"] == PASS:
            continue
        problem = known_limit_problem(name, record_) if record_["status"] == KNOWN_LIMIT else "not a pass"
        if problem is not None:
            bad[name] = f"{record_['status']}: {problem}"
    if bad:
        raise ValueError(f"the laptop evidence records checks that are not acceptable: {bad}")
    if "## A-078" not in (REPO_ROOT / "docs/research/amendments.md").read_text(encoding="utf-8"):
        if any(r["status"] == KNOWN_LIMIT for r in document["checks"].values()):
            raise ValueError("the evidence records a KNOWN LIMIT but docs/research/amendments.md has no A-078")
    changed = [name for name, digest in document["inputs_sha256"].items() if sha256_of(name) != digest]
    if changed:
        raise ValueError(f"inputs changed since the laptop run recorded them: {changed}")
    key = f"laptop evidence ({document['commit'][:12]}): {entry['key_number']}"
    return CheckOutcome(key, {"verified_from": path.name, **entry}, status=entry["status"])


def make_check(check_id: str, full: Any, quick: bool) -> Any:
    """The check function for one id: FULL measures, QUICK verifies the laptop evidence."""

    async def run(workspace: Any) -> CheckOutcome:
        try:
            if quick:
                return verify_evidence(check_id)
            return await full()
        except (ValueError, RuntimeError, KeyError) as error:
            record(check_id, "FAIL", str(error), {})
            raise

    return run


async def teardown() -> None:
    """Removes the live stack, if this run started one."""
    stack = _STATE.pop("stack", None)
    if stack is not None:
        await stack.stop()
