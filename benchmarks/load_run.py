# File: benchmarks/load_run.py
# Purpose: Loads the whole live plant three times, each time with one part more, and writes one report (Level 24b).
"""
The question
    How many payments per second can the plant decide within its budget, and what does each part of it cost?

How it is answered
    The same load is sent three times to the same plant (config/load_test.yaml, "configurations"):
        decisions_alone                 only the API with its model, registry, database and Redis
        with_pipeline_and_day_close     plus the pipeline script, which takes in the events and closes a day
        with_tracer_and_live_scoring    plus the money tracer and live account risk, with complaints coming in
    The difference between two of them is the cost of the part that was added.

    k6 plays the banks (benchmarks/k6/live_plant.js). Its requests arrive at a fixed pace, so a slow server cannot
    slow the test down and look healthy.

When a step counts as reached
    All of these must be true, see judge_step:
    - every request was sent on time and got an answer;
    - the model made at least 99 of 100 decisions. The rules answer faster and would flatter the time;
    - 99 of 100 answers came within the budget of config/evaluation.yaml, 100 ms.
    The time is the one k6 measured. It contains the way through Docker's network, so it is a little longer than the
    server's own time, for which the budget was set. A step that passes here passes there as well.
    The peak is the highest step that was reached with every lower step reached too.

At the end the same payments are sent without HTTP, to compare the two ways and to measure what row-level security costs
(benchmarks/in_process_mode.py). That part gives a pace and no waiting time, so it stands apart in the report.

How to run, on the author's laptop with the services up:
    py -3.12 -m benchmarks.load_run            all three configurations, about 20 minutes
    py -3.12 -m benchmarks.load_run --short    one step per configuration, for a first look. Writes no report
It writes reports/loadtest/level_24b_load.json and the charts beside it (benchmarks/load_charts.py).
"""

from __future__ import annotations

import argparse
import asyncio
import platform
import re
import secrets
import subprocess
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

import orjson

from api.v1.bank_clients import SignedHttpBankClient
from api.v1.signing import SIGNATURE_SCHEME
from benchmarks.decision_latency import load_latency_budget
from benchmarks.load_charts import save_charts
from core.config_validator import load_yaml
from features.account_keys import get_default_settings
from features.account_summaries import IST

__all__ = ["ANSWER_KINDS", "Plant", "judge_step", "load_plan", "main", "measure", "peak_rate", "read_part"]

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAN_PATH = REPO_ROOT / "config" / "load_test.yaml"
REPORT_PATH = REPO_ROOT / "reports" / "loadtest" / "level_24b_load.json"
#: The configurations measured so far. A run takes half an hour; when it breaks near its end, this file still says why.
#: It is never shown as a result: the pages and the showcase only read REPORT_PATH.
UNFINISHED_PATH = REPO_ROOT / "reports" / "loadtest" / "level_24b_load_unfinished.json"

#: Every way a decision can end. k6 counts them one by one, and "other" catches a word that is missing here.
ANSWER_KINDS = (
    "model", "rules_overload", "rules_timeout", "rules_model_error", "rules_incomplete_request", "rules_no_watermark",
    "rules_feature_error", "rules_payee_risk_error", "rules_encoding_error", "lost", "other",
)


class Plant(Protocol):
    """What the load run needs from a live plant. showcase/level_24_plant.py is the one on the laptop."""

    api_url_for_k6: str
    prometheus_url: str

    @property
    def run_id(self) -> str: ...
    @property
    def bank_client(self) -> SignedHttpBankClient: ...
    def bank_access(self) -> dict[str, str]: ...
    async def use_configuration(self, *, pipeline: bool, live_facts: bool) -> None: ...
    async def run_k6(self, settings: dict[str, Any]) -> dict[str, Any]: ...
    async def compare_ways(self, payments_per_second: int) -> dict[str, Any]: ...
    async def memory_mib(self) -> dict[str, float]: ...
    async def fetch(self, query: str, *arguments: Any) -> list[dict[str, Any]]: ...
    def pipeline_running(self) -> bool: ...
    def pipeline_output(self) -> str: ...
    def now(self) -> datetime: ...
    async def stop(self) -> None: ...


def load_plan(path: Path = PLAN_PATH) -> tuple[dict[str, Any], dict[str, dict[str, bool]], float]:
    """Reads the plan for k6, the configurations and the smallest share the model has to decide."""
    settings = load_yaml(path)
    plan = {name: entry["value"] for name, entry in settings["plan"].items()}
    return plan, settings["configurations"]["value"], settings["judgement"]["model_share_min"]["value"]


def shortened(plan: dict[str, Any]) -> dict[str, Any]:
    """The plan of --short: only the festival peak, for 20 seconds, and a short time beyond."""
    return {**plan, "step_rates": plan["step_rates"][:1], "step_seconds": 20, "beyond_seconds": 10, "ramp_seconds": 5}


def read_part(summary: dict[str, Any], part: str) -> dict[str, Any]:
    """
    Collects the numbers of one part of a run, for example "step_8", from k6's summary.

    k6 names a number of one part like this: decision_ms{scenario:step_8}. A number that never occurred is missing
    there and becomes 0. Without any answer there is no time, and the times are None.
    """
    metrics = summary["metrics"]

    def values(name: str) -> dict[str, float]:
        """The numbers behind one metric name, or nothing."""
        found: dict[str, float] = metrics.get(name, {}).get("values", {})
        return found

    answers = {
        kind: int(values(f"decision_answers{{scenario:{part},kind:{kind}}}").get("count", 0)) for kind in ANSWER_KINDS
    }
    times = values(f"decision_ms{{scenario:{part}}}")
    answered = times.get("count", 0) > 0
    return {
        "requests": sum(answers.values()),
        "not_sent_in_time": int(values(f"dropped_iterations{{scenario:{part}}}").get("count", 0)),
        "answers": {kind: count for kind, count in answers.items() if count > 0},
        "p50_ms": round(times["med"], 1) if answered else None,
        "p99_ms": round(times["p(99)"], 1) if answered else None,
        "max_ms": round(times["max"], 1) if answered else None,
    }


def judge_step(numbers: dict[str, Any], budget_ms: float, model_share_min: float) -> list[str]:
    """
    Returns the reasons why a step was not reached. An empty list means that it was.

    Example: 960 requests, 950 by the model, 10 by the rules, p99 88 ms, budget 100 ms
        -> ["the model decided 98.96 % of the payments, 99.00 % are needed"]
    """
    if numbers["requests"] == 0:
        return ["no request was sent"]
    reasons = []
    if numbers["not_sent_in_time"] > 0:
        reasons.append(f"{numbers['not_sent_in_time']} requests could not be sent in time")
    lost = numbers["answers"].get("lost", 0)
    if lost > 0:
        reasons.append(f"{lost} requests got no answer")
    model_share = numbers["answers"].get("model", 0) / numbers["requests"]
    if model_share < model_share_min:
        reasons.append(f"the model decided {model_share:.2%} of the payments, {model_share_min:.2%} are needed")
    if numbers["p99_ms"] is None or numbers["p99_ms"] > budget_ms:
        reasons.append(f"p99 is {numbers['p99_ms']} ms, the budget is {budget_ms} ms")
    return reasons


def peak_rate(steps: dict[int, list[str]]) -> int | None:
    """
    The highest rate that was reached with every lower rate reached too, or None when not even the first was.
    Example: 4 and 8 reached, 16 not, 32 reached by luck -> 8.
    """
    peak = None
    for rate in sorted(steps):
        if steps[rate]:
            break
        peak = rate
    return peak


def day_the_pipeline_closes(now: datetime) -> date:
    """
    The newest finished day that the pipeline is allowed to close: events may arrive one full day late
    (allowed_lateness_seconds in config/account_features.yaml), so that is never yesterday.
    Example: on 27 December, 03:10 Indian time, it is 25 December. Its last late event could come on the 26th.
    """
    lateness = timedelta(seconds=get_default_settings().allowed_lateness_seconds)
    return (now.astimezone(IST) - lateness).date() - timedelta(days=1)


async def fill_an_earlier_day(plant: Plant, accounts: int) -> None:
    """
    Sends one payment per account, dated noon of the day that the pipeline will close. Without them the day close
    would find no accounts, and "plus day close" would cost nothing. Both banks' sides are bank_0's here.
    """
    noon = datetime.combine(day_the_pipeline_closes(plant.now()), time(12), tzinfo=IST).isoformat()
    for number in range(accounts):
        payment = {
            "payment_id": f"{plant.run_id}-day-{number}", "event_time": noon, "amount_paise": 50_000,
            "sender_bank_id": "bank_0", "receiver_bank_id": "bank_0", "counterparty_bank_id": "bank_0",
            "status": "success", "payee_type": "person", "channel": "upi_app",
        }
        for side, account in (("debit", number), ("credit", (number + 1) % accounts)):
            body = {**payment, "side": side, "account_id": f"acc_load_{account}", "balance_after_paise": 1_000_000}
            # post raises BankCallError when the API refuses.
            await plant.bank_client.post("/v1/transactions", orjson.dumps(body), f"{payment['payment_id']}-{side}")
    # The day close goes by when a payment ARRIVED, and these arrived now. The column arrival_time exists for replayed
    # days: where it is filled, it counts instead of the clock.
    await plant.fetch(
        "UPDATE transactions SET arrival_time = event_time WHERE payment_id LIKE $1 RETURNING id",
        f"{plant.run_id}-day-%",
    )


async def read_live_facts(plant: Plant, started: datetime) -> dict[str, Any]:
    """
    What the pipeline and the tracer did since `started`, from the database and the pipeline's own output. The database
    is the plant's own, so everything in it belongs to this run.
    """
    traces = await plant.fetch(
        "SELECT status, count(*) AS number FROM traces WHERE created_at >= $1 GROUP BY status", started
    )
    counted = await plant.fetch(
        "SELECT (SELECT count(*) FROM bank_complaints WHERE created_at >= $1) AS complaints, "
        "(SELECT count(*) FROM actions WHERE starts_at >= $1) AS actions, "
        "(SELECT count(*) FROM transactions WHERE created_at >= $1) AS transaction_sides, "
        "(SELECT count(*) FROM decisions WHERE created_at >= $1 AND risk_source = 'live') AS decisions_on_a_live_score",
        started,
    )
    output = plant.pipeline_output()
    # Lines like: day close run ... bank bank_0 at ...: 240 accounts, 240 snapshots written, ...
    closed = [int(number) for number in re.findall(r"day close run .*?: (\d+) accounts", output)]
    # Lines like: live account risk for run ... bank bank_0: 18 accounts scored
    scored = [int(number) for number in re.findall(r"live account risk for run .*?: (\d+) accounts scored", output)]
    return {
        "traces": {row["status"]: row["number"] for row in traces},
        **counted[0],
        "days_closed": len(closed),
        "accounts_in_closed_days": sum(closed),
        "live_scoring_rounds": len(scored),
        "live_scores_written": sum(scored),
    }


async def measure(
    plant: Plant, name: str, configuration: dict[str, bool], plan: dict[str, Any], model_share_min: float
) -> dict[str, Any]:
    """Switches the plant to one configuration, loads it, and returns its part of the report."""
    await plant.use_configuration(**configuration)
    settings = {
        "plan": plan, "run_id": plant.run_id, "api_url": plant.api_url_for_k6, "signature_scheme": SIGNATURE_SCHEME,
        "answer_kinds": list(ANSWER_KINDS), "feed": configuration["pipeline"],
        "complaints": configuration["live_facts"], **plant.bank_access(),
    }
    started = plant.now()
    summary = await plant.run_k6(settings)
    ended = plant.now()
    if configuration["pipeline"] and not plant.pipeline_running():
        raise RuntimeError(f"{name}: the pipeline stopped during the load: {plant.pipeline_output()[-2000:]}")

    budget_ms = float(load_latency_budget()["max_ms"])
    steps, reasons = {}, {}
    for rate in plan["step_rates"]:
        steps[str(rate)] = read_part(summary, f"step_{rate}")
        reasons[rate] = judge_step(steps[str(rate)], budget_ms, model_share_min)
        steps[str(rate)]["not_reached_because"] = reasons[rate]
    return {
        "configuration": configuration,
        "started_at": started.isoformat(timespec="seconds"),
        "ended_at": ended.isoformat(timespec="seconds"),
        "steps_per_second": steps,
        "peak_per_second": peak_rate(reasons),
        "beyond": read_part(summary, "beyond"),
        "after": read_part(summary, "after"),
        "live_facts": await read_live_facts(plant, started) if configuration["pipeline"] else None,
        "memory_mib": await plant.memory_mib(),
        "charts": await save_charts(plant.prometheus_url, name, started, ended),
    }


def describe(name: str, result: dict[str, Any]) -> str:
    """One line per configuration for the screen."""
    first = next(iter(result["steps_per_second"].values()))
    beyond = result["beyond"]
    return (
        f"{name}: peak {result['peak_per_second']} per second; at the festival peak p50 {first['p50_ms']} ms, p99 "
        f"{first['p99_ms']} ms; beyond capacity {beyond['answers']}; afterwards {result['after']['answers']}"
    )


async def run(
    plant: Plant, plan: dict[str, Any], configurations: dict[str, dict[str, bool]], share: float
) -> dict[str, Any]:
    """Measures every configuration on one plant and returns the report."""
    await fill_an_earlier_day(plant, plan["accounts"])
    results = {}
    for name, configuration in configurations.items():
        results[name] = await measure(plant, name, configuration, plan, share)
        UNFINISHED_PATH.write_bytes(orjson.dumps(results, option=orjson.OPT_INDENT_2) + b"\n")
        print(describe(name, results[name]), flush=True)
    # The plant is quiet again for this one: it compares two ways to send, not the parts around them.
    await plant.use_configuration(pipeline=False, live_facts=False)
    in_process = await plant.compare_ways(plan["step_rates"][0])
    print(f"in-process mode: {in_process['payments_per_second']} payments per second", flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO_ROOT)
    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "recorded_on": platform.platform(),
        "commit": commit.stdout.strip(),
        "simulated": True,
        "budget_ms": load_latency_budget()["max_ms"],
        "model_share_min": share,
        "plan": plan,
        "configurations": results,
        "in_process_mode": in_process,
    }


async def run_on_docker(short: bool) -> None:
    """Starts the plant, measures it, removes it, and writes the report unless it was only a first look."""
    # Imported here, because only this function needs Docker; the rest of the file is used by tests as well.
    from showcase.level_24_plant import DockerPlant

    plan, configurations, share = load_plan()
    plant = await DockerPlant.start(secrets.token_hex(8))
    try:
        report = await run(plant, shortened(plan) if short else plan, configurations, share)
    finally:
        await plant.stop()
    if short:
        return
    REPORT_PATH.write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2) + b"\n")
    print(f"written: {REPORT_PATH}")


def main() -> int:
    """Reads the command line and runs."""
    parser = argparse.ArgumentParser(description="Load the live plant in three configurations")
    parser.add_argument("--short", action="store_true", help="one step per configuration, no report")
    asyncio.run(run_on_docker(parser.parse_args().short))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
