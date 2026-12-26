# File: benchmarks/burst_capacity.py
# Purpose: Finds how many payments can ask for a decision in the same moment, and which setting helps (Level 24a).
"""
What this file does
    It starts the live stack of the Level 19 showcase (API container, model server, mock registry, relay, pipeline)
    and sends bursts of decisions. Then it starts only the API again with other settings and sends the same bursts.
    The settings to try are in config/burst_capacity.yaml.

What is counted for every burst
    model     answered by the model, the normal case
    rules     answered by the rules, with the reason. This is the planned way out when something is too slow
    lost      no answer at all. This must never happen
    Beside them: how long the answers took, and the memory of the API container.

What the times mean
    They are measured by the caller, so they contain the network of Docker Desktop. The budget of 100 ms is checked by
    benchmarks/decision_latency.py, not here. Here the settings are only compared with each other.

How to run, on the author's laptop with the services up:
    py -3.12 -m benchmarks.burst_capacity
It writes reports/loadtest/level_24a_burst_capacity.json. Read next: showcase/level_19_live.py (the stack).
"""

from __future__ import annotations

import asyncio
import platform
import secrets
import statistics
import subprocess
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import orjson

from api.v1.bank_clients import BankCallError, SignedHttpBankClient
from core.config_validator import load_yaml
from showcase.level_19_live import API_URL, LiveStack, compose

__all__ = ["Answer", "load_plan", "main", "summarise"]

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAN_PATH = REPO_ROOT / "config" / "burst_capacity.yaml"
REPORT_PATH = REPO_ROOT / "reports" / "loadtest" / "level_24a_burst_capacity.json"

#: After this long an answer counts as lost. The mock banks give up after 5 seconds (showcase/level_19_checks.py);
#: this is longer, so that "slow" and "never" can be told apart.
GIVE_UP_SECONDS = 20.0


@dataclass(frozen=True)
class Answer:
    """
    What happened to one decision request.

    Fields:
        outcome: "model", "rules:<reason>" or "lost:<kind of error>".
        milliseconds: From sending to receiving, or to giving up.
    """

    outcome: str
    milliseconds: float


def load_plan(path: Path = PLAN_PATH) -> dict[str, Any]:
    """Reads the plan as {name: value}. A missing entry raises KeyError where it is used."""
    return {name: entry["value"] for name, entry in load_yaml(path).items()}


def summarise(answers: list[Answer]) -> dict[str, Any]:
    """
    Turns the answers of all bursts of one size into the numbers of the report.
    Example: 3 answers "model" and 1 "lost:ReadTimeout" -> model 3, rules 0, lost 1.
    """
    outcomes = Counter(answer.outcome for answer in answers)
    times = sorted(answer.milliseconds for answer in answers)
    # The value below which 99 of 100 answers lie: quantiles cuts the list into 100 parts, and [98] is the last cut.
    p99 = statistics.quantiles(times, n=100, method="inclusive")[98]
    return {
        "requests": len(answers),
        "model": outcomes["model"],
        "rules": sum(count for outcome, count in outcomes.items() if outcome.startswith("rules")),
        "lost": sum(count for outcome, count in outcomes.items() if outcome.startswith("lost")),
        "outcomes": dict(sorted(outcomes.items())),
        "caller_p50_ms": round(statistics.median(times), 1),
        "caller_p99_ms": round(p99, 1),
    }


def decision_body(run_id: str, number: int) -> bytes:
    """One decision request between two accounts of bank_0, with a payment id that was never used before."""
    return orjson.dumps({
        "payment_id": f"{run_id}-{uuid.uuid4().hex}",
        "sender_account_id": f"acc_burst_{number}",
        "receiver_bank_id": "bank_0",
        "receiver_vpa": f"acc_burst_{number + 1}",
        "amount_paise": 100_000 + number,
        "event_time": datetime.now(timezone.utc).isoformat(),
        "channel": "upi_app",
        "payee_type": "person",
    })


async def ask(client: SignedHttpBankClient, run_id: str, number: int) -> Answer:
    """Sends one request. Every kind of failure becomes an outcome; none is dropped from the count."""
    started = time.perf_counter()
    try:
        body = (await client.post("/v1/decisions", decision_body(run_id, number), uuid.uuid4().hex)).body
        outcome = "model" if body["decision_path"] == "model" else f"rules:{body['fallback_reason']}"
    except BankCallError as error:
        outcome = f"lost:{error.status}"
    except httpx.HTTPError as error:
        outcome = f"lost:{type(error).__name__}"
    return Answer(outcome, (time.perf_counter() - started) * 1000)


def api_memory_mib() -> float:
    """The memory the API container uses now, in MiB, as "docker stats" reports it."""
    container = compose(None, "ps", "-q", "api").strip()
    shown = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container],
        capture_output=True, text=True, check=True,
    ).stdout.split("/")[0].strip()
    # Docker writes for example "512.3MiB" or "1.204GiB".
    for unit, factor in (("MiB", 1.0), ("GiB", 1024.0)):
        if shown.endswith(unit):
            return round(float(shown.removesuffix(unit)) * factor, 1)
    raise ValueError(f"docker stats gave an unknown memory value: {shown!r}")


async def measure_setting(stack: LiveStack, plan: dict[str, Any], setting: dict[str, int]) -> dict[str, Any]:
    """Starts the API with one setting, sends every burst size, and returns the numbers per size and the memory."""
    environment = {name: str(value) for name, value in setting.items() if name.isupper()}
    await stack.reconfigure_api(environment, setting["registry_connections"])
    signed = stack.clients["bank_0"]
    # No limit on the caller's side, otherwise the caller would queue and the burst would not be one.
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None, keepalive_expiry=30.0)
    async with httpx.AsyncClient(base_url=API_URL, timeout=GIVE_UP_SECONDS, limits=limits) as http:
        client = SignedHttpBankClient(http, "bank_0", signed.api_key, signed.clock)
        for number in range(plan["warm_up_decisions"]):
            await ask(client, stack.run_id, number)

        by_size: dict[str, Any] = {}
        for size in plan["burst_sizes"]:
            answers: list[Answer] = []
            for _ in range(plan["repetitions"]):
                answers += await asyncio.gather(*(ask(client, stack.run_id, number) for number in range(size)))
                await asyncio.sleep(plan["rest_seconds"])
            by_size[str(size)] = summarise(answers)
        after = [await ask(client, stack.run_id, number) for number in range(10)]
    return {
        "setting": setting,
        "bursts": by_size,
        "model_answers_of_10_afterwards": sum(answer.outcome == "model" for answer in after),
        "api_memory_mib": await asyncio.to_thread(api_memory_mib),
    }


async def run() -> dict[str, Any]:
    """Measures every setting on one stack and returns the report."""
    plan = load_plan()
    stack = await LiveStack.start(secrets.token_hex(8))
    try:
        results = {}
        for name, setting in plan["settings"].items():
            results[name] = await measure_setting(stack, plan, setting)
            print(name, orjson.dumps(results[name]["bursts"]).decode(), flush=True)
    finally:
        await stack.stop()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO_ROOT
    ).stdout.strip()
    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "recorded_on": platform.platform(),
        "commit": commit,
        "simulated": True,
        "plan": plan,
        "settings": results,
    }


def main() -> int:
    """Measures and writes the report."""
    report = asyncio.run(run())
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2) + b"\n")
    print(f"written: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
