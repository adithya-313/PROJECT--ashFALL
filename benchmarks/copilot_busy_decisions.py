# File: benchmarks/copilot_busy_decisions.py
# Purpose: Do payments still get their decision within 100 ms while the language model works without a pause? (Level 25)
"""
What this file does
    It starts the whole live plant of Level 24 (API, model, pipeline, tracer, live scoring) and sends the same load
    again and again: with the language model idle, with it writing one explanation after the other, and both once more.
    In daily use it only writes when a case is opened, so this is harder than reality.

What decides
    Every part of both busy loads, by the rules and the budget of Level 24 (benchmarks/load_run.py, judge_step). The
    idle loads only say whether a miss comes from the copilot or from the laptop that day. A last load gives the
    language model as much of the processor as everybody else (see docker-compose.llm.yml). It shows what the limits
    are worth and decides nothing.

Why the load has no overload in it
    The first version used the load of check 24-1, which ends with 240 payments per second to test the overload switch.
    The busy load began about 40 seconds after that, on a plant that was still catching up, and the idle one did not.
    Its result (30 December 2026: p99 384.8 ms at 4 per second) could not be blamed on the copilot (A-085).

How cheating is ruled out
    A busy load only counts when the model really was busy: it must have been answering for at least BUSY_SHARE of
    the time, and the server must never have been gone.

Run it with, after evaluation/run_copilot_evaluation.py and with the copilot's group running
    python -m benchmarks.copilot_busy_decisions
It writes reports/copilot/busy_decisions.json. Exit code 0 means that the budget held.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import platform
import secrets
import subprocess
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from benchmarks.decision_latency import load_latency_budget
from benchmarks.load_run import ANSWER_KINDS, SIGNATURE_SCHEME, judge_step, load_plan, read_part
from core.config_validator import load_yaml
from llm.client import LlmBadAnswer, LlmClient, LlmUnavailable
from llm.settings import load_llm_settings

__all__ = ["REPORT_PATH", "BusyModel", "calm_plan", "judge_busy", "measure"]

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports" / "copilot"
REPORT_PATH = REPORT_DIR / "busy_decisions.json"
LLM_URL = "http://127.0.0.1:8004"
#: Between two questions there is only the time to send the next one, so a working model is far above this.
BUSY_SHARE = 0.9
#: The festival peak and twice that, as in check 24-1, and the peak once more. Each part lasts as long as in the full
#: measurement of Level 24 (step_seconds of config/load_test.yaml). "beyond" must exist, so it is a second of the same.
CALM_PLAN = {"step_rates": [4, 8], "beyond_rate": 8, "beyond_seconds": 1, "ramp_seconds": 5}
PARTS = {"4 per second": "step_4", "8 per second": "step_8", "4 per second again": "after"}
#: Idle and busy take turns, so that a laptop getting slower or faster over time cannot look like the copilot.
ROUNDS = 2
#: Time between two loads for work that is still waiting. First choice.
PAUSE_SECONDS = 30


class BusyModel:
    """Asks the model one question after the other during an `async with` block, and counts over all blocks."""

    def __init__(self, ask: Callable[[dict[str, Any]], Awaitable[Any]], requests: Sequence[dict[str, Any]]) -> None:
        """ask sends one question and raises LlmBadAnswer or LlmUnavailable; requests are used in turn."""
        self._ask, self._requests = ask, requests
        self._job: asyncio.Task[None] | None = None
        self._started = 0.0
        self.numbers: dict[str, Any] = {"answers": 0, "bad_answers": 0, "unavailable": 0, "busy_seconds": 0.0,
                                        "seconds": 0.0}

    async def __aenter__(self) -> BusyModel:
        """Starts asking in the background."""
        self._started = time.monotonic()
        self._job = asyncio.create_task(self._ask_on())
        return self

    async def __aexit__(self, *_: object) -> None:
        """Stops asking, also in the middle of an answer, and notes how long the block lasted."""
        assert self._job is not None
        self._job.cancel()
        # gather with return_exceptions waits for the end of the job without raising its "cancelled".
        await asyncio.gather(self._job, return_exceptions=True)
        self.numbers["seconds"] += time.monotonic() - self._started

    async def _ask_on(self) -> None:
        """The loop. A bad answer took the model as long as a good one, so its time counts as busy too."""
        for request in itertools.cycle(self._requests):
            started = time.monotonic()
            try:
                await self._ask(request)
                self.numbers["answers"] += 1
            except LlmBadAnswer:
                self.numbers["bad_answers"] += 1
            except LlmUnavailable:
                self.numbers["unavailable"] += 1
                await asyncio.sleep(1)
                continue
            self.numbers["busy_seconds"] += time.monotonic() - started


def calm_plan() -> dict[str, Any]:
    """The load of Level 24 without its overload."""
    return {**load_plan()[0], **CALM_PLAN}


async def measure(
    send_load: Callable[[], Awaitable[dict[str, Any]]], model: BusyModel, pause_seconds: float = PAUSE_SECONDS
) -> dict[str, Any]:
    """
    Sends the load with the model idle and then with it busy, ROUNDS times. send_load returns the numbers by part.
    The parts are named by round, for example "load 2, 8 per second".
    """
    raw: dict[str, Any] = {"idle": {}, "busy": {}}
    for number in range(1, ROUNDS + 1):
        idle = await send_load()
        await asyncio.sleep(pause_seconds)
        async with model:
            busy = await send_load()
        await asyncio.sleep(pause_seconds)
        for name, numbers in (("idle", idle), ("busy", busy)):
            raw[name].update({f"load {number}, {part}": step for part, step in numbers.items()})
    return {**raw, "model": dict(model.numbers)}


def judge_busy(raw: dict[str, Any], budget_ms: float, model_share_min: float) -> list[str]:
    """Why the measurement did not pass. An empty list means that the budget held with a busy language model."""
    problems = [
        f"{part}: {reason}"
        for part, step in raw["busy"].items() for reason in judge_step(step, budget_ms, model_share_min)
    ]
    if not raw["busy"]:
        problems.append("no load was measured")
    model = raw["model"]
    share = model["busy_seconds"] / model["seconds"]
    if model["unavailable"] or share < BUSY_SHARE:
        problems.append(
            f"the language model was busy for {share:.0%} of the time and gone {model['unavailable']} times, so this "
            "says nothing about a busy copilot"
        )
    return problems


def give_processor(share: int, threads: int) -> None:
    """Changes the running model server's part of the processor: its weight, and the most threads it may use."""
    compose = ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.llm.yml", "--profile", "llm"]
    root = REPORT_DIR.parent.parent
    container = subprocess.run([*compose, "ps", "-q", "llm"], cwd=root, capture_output=True, text=True, check=True)
    subprocess.run(
        ["docker", "update", "--cpu-shares", str(share), "--cpus", str(threads), container.stdout.strip()],
        cwd=root, capture_output=True, text=True, check=True,
    )


def processor_limits() -> tuple[int, int]:
    """The weight and the threads the model server normally has, from docker-compose.llm.yml."""
    service = load_yaml(REPORT_DIR.parent.parent / "docker-compose.llm.yml")["services"]["llm"]
    return int(service["cpu_shares"]), int(service["deploy"]["resources"]["limits"]["cpus"])


async def run_on_docker() -> bool:
    """Measures on the real plant and writes the report. Returns True when the budget held."""
    # Imported here, because only this function needs Docker.
    from showcase.level_24_plant import DockerPlant

    requests = json.loads((REPORT_DIR / "requests.json").read_text(encoding="utf-8"))
    settings = load_llm_settings()
    give_processor(*processor_limits())
    async with httpx.AsyncClient(base_url=LLM_URL) as http:
        client = LlmClient(http, settings)

        def new_model() -> BusyModel:
            return BusyModel(lambda request: client.ask(request["messages"], request["schema"]), requests)

        plant = await DockerPlant.start(secrets.token_hex(8))
        try:
            await plant.use_configuration(pipeline=True, live_facts=True)

            async def send_load() -> dict[str, Any]:
                """One load of about three minutes."""
                summary = await plant.run_k6({
                    "plan": calm_plan(), "run_id": plant.run_id, "api_url": plant.api_url_for_k6,
                    "signature_scheme": SIGNATURE_SCHEME, "answer_kinds": list(ANSWER_KINDS), "feed": True,
                    "complaints": True, **plant.bank_access(),
                })
                return {name: read_part(summary, part) for name, part in PARTS.items()}

            raw = await measure(send_load, new_model())
            # Docker's normal weight, and every thread Docker has.
            threads = int(subprocess.run(
                ["docker", "info", "--format", "{{.NCPU}}"], capture_output=True, text=True, check=True
            ).stdout)
            give_processor(1024, threads)
            async with new_model():
                raw["busy_without_limits"] = await send_load()
        finally:
            give_processor(*processor_limits())
            await plant.stop()
    budget_ms, share = float(load_latency_budget()["max_ms"]), load_plan()[2]
    problems = judge_busy(raw, budget_ms, share)
    report = {
        "simulated": True, "written_at": datetime.now(timezone.utc).isoformat(), "machine": platform.node(),
        "model": settings.model, "budget_ms": budget_ms, "problems": problems, "raw": raw,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return not problems


if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(run_on_docker()) else 1)
