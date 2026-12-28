# File: benchmarks/copilot_busy_decisions.py
# Purpose: Do payments still get their decision within 100 ms while the language model works without a pause? (Level 25)
"""
What this file does
    It starts the whole live plant of Level 24 (API, model, pipeline, tracer, live scoring) and sends the same load
    twice: first with the language model idle, then with the model writing one explanation after the other. In daily use
    it only writes when a case is opened, so this is harder than reality.

What decides
    The second run, by the rules and the budget of Level 24 (benchmarks/load_run.py, judge_step). The first run only
    says whether a miss comes from the copilot or from the laptop that day.

How cheating is ruled out
    The second run only counts when the model really was busy: it must have been answering for at least BUSY_SHARE of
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
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from benchmarks.decision_latency import load_latency_budget
from benchmarks.load_run import judge_step, load_plan
from llm.client import LlmBadAnswer, LlmClient, LlmUnavailable
from llm.settings import load_llm_settings

__all__ = ["REPORT_PATH", "BusyModel", "judge_busy", "measure_twice"]

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports" / "copilot"
REPORT_PATH = REPORT_DIR / "busy_decisions.json"
LLM_URL = "http://127.0.0.1:8004"
#: Between two questions there is only the time to send the next one, so a working model is far above this.
BUSY_SHARE = 0.9


class BusyModel:
    """Asks the model one question after the other for as long as an `async with` block lasts, and counts."""

    def __init__(self, ask: Callable[[dict[str, Any]], Awaitable[Any]], requests: Sequence[dict[str, Any]]) -> None:
        """ask sends one question and raises LlmBadAnswer or LlmUnavailable; requests are used in turn."""
        self._ask, self._requests = ask, requests
        self._job: asyncio.Task[None] | None = None
        self._started = 0.0
        self.numbers: dict[str, Any] = {"answers": 0, "bad_answers": 0, "unavailable": 0, "busy_seconds": 0.0}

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
        self.numbers["seconds"] = time.monotonic() - self._started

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


async def measure_twice(send_load: Callable[[], Awaitable[dict[str, Any]]], model: BusyModel) -> dict[str, Any]:
    """Sends the load with the model idle and then with it busy. send_load returns the numbers by pace."""
    idle = await send_load()
    async with model:
        busy = await send_load()
    return {"idle": idle, "busy": busy, "model": model.numbers}


def judge_busy(raw: dict[str, Any], budget_ms: float, model_share_min: float) -> list[str]:
    """Why the measurement did not pass. An empty list means that the budget held with a busy language model."""
    problems = [
        f"at {rate} per second: {reason}"
        for rate, step in raw["busy"].items() for reason in judge_step(step, budget_ms, model_share_min)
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


async def run_on_docker() -> bool:
    """Measures on the real plant and writes the report. Returns True when the budget held."""
    # Imported here, because only this function needs Docker.
    from showcase.level_24_checks import short_load
    from showcase.level_24_plant import DockerPlant

    requests = json.loads((REPORT_DIR / "requests.json").read_text(encoding="utf-8"))
    settings = load_llm_settings()
    async with httpx.AsyncClient(base_url=LLM_URL) as http:
        client = LlmClient(http, settings)
        model = BusyModel(lambda request: client.ask(request["messages"], request["schema"]), requests)
        plant = await DockerPlant.start(secrets.token_hex(8))
        try:
            await plant.use_configuration(pipeline=True, live_facts=True)

            async def send_load() -> dict[str, Any]:
                """The short load of check 24-1. Only the paces within the capacity are judged."""
                numbers: dict[str, Any] = (await short_load(plant))["steps_per_second"]
                return numbers

            raw = await measure_twice(send_load, model)
        finally:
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
