# File: benchmarks/copilot_busy_decisions.py
# Purpose: Do payments still get their decision within 100 ms while the language model works without a pause? (Level 25)
"""
What this file does
    It starts the whole live plant of Level 24 (API, model, pipeline, tracer, live scoring) and sends the same load in
    four situations:
        off           the server of the language model is stopped
        idle          the server runs, nobody asks it anything
        at its pace   the copilot as busy as it can get: one explanation after the other, with rest_seconds between
                      (config/llm.yaml), as decisions/case_copilot_worker.py does when more cases wait than it can write
        no pause      one explanation after the other without any rest, which the copilot itself never does
    Each situation comes twice, the second time in the opposite order, so that a laptop getting hotter over time does
    not look like one of them.

What decides
    Both loads "at its pace", by the rules and the budget of Level 24 (benchmarks/load_run.py, judge_step). The other
    situations decide nothing. They say what the copilot costs and what the laptop itself costs that day.

Why this is the third version (A-085, A-086)
    The first measured the busy copilot right after an overload. The second was fair and failed: without a rest the
    usual decision took about 50 ms instead of 40, and p99 was over the budget in 5 of 6 parts. That result stands and
    is measured again here ("no pause"). The copilot has a speed limit since then, and that is what is judged.

How cheating is ruled out
    The loads "at its pace" only count when the model gave nearly all answers that fit into the time (ANSWER_SHARE),
    and when the server was never gone.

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
from benchmarks.load_run import ANSWER_KINDS, SIGNATURE_SCHEME, judge_step, load_plan, read_part
from benchmarks.machine_state import fixed_work_ms
from llm.client import LlmBadAnswer, LlmClient, LlmUnavailable
from llm.settings import load_llm_settings
from scripts.copilot_group import COMPOSE, START_SECONDS
from scripts.copilot_group import run as run_command

__all__ = ["REPORT_PATH", "BusyModel", "calm_plan", "judge_busy", "measure"]

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports" / "copilot"
REPORT_PATH = REPORT_DIR / "busy_decisions.json"
LLM_URL = "http://127.0.0.1:8004"
#: The share of the answers that would fit into the time without any delay between them.
ANSWER_SHARE = 0.9
#: The festival peak and twice that, as in check 24-1, and the peak once more. Each part lasts as long as in the full
#: measurement of Level 24 (step_seconds of config/load_test.yaml). "beyond" must exist, so it is a second of the same.
CALM_PLAN = {"step_rates": [4, 8], "beyond_rate": 8, "beyond_seconds": 1, "ramp_seconds": 5}
PARTS = {"4 per second": "step_4", "8 per second": "step_8", "4 per second again": "after"}
OFF, IDLE, PACED, NO_PAUSE = "off", "idle", "at its pace", "no pause"
#: The same order forwards and backwards. The server is started once, after the first load, and stopped before the last.
ORDER = (OFF, IDLE, PACED, NO_PAUSE, NO_PAUSE, PACED, IDLE, OFF)
#: Time between two loads for work that is still waiting. First choice.
PAUSE_SECONDS = 30
#: How often the state of the laptop is noted during a load. First choice.
LOOK_EVERY_SECONDS = 40


class BusyModel:
    """Asks the model one question after the other during an `async with` block, and counts over all blocks."""

    def __init__(
        self, ask: Callable[[dict[str, Any]], Awaitable[Any]], requests: Sequence[dict[str, Any]], rest_seconds: float
    ) -> None:
        """
        ask sends one question and raises LlmBadAnswer or LlmUnavailable; requests are used in turn; rest_seconds is
        the pause after every answer.
        """
        self._ask, self._requests, self._rest_seconds = ask, requests, rest_seconds
        self._job: asyncio.Task[None] | None = None
        self._started = 0.0
        self.numbers: dict[str, Any] = {
            "answers": 0, "bad_answers": 0, "unavailable": 0, "busy_seconds": 0.0, "seconds": 0.0,
            "rest_seconds": rest_seconds,
        }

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
            await asyncio.sleep(self._rest_seconds)


def calm_plan() -> dict[str, Any]:
    """The load of Level 24 without its overload."""
    return {**load_plan()[0], **CALM_PLAN}


async def measure(
    send_load: Callable[[], Awaitable[dict[str, Any]]], models: dict[str, BusyModel],
    set_server: Callable[[bool], Awaitable[None]], pause_seconds: float = PAUSE_SECONDS,
) -> dict[str, Any]:
    """
    Sends the load in every situation of ORDER and returns the numbers by situation.

    send_load returns the numbers by part; they are named by round, for example "load 2, 8 per second".
    models holds the working model for PACED and NO_PAUSE. set_server starts (True) or stops (False) the model server.
    """
    raw: dict[str, Any] = {name: {} for name in dict.fromkeys(ORDER)}
    running: bool | None = None
    for number, situation in enumerate(ORDER):
        if running is not (situation != OFF):
            running = situation != OFF
            await set_server(running)
            await asyncio.sleep(pause_seconds)
        if situation in models:
            async with models[situation]:
                numbers = await send_load()
        else:
            numbers = await send_load()
        load = 1 if number < len(ORDER) / 2 else 2
        raw[situation].update({f"load {load}, {part}": step for part, step in numbers.items()})
        print(f"{situation}, load {load}: {json.dumps(numbers)}", flush=True)
        await asyncio.sleep(pause_seconds)
    return {**raw, "models": {name: dict(model.numbers) for name, model in models.items()}}


def judge_busy(raw: dict[str, Any], budget_ms: float, model_share_min: float) -> list[str]:
    """Why the measurement did not pass. An empty list means that the budget held with the copilot at its pace."""
    parts = {part: step for part, step in raw[PACED].items() if "p99_ms" in step}
    problems = [
        f"{part}: {reason}" for part, step in parts.items() for reason in judge_step(step, budget_ms, model_share_min)
    ]
    if not parts:
        problems.append("no load was measured")
    model = raw["models"][PACED]
    given = model["answers"] + model["bad_answers"]
    # Example: 382 seconds, 0.5 for an answer and 10 to rest: 36 answers fit.
    fitting = model["seconds"] / (model["busy_seconds"] / given + model["rest_seconds"]) if given else 0.0
    if model["unavailable"] or not given or given < ANSWER_SHARE * fitting:
        problems.append(
            f"the language model gave {given} answers where {fitting:.0f} fit and was gone {model['unavailable']} "
            "times, so this says nothing about a busy copilot"
        )
    return problems


def read_laptop() -> dict[str, float | None]:
    """How fast the laptop is at this moment: a fixed piece of work, and the graphics card's power and clock."""
    line = run_command(["nvidia-smi", "--query-gpu=power.draw,clocks.sm", "--format=csv,noheader,nounits"])
    watts, clock = (part.strip() for part in line.splitlines()[0].split(","))
    return {"fixed_work_ms": fixed_work_ms(), "graphics_watts": float(watts), "graphics_mhz": float(clock)}


async def watch_laptop(notes: list[dict[str, float | None]]) -> None:
    """Notes the state of the laptop every LOOK_EVERY_SECONDS until it is cancelled."""
    while True:
        await asyncio.sleep(LOOK_EVERY_SECONDS)
        notes.append(await asyncio.to_thread(read_laptop))


async def set_model_server(running: bool) -> None:
    """Starts the server of the language model and waits until it answers, or stops it."""
    command = ["up", "-d", "--wait", "--wait-timeout", str(START_SECONDS), "llm"] if running else ["stop", "llm"]
    await asyncio.to_thread(run_command, [*COMPOSE, *command], limit_seconds=START_SECONDS)


async def run_on_docker() -> bool:
    """Measures on the real plant and writes the report. Returns True when the budget held."""
    # Imported here, because only this function needs Docker.
    from showcase.level_24_plant import DockerPlant

    requests = json.loads((REPORT_DIR / "requests.json").read_text(encoding="utf-8"))
    settings = load_llm_settings()
    async with httpx.AsyncClient(base_url=LLM_URL) as http:
        client = LlmClient(http, settings)

        def model(rest_seconds: float) -> BusyModel:
            """A model that works with this pause between two answers."""
            return BusyModel(
                lambda request: client.ask(request["messages"], request["schema"]), requests, rest_seconds
            )

        plant = await DockerPlant.start(secrets.token_hex(8))
        try:
            await plant.use_configuration(pipeline=True, live_facts=True)

            async def send_load() -> dict[str, Any]:
                """One load of about three minutes, with notes about the laptop meanwhile."""
                notes: list[dict[str, float | None]] = []
                watcher = asyncio.create_task(watch_laptop(notes))
                try:
                    summary = await plant.run_k6({
                        "plan": calm_plan(), "run_id": plant.run_id, "api_url": plant.api_url_for_k6,
                        "signature_scheme": SIGNATURE_SCHEME, "answer_kinds": list(ANSWER_KINDS), "feed": True,
                        "complaints": True, **plant.bank_access(),
                    })
                finally:
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)
                return {**{name: read_part(summary, part) for name, part in PARTS.items()}, "laptop": {"notes": notes}}

            raw = await measure(
                send_load, {PACED: model(settings.rest_seconds), NO_PAUSE: model(0)}, set_model_server
            )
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
