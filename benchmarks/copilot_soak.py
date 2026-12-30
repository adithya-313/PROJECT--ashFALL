# File: benchmarks/copilot_soak.py
# Purpose: Ask the language model without a pause for ten minutes and see whether its memory and speed stay the same.
"""
What this file does
    A soak test runs something for a long time to find what a short test cannot: memory that is never given back, or
    answers that get slower. This one sends the questions of the evaluation again and again, one after the other, and
    reads the graphics memory every few seconds.

What it says
    memory_growth_mb is the middle value of the last quarter of the readings minus that of the second quarter. The
    first quarter is left out, because the server is still filling its caches.
    energy_wh_per_answer is what one explanation costs: the graphics card's mean power times the time of an answer.
    There is no price per token here, because the model runs on the laptop itself.

Run it with, after evaluation/run_copilot_evaluation.py
    python -m benchmarks.copilot_soak --llm-url http://localhost:8004
It belongs on the author's laptop: speed and memory are only true for the machine they were measured on.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import platform
import statistics
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from benchmarks.latency_stats import compute_percentiles
from core.config_validator import load_yaml
from core.gpu_monitor import get_gpu_stats
from llm.client import LlmBadAnswer, LlmClient, LlmUnavailable
from llm.settings import load_llm_settings

__all__ = ["judge", "soak"]

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
REPORT_DIR = REPO_ROOT / "reports" / "copilot"
CONFIG_PATH = REPO_ROOT / "config" / "copilot_evaluation.yaml"

#: Seconds between two readings of the graphics memory. Each one starts the small program nvidia-smi.
READING_PAUSE = 5.0


async def soak(
    ask: Callable[[dict[str, Any]], Awaitable[float]],
    requests: Sequence[dict[str, Any]],
    read_gpu: Callable[[], tuple[float, float]],
    seconds: float,
    reading_pause: float = READING_PAUSE,
) -> dict[str, Any]:
    """
    Purpose:
        Asks one question after the other for the given time and reads the memory beside it.

    Inputs:
        ask: Sends one question and returns how many seconds it took. Raises LlmBadAnswer or LlmUnavailable.
        requests: The questions, used in turn and from the start again.
        read_gpu: Returns the graphics memory in use, in MB, and the power, in watts.
        seconds, reading_pause: How long, and how often the memory is read.

    Returns the raw numbers: the time of every answer, every memory reading and the failures.
    """
    times: list[float] = []
    failures = {"bad_answer": 0, "unavailable": 0}
    memory: list[float] = []
    power: list[float] = []
    ends_at = time.monotonic() + seconds

    async def watch_gpu() -> None:
        """Reads memory and power until the end. In a thread, because reading waits for another program."""
        while time.monotonic() < ends_at:
            used_mb, watts = await asyncio.to_thread(read_gpu)
            memory.append(used_mb)
            power.append(watts)
            await asyncio.sleep(reading_pause)

    watcher = asyncio.create_task(watch_gpu())
    for request in itertools.cycle(requests):
        if time.monotonic() >= ends_at:
            break
        try:
            times.append(await ask(request))
        except LlmBadAnswer:
            failures["bad_answer"] += 1
        except LlmUnavailable:
            failures["unavailable"] += 1
            # A server that is gone refuses at once. Without a pause this loop would only burn processor time.
            await asyncio.sleep(1)
    await watcher
    return {"seconds": times, "memory_mb": memory, "power_watts": power, "failures": failures}


def judge(raw: dict[str, Any], largest_growth_mb: float) -> dict[str, Any]:
    """Turns the raw numbers of a soak into its result. "problems" is empty when it passed."""
    memory, times, failures = raw["memory_mb"], raw["seconds"], raw["failures"]
    quarter = len(memory) // 4
    result: dict[str, Any] = {"answers": len(times), "failures": failures, "memory_readings": len(memory)}
    problems = []
    if times:
        result["answer_seconds"] = compute_percentiles(times)
        mean_seconds = statistics.fmean(times)
        # Watts times seconds is watt-seconds; an hour has 3600 of them.
        result["energy_wh_per_answer"] = statistics.fmean(raw["power_watts"]) * mean_seconds / 3600
    else:
        problems.append("no question was answered")
    if failures["unavailable"]:
        problems.append(f"the server did not answer {failures['unavailable']} times")
    if quarter == 0:
        problems.append("too few memory readings to compare")
    else:
        growth = statistics.median(memory[-quarter:]) - statistics.median(memory[quarter:2 * quarter])
        result["memory_growth_mb"] = growth
        result["memory_highest_mb"] = max(memory)
        if growth > largest_growth_mb:
            problems.append(f"the graphics memory grew by {growth:.0f} MB, allowed are {largest_growth_mb:.0f}")
    result["problems"] = problems
    return result


def gpu_memory_and_power() -> tuple[float, float]:
    """The graphics memory in use and the power. Raises RuntimeError when they cannot be read."""
    stats = get_gpu_stats()
    if stats is None:
        raise RuntimeError("nvidia-smi gives no numbers, so the graphics memory cannot be watched")
    return stats[1], stats[2]


async def run(llm_url: str) -> bool:
    """Runs the soak with the settings of the config file and writes reports/copilot/soak.json."""
    config = {name: block["value"] for name, block in load_yaml(CONFIG_PATH).items()}
    requests = json.loads((REPORT_DIR / "requests.json").read_text(encoding="utf-8"))
    settings = load_llm_settings()
    async with httpx.AsyncClient(base_url=llm_url) as http:
        client = LlmClient(http, settings)

        async def ask(request: dict[str, Any]) -> float:
            """Asks the model one question of the evaluation again."""
            return (await client.ask(request["messages"], request["schema"])).seconds

        raw = await soak(ask, requests, gpu_memory_and_power, config["soak_minutes"] * 60)
    result = judge(raw, config["largest_memory_growth_mb"])
    report = {
        "written_at": datetime.now(timezone.utc).isoformat(), "machine": platform.node(), "model": settings.model,
        "minutes": config["soak_minutes"], "result": result, "raw": raw,
    }
    (REPORT_DIR / "soak.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    return not result["problems"]


def main() -> int:
    """Reads the command line and runs the soak. Exit code 0 means that it passed."""
    parser = argparse.ArgumentParser(description="Ask the language model for ten minutes and watch its memory.")
    parser.add_argument("--llm-url", default="http://localhost:8004")
    return 0 if asyncio.run(run(parser.parse_args().llm_url)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
