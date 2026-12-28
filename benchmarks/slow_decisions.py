# File: benchmarks/slow_decisions.py
# Purpose: Shows in which part of their work the slowest decisions lose their time (Level 24, check 24-1).
"""
Why this file exists
    At 4 decisions per second a decision usually takes about 45 ms on the author's laptop, but the slowest 1 of 100
    took 128.6 ms on 28 December 2026, and 100 are allowed. A load test only says THAT some are slow. This says WHERE:
    in the features, in the model, in the database, or before the work even began.

How it knows
    With DECISION_STAGE_SPANS_ENABLED the API writes down when each part of a decision began and ended
    (core/decision_spans.py) and sends that to Tempo, the program that stores such traces. A trace is one request; a
    span is one part of it. This file reads the traces back and compares the slowest with the usual ones:

        |--before--|--feature_compute--|payee|--model_scoring--|--action--|--after--|
        0 ms       4                   21    22                30         38        45 ms

    "before" is the check of the signature and the claim of the idempotency key; "after" is what follows the last part.
    "between" is time that lies between two parts. Together the parts are the whole request, so nothing can hide.
    registry_wait lies inside feature_compute and feature_log_write inside action; they are shown as well, but they
    are not added a second time.

How to read the result (reports/loadtest/level_24b_slow_decisions.json)
    For every configuration: "usual_ms" is the median of each part, "slowest_ms" is the average of each part over the
    slowest 1 of 20 decisions. The part with the biggest difference is the one to look at.
    "slowest" lists single decisions with the second at which they came. A regular distance between those seconds, for
    example 10, points at a job that runs every 10 seconds.

It is a search for a cause and never a result: no page and no showcase check reads it.

Command, about 10 minutes, with the services running (scripts/laptop_run.py --only "slow decisions" starts them):
    py -3.12 -m benchmarks.slow_decisions
"""

from __future__ import annotations

import asyncio
import secrets
import statistics
import time
from datetime import datetime
from typing import Any

import httpx
import orjson

from benchmarks.load_run import (
    ANSWER_KINDS,
    REPO_ROOT,
    SIGNATURE_SCHEME,
    Plant,
    fill_an_earlier_day,
    load_plan,
    read_part,
)
from core.decision_spans import OUTER_STAGE_NAMES, STAGE_NAMES

REPORT_PATH = REPO_ROOT / "reports" / "loadtest" / "level_24b_slow_decisions.json"
TEMPO_URL = "http://127.0.0.1:3200"
#: Where the API sends the parts it wrote down: Tempo's name inside Docker. The live stack itself switches the writing
#: down on (_write_override in showcase/level_19_live.py), so it is not here: Docker refuses a setting given twice.
TRACING = {"OTLP_ENDPOINT": "http://tempo:4318/v1/traces"}
#: The configuration with everything on comes first and last. When only the first one is slow, the cause is the start
#: of the plant and not the parts that are on.
ORDER = (
    ("everything_on", {"pipeline": True, "live_facts": True}),
    ("pipeline_only", {"pipeline": True, "live_facts": False}),
    ("decisions_alone", {"pipeline": False, "live_facts": False}),
    ("everything_on_again", {"pipeline": True, "live_facts": True}),
)
#: The festival peak, twice 60 seconds ("step" and "after"). "beyond" must exist, so it is the same pace for a second.
SHORT_PLAN = {"step_rates": [4], "step_seconds": 60, "beyond_rate": 4, "beyond_seconds": 1, "ramp_seconds": 5}
SLOWEST_SHARE = 0.05
LISTED = 10
NANOSECONDS_PER_MS = 1_000_000


def read_trace(document: dict[str, Any]) -> dict[str, Any]:
    """
    Turns one trace of Tempo into the milliseconds of every part.

    Returns {"started_ns": ..., "total_ms": ..., "parts_ms": {...}}. Raises ValueError when the trace has no request.
    Example: a request from 0 to 45 ms whose first part began at 4 ms has parts_ms["before"] == 4.0.
    """
    # Tempo 2.4 calls the outer list "batches", newer versions "resourceSpans".
    groups = document.get("batches") or document.get("resourceSpans") or []
    spans = [span for group in groups for scope in group["scopeSpans"] for span in scope["spans"]]
    requests = [span for span in spans if span["name"] == "POST /v1/decisions"]
    if not requests:
        raise ValueError("the trace holds no request to /v1/decisions")
    start, end = int(requests[0]["startTimeUnixNano"]), int(requests[0]["endTimeUnixNano"])

    def ms(nanoseconds: int) -> float:
        return round(nanoseconds / NANOSECONDS_PER_MS, 1)

    parts = {name.removeprefix("decision."): 0.0 for name in STAGE_NAMES}
    times = {
        span["name"]: (int(span["startTimeUnixNano"]), int(span["endTimeUnixNano"]))
        for span in spans if span["name"] in STAGE_NAMES
    }
    for name, (began, ended) in times.items():
        parts[name.removeprefix("decision.")] = ms(ended - began)
    outer = sorted(times[name] for name in OUTER_STAGE_NAMES if name in times)
    if outer:
        parts["before"] = ms(outer[0][0] - start)
        parts["after"] = ms(end - outer[-1][1])
        parts["between"] = ms(sum(later[0] - earlier[1] for earlier, later in zip(outer, outer[1:], strict=False)))
    return {"started_ns": start, "total_ms": ms(end - start), "parts_ms": parts}


def summarise(decisions: list[dict[str, Any]], started_ns: int) -> dict[str, Any]:
    """
    Compares the usual decision with the slowest ones. `started_ns` is the moment the load began.
    Example: of 480 decisions the 24 slowest are averaged part by part, and the 10 slowest are listed.
    """
    by_time = sorted(decisions, key=lambda one: one["total_ms"], reverse=True)
    slowest = by_time[: max(1, round(len(by_time) * SLOWEST_SHARE))]
    names = sorted({name for one in decisions for name in one["parts_ms"]})

    def values(group: list[dict[str, Any]], name: str) -> list[float]:
        return [one["parts_ms"].get(name, 0.0) for one in group]

    return {
        "decisions": len(decisions),
        "usual_total_ms": round(statistics.median(one["total_ms"] for one in decisions), 1),
        "usual_ms": {name: round(statistics.median(values(decisions, name)), 1) for name in names},
        "slowest_total_ms": round(statistics.mean(one["total_ms"] for one in slowest), 1),
        "slowest_ms": {name: round(statistics.mean(values(slowest, name)), 1) for name in names},
        "slowest": [
            {
                "at_second": round((one["started_ns"] - started_ns) / 1e9, 1),
                "total_ms": one["total_ms"], "parts_ms": one["parts_ms"],
            }
            for one in by_time[:LISTED]
        ],
    }


async def wait_for_tempo(limit_seconds: float = 90) -> None:
    """Tempo answers /ready some seconds after its start. Raises RuntimeError when it does not in time."""
    deadline = time.monotonic() + limit_seconds
    async with httpx.AsyncClient(base_url=TEMPO_URL, timeout=5) as client:
        while time.monotonic() < deadline:
            try:
                if (await client.get("/ready")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass  # Its port is not open yet.
            await asyncio.sleep(1)
    raise RuntimeError(f"Tempo is not ready after {limit_seconds:.0f} seconds; look at: docker compose logs tempo")


async def fetch_decisions(started: datetime, ended: datetime) -> list[dict[str, Any]]:
    """All decisions that Tempo stored between two moments. Raises RuntimeError when there is none."""
    async with httpx.AsyncClient(base_url=TEMPO_URL, timeout=30) as client:
        found = await client.get("/api/search", params={
            "q": '{ name = "POST /v1/decisions" }', "limit": 2000,
            # Whole seconds; one more at each end, so that no decision at the edge is lost.
            "start": int(started.timestamp()) - 1, "end": int(ended.timestamp()) + 1,
        })
        found.raise_for_status()
        ids = [trace["traceID"] for trace in found.json().get("traces") or []]
        if not ids:
            raise RuntimeError("Tempo stored no decision; the API could not send its traces to it")
        decisions = []
        for trace_id in ids:
            answer = await client.get(f"/api/traces/{trace_id}", headers={"Accept": "application/json"})
            answer.raise_for_status()
            decisions.append(read_trace(answer.json()))
        return decisions


async def run(plant: Plant) -> dict[str, Any]:
    """Loads the plant in every configuration at the festival peak and returns the comparison."""
    plan = {**load_plan()[0], **SHORT_PLAN}
    await fill_an_earlier_day(plant, plan["accounts"])
    report: dict[str, Any] = {}
    for name, configuration in ORDER:
        await plant.use_configuration(**configuration)
        started = plant.now()
        summary = await plant.run_k6({
            "plan": plan, "run_id": plant.run_id, "api_url": plant.api_url_for_k6,
            "signature_scheme": SIGNATURE_SCHEME, "answer_kinds": list(ANSWER_KINDS),
            "feed": configuration["pipeline"], "complaints": configuration["live_facts"], **plant.bank_access(),
        })
        ended = plant.now()
        # The API sends its traces in packets every 5 seconds, and Tempo needs a moment to make them findable.
        await asyncio.sleep(15)
        report[name] = {
            "seen_by_the_caller": {part: read_part(summary, part) for part in ("step_4", "after")},
            **summarise(await fetch_decisions(started, ended), int(started.timestamp() * 1e9)),
        }
        # Written after every configuration, so a run that breaks later still leaves what it found.
        REPORT_PATH.write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2) + b"\n")
        print(f"{name}: usual {report[name]['usual_ms']}\n    slowest {report[name]['slowest_ms']}", flush=True)
    return report


async def run_on_docker() -> None:
    """Starts Tempo and the plant, measures, and removes the plant again."""
    # Imported here, because only this function needs Docker; the rest of the file is used by tests as well.
    from showcase.level_19_live import compose
    from showcase.level_24_plant import DockerPlant

    compose(None, "up", "-d", "tempo")
    await wait_for_tempo()
    plant = await DockerPlant.start(secrets.token_hex(8))
    plant.api_settings.update(TRACING)
    try:
        await run(plant)
    finally:
        await plant.stop()


if __name__ == "__main__":
    asyncio.run(run_on_docker())
