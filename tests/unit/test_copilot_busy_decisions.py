# File: tests/unit/test_copilot_busy_decisions.py
# Purpose: Decisions beside the copilot are judged at the copilot's own pace, and only when it really worked at it.

import asyncio
from typing import Any

import pytest

from benchmarks.copilot_busy_decisions import (
    IDLE,
    NO_PAUSE,
    OFF,
    ORDER,
    PACED,
    BusyModel,
    calm_plan,
    judge_busy,
    measure,
)
from benchmarks.load_run import load_plan
from llm.client import LlmBadAnswer, LlmUnavailable

pytestmark = pytest.mark.anyio

STEP = {"requests": 100, "not_sent_in_time": 0, "answers": {"model": 100}, "p50_ms": 30.0, "p99_ms": 80.0}
SLOW = {**STEP, "p99_ms": 120.0}


def numbers(paced: dict[str, Any] | None = None, **changes: Any) -> dict[str, Any]:
    """A measurement that passes: 36 answers fit into 382 seconds. Some numbers of the model can be changed."""
    model = {
        "answers": 36, "bad_answers": 0, "unavailable": 0, "busy_seconds": 18.0, "seconds": 382.0, "rest_seconds": 10,
        **changes,
    }
    parts = {"load 1, 4 per second": STEP, "load 2, 8 per second": STEP, "load 1, laptop": {"notes": []}}
    others = {name: {"load 1, 4 per second": SLOW} for name in (OFF, IDLE, NO_PAUSE)}
    return {**others, PACED: parts if paced is None else paced, "models": {PACED: model}}


async def test_the_budget_is_judged_with_the_copilot_at_its_pace_and_nowhere_else() -> None:
    assert judge_busy(numbers(), 100.0, 0.99) == [], "the slow parts of the other situations do not decide"
    [problem] = judge_busy(numbers({"load 1, 4 per second": STEP, "load 2, 8 per second": SLOW}), 100.0, 0.99)
    assert "load 2, 8 per second: p99 is 120.0 ms" in problem


@pytest.mark.parametrize("changes", [{"answers": 30, "busy_seconds": 15.0}, {"unavailable": 1}, {"answers": 0}])
async def test_a_copilot_that_worked_less_than_it_may_proves_nothing(changes: dict[str, Any]) -> None:
    [problem] = judge_busy(numbers(**changes), 100.0, 0.99)
    assert "says nothing about a busy copilot" in problem


async def test_a_measurement_without_a_load_does_not_pass() -> None:
    assert judge_busy(numbers({"load 1, laptop": {"notes": []}}), 100.0, 0.99) == ["no load was measured"]


async def test_every_situation_comes_twice_in_opposite_order_with_the_right_model_and_server() -> None:
    asked = {PACED: 0, NO_PAUSE: 0}
    seen: list[tuple[bool, bool, bool]] = []
    server: list[bool] = []

    def model(name: str, rest_seconds: float) -> BusyModel:
        async def ask(request: Any) -> None:
            asked[name] += 1
            await asyncio.sleep(0.01)
            if request == "bad":
                raise LlmBadAnswer("cut off")

        return BusyModel(ask, ["good", "bad"], rest_seconds)

    async def set_server(running: bool) -> None:
        server.append(running)

    async def send_load() -> dict[str, Any]:
        before = dict(asked)
        await asyncio.sleep(0.2)
        seen.append((server[-1], asked[PACED] > before[PACED], asked[NO_PAUSE] > before[NO_PAUSE]))
        return {"4 per second": {**STEP, "p50_ms": float(len(seen))}}

    models = {PACED: model(PACED, 0.05), NO_PAUSE: model(NO_PAUSE, 0)}
    raw = await measure(send_load, models, set_server, pause_seconds=0.01)
    off, idle, paced, no_pause = (False,) * 3, (True, False, False), (True, True, False), (True, False, True)
    assert seen == [off, idle, paced, no_pause, no_pause, paced, idle, off]
    assert server == [False, True, False], "the server starts and stops once"
    assert ORDER == ORDER[::-1]
    assert {part: step["p50_ms"] for part, step in raw[PACED].items()} == {
        "load 1, 4 per second": 3.0, "load 2, 4 per second": 6.0,
    }
    paced_numbers, other = raw["models"][PACED], raw["models"][NO_PAUSE]
    # One load lasts 0.2 seconds, so more than 0.3 means that both count.
    assert paced_numbers["seconds"] > 0.3 and paced_numbers["bad_answers"] > 0
    assert paced_numbers["answers"] < other["answers"], "the rest makes it slower"


def test_the_load_has_no_overload_and_judges_as_long_as_the_full_measurement() -> None:
    """An overload would still be felt in the next load, and that one would be blamed for it."""
    plan, full = calm_plan(), load_plan()[0]
    assert plan["beyond_rate"] <= max(plan["step_rates"]) == 2 * min(full["step_rates"])
    assert plan["step_seconds"] == full["step_seconds"]


async def test_a_server_that_is_gone_is_counted_and_not_asked_in_a_hurry() -> None:
    async def gone(_request: Any) -> None:
        raise LlmUnavailable("refused")

    async with BusyModel(gone, ["x"], 0) as model:
        await asyncio.sleep(0.05)
    assert model.numbers["unavailable"] == 1 and model.numbers["busy_seconds"] == 0
