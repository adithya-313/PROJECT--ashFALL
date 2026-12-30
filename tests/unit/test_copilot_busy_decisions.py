# File: tests/unit/test_copilot_busy_decisions.py
# Purpose: The speed of decisions beside the copilot only counts when the language model really was busy.

import asyncio
from typing import Any

import pytest

from benchmarks.copilot_busy_decisions import BusyModel, calm_plan, judge_busy, measure, processor_limits
from benchmarks.load_run import load_plan
from llm.client import LlmBadAnswer, LlmUnavailable

pytestmark = pytest.mark.anyio

STEP = {"requests": 100, "not_sent_in_time": 0, "answers": {"model": 100}, "p50_ms": 30.0, "p99_ms": 80.0}


def numbers(**changes: Any) -> dict[str, Any]:
    """A measurement that passes, with some numbers of the language model changed."""
    model = {"answers": 50, "bad_answers": 0, "unavailable": 0, "busy_seconds": 99.0, "seconds": 100.0, **changes}
    busy = {"load 1, 4 per second": STEP, "load 2, 8 per second": STEP}
    return {"idle": {"4": STEP}, "busy": busy, "model": model}


async def test_the_budget_is_judged_on_the_run_with_the_busy_model() -> None:
    assert judge_busy(numbers(), 100.0, 0.99) == []
    slow = {**STEP, "p99_ms": 120.0}
    assert judge_busy({**numbers(), "idle": {"4": slow}}, 100.0, 0.99) == []
    late = {"load 1, 4 per second": STEP, "load 2, 8 per second": slow}
    [problem] = judge_busy({**numbers(), "busy": late}, 100.0, 0.99)
    assert "load 2, 8 per second: p99 is 120.0 ms" in problem


@pytest.mark.parametrize("changes", [{"busy_seconds": 50.0}, {"unavailable": 1}, {"answers": 0, "busy_seconds": 0.0}])
async def test_a_model_that_was_not_busy_proves_nothing(changes: dict[str, Any]) -> None:
    [problem] = judge_busy(numbers(**changes), 100.0, 0.99)
    assert "says nothing about a busy copilot" in problem


async def test_a_measurement_without_a_load_does_not_pass() -> None:
    assert judge_busy({**numbers(), "busy": {}}, 100.0, 0.99) == ["no load was measured"]


async def test_idle_and_busy_take_turns_and_the_model_only_works_in_the_busy_ones() -> None:
    asked: list[Any] = []
    during: list[int] = []

    async def ask(request: Any) -> None:
        asked.append(request)
        await asyncio.sleep(0.01)
        if request == "bad":
            raise LlmBadAnswer("cut off")

    async def send_load() -> dict[str, Any]:
        before = len(asked)
        await asyncio.sleep(0.2)
        during.append(len(asked) - before)
        return {"4 per second": {**STEP, "p50_ms": float(len(during))}}

    raw = await measure(send_load, BusyModel(ask, ["good", "bad"]), pause_seconds=0.03)
    assert [count > 2 for count in during] == [False, True, False, True]
    assert during[0] == during[2] == 0 and sum(during) == len(asked), "it also stops in the pauses"
    assert {part: step["p50_ms"] for part, step in raw["idle"].items()} == {
        "load 1, 4 per second": 1.0, "load 2, 4 per second": 3.0
    }
    assert {part: step["p50_ms"] for part, step in raw["busy"].items()} == {
        "load 1, 4 per second": 2.0, "load 2, 4 per second": 4.0
    }
    # One load lasts 0.2 seconds. A sleep can end a fraction of a millisecond early, so two are not exactly 0.4.
    assert raw["model"]["seconds"] > 0.3, "the time of both busy loads counts"
    assert raw["model"]["answers"] > 0 and raw["model"]["bad_answers"] > 0
    assert judge_busy(raw, 100.0, 0.99) == []


def test_the_load_has_no_overload_and_judges_as_long_as_the_full_measurement() -> None:
    """An overload would still be felt in the next load, and that one would be blamed for it."""
    plan, full = calm_plan(), load_plan()[0]
    assert plan["beyond_rate"] <= max(plan["step_rates"]) == 2 * min(full["step_rates"])
    assert plan["step_seconds"] == full["step_seconds"]


def test_payments_come_before_the_language_model() -> None:
    share, threads = processor_limits()
    assert share < 1024 and threads == 2


async def test_a_server_that_is_gone_is_counted_and_not_asked_in_a_hurry() -> None:
    async def gone(_request: Any) -> None:
        raise LlmUnavailable("refused")

    async with BusyModel(gone, ["x"]) as model:
        await asyncio.sleep(0.05)
    assert model.numbers["unavailable"] == 1 and model.numbers["busy_seconds"] == 0
