# File: tests/unit/test_copilot_busy_decisions.py
# Purpose: The speed of decisions beside the copilot only counts when the language model really was busy.

import asyncio
from typing import Any

import pytest

from benchmarks.copilot_busy_decisions import BusyModel, judge_busy, measure_twice
from llm.client import LlmBadAnswer, LlmUnavailable

pytestmark = pytest.mark.anyio

STEP = {"requests": 100, "not_sent_in_time": 0, "answers": {"model": 100}, "p50_ms": 30.0, "p99_ms": 80.0}


def numbers(**changes: Any) -> dict[str, Any]:
    """A measurement that passes, with some numbers of the language model changed."""
    model = {"answers": 50, "bad_answers": 0, "unavailable": 0, "busy_seconds": 99.0, "seconds": 100.0, **changes}
    return {"idle": {"4": STEP}, "busy": {"4": STEP, "8": STEP}, "model": model}


async def test_the_budget_is_judged_on_the_run_with_the_busy_model() -> None:
    assert judge_busy(numbers(), 100.0, 0.99) == []
    slow = {**STEP, "p99_ms": 120.0}
    assert judge_busy({**numbers(), "idle": {"4": slow}}, 100.0, 0.99) == []
    [problem] = judge_busy({**numbers(), "busy": {"4": STEP, "8": slow}}, 100.0, 0.99)
    assert "at 8 per second: p99 is 120.0 ms" in problem


@pytest.mark.parametrize("changes", [{"busy_seconds": 50.0}, {"unavailable": 1}, {"answers": 0, "busy_seconds": 0.0}])
async def test_a_model_that_was_not_busy_proves_nothing(changes: dict[str, Any]) -> None:
    [problem] = judge_busy(numbers(**changes), 100.0, 0.99)
    assert "says nothing about a busy copilot" in problem


async def test_a_measurement_without_a_load_does_not_pass() -> None:
    assert judge_busy({**numbers(), "busy": {}}, 100.0, 0.99) == ["no load was measured"]


async def test_the_model_only_works_during_the_second_load_and_without_a_pause() -> None:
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
        return {"4": STEP}

    raw = await measure_twice(send_load, BusyModel(ask, ["good", "bad"]))
    after = len(asked)
    await asyncio.sleep(0.03)
    assert during[0] == 0 and during[1] > 2 and len(asked) == after
    assert raw["model"]["answers"] > 0 and raw["model"]["bad_answers"] > 0
    assert judge_busy(raw, 100.0, 0.99) == []


async def test_a_server_that_is_gone_is_counted_and_not_asked_in_a_hurry() -> None:
    async def gone(_request: Any) -> None:
        raise LlmUnavailable("refused")

    async with BusyModel(gone, ["x"]) as model:
        await asyncio.sleep(0.05)
    assert model.numbers["unavailable"] == 1 and model.numbers["busy_seconds"] == 0
