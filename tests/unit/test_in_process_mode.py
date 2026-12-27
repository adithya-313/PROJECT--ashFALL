# File: tests/unit/test_in_process_mode.py
# Purpose: The comparison of the ways to send a payment is fair, and its sums are right.

from collections import Counter
from types import SimpleNamespace
from typing import Any

import pytest

from benchmarks import in_process_mode
from benchmarks.in_process_mode import Answers, judge_answers, keep_pace, measure_ways, summarise


def test_the_sums_of_the_example_in_the_explanation() -> None:
    seconds = {
        "over_http": [2.0, 2.0, 9.0],  # One disturbed block changes nothing, because the middle one counts.
        "in_process": [1.0, 1.0, 1.0],
        "in_process_without_isolation": [0.9, 0.9, 0.9],
    }
    result = summarise(seconds, per_block=50)
    assert result["payments_per_second"] == {
        "over_http": 25.0, "in_process": 50.0, "in_process_without_isolation": 55.6
    }
    assert result["in_process_times_as_fast"] == 2.0
    assert result["isolation_cost_ms_per_payment"] == 2.0
    assert result["isolation_share_of_the_work"] == 0.1


@pytest.mark.anyio
async def test_the_ways_take_turns_and_no_payment_is_sent_twice() -> None:
    """One way after the other in one go would blame a slow minute of the machine on a single way."""
    order: list[tuple[str, int]] = []

    def way(name: str) -> in_process_mode.SendPayment:
        async def send(number: int) -> None:
            order.append((name, number))
        return send

    seconds = await measure_ways({"a": way("a"), "b": way("b")}, blocks=2, per_block=2)
    assert order == [("a", 0), ("a", 1), ("b", 2), ("b", 3), ("a", 4), ("a", 5), ("b", 6), ("b", 7)]
    assert {name: len(values) for name, values in seconds.items()} == {"a": 2, "b": 2}


class _Clock:
    """A clock that only moves when somebody sleeps or works, so the test needs no real time."""

    def __init__(self) -> None:
        self.now = 100.0

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.anyio
@pytest.mark.parametrize(("work_seconds", "kept", "behind"), [(0.1, True, 0.0), (0.3, True, 0.35), (0.5, False, 1.75)])
async def test_the_pace_is_lost_when_the_work_takes_longer_than_the_time_between_two_payments(
    monkeypatch: pytest.MonkeyPatch, work_seconds: float, kept: bool, behind: float
) -> None:
    """4 per second for 2 seconds: a payment every 0.25 s. With 0.3 s of work the 8th starts 7 x 0.05 s late."""
    clock = _Clock()
    monkeypatch.setattr(in_process_mode, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    monkeypatch.setattr(in_process_mode, "asyncio", SimpleNamespace(sleep=clock.sleep))

    async def work(_: int) -> None:
        await clock.sleep(work_seconds)

    result = await keep_pace(work, per_second=4, seconds=2)
    assert result["payments"] == 8 and result["kept"] is kept
    assert result["most_behind_s"] == pytest.approx(behind, abs=0.002)


@pytest.mark.anyio
async def test_a_decision_by_the_rules_stops_the_comparison() -> None:
    """The rules answer faster than the model, so one way would win without being faster."""

    class Client:
        async def post(self, *_: Any) -> Any:
            return SimpleNamespace(body={"decision_path": "rules", "fallback_reason": "timeout"})

        # After its decision a payment sends its two sides through the same client; their answers are not read.

    answers = Answers()
    await in_process_mode._sender(Client(), "ab" * 8, answers)(1)
    with pytest.raises(RuntimeError, match="the model made only 0 of 1 .*timeout"):
        judge_answers({"over_http": answers}, share=0.99)


@pytest.mark.anyio
async def test_the_model_server_is_the_one_the_container_can_reach(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    config/serving_limits.yaml names the address for programs on the laptop itself (localhost). Inside a container
    localhost is the container, so the address must come from TRITON_HTTP_URL, as it does for the API.
    """
    class ServerFound(Exception):
        """Ends the measurement as soon as the address is known; nothing after it matters here."""

    def note_address(settings: Any, **_: Any) -> None:
        raise ServerFound(settings.triton_http_url)

    monkeypatch.setattr(in_process_mode.config, "triton_http_url", "triton:8000")
    monkeypatch.setattr(in_process_mode, "PaymentScorer", note_address)
    with pytest.raises(ServerFound, match="^triton:8000$"):
        await in_process_mode.run(
            "ab" * 8, "http://api:8000", share=0.99, blocks=1, per_block=1, pace=1, pace_seconds=1
        )


def test_a_rare_answer_by_the_rules_is_listed_and_many_of_them_stop_the_comparison() -> None:
    rare = {"over_http": Answers(495, Counter(incomplete_request=5)), "in_process": Answers(500)}
    assert judge_answers(rare, share=0.99) == {"over_http": {"incomplete_request": 5}, "in_process": {}}
    with pytest.raises(RuntimeError, match="in_process: the model made only 494 of 500 .*model_error"):
        judge_answers({"in_process": Answers(494, Counter(model_error=6))}, share=0.99)
