# File: tests/unit/test_machine_state.py
# Purpose: A speed is only measured on a plugged-in laptop with a free processor, and a wait for it ends.

from collections.abc import Callable
from typing import Any

import pytest

from benchmarks import machine_state
from benchmarks.machine_state import wait_until_calm


class _Clock:
    """A clock that only moves when somebody pauses, so the test does not wait."""

    def __init__(self) -> None:
        self.now = 0.0

    def pause(self, seconds: float) -> None:
        self.now += seconds

    def read(self) -> float:
        return self.now


def _one_after_another(answers: list[Any]) -> Callable[[], Any]:
    """Gives the answers in turn and repeats the last one."""
    return lambda: answers.pop(0) if len(answers) > 1 else answers[0]


def test_it_waits_for_the_plug_and_for_the_processor() -> None:
    clock = _Clock()
    line = wait_until_calm(
        _one_after_another([True, False]), _one_after_another([5.0, 60.0, 20.1, 20.0]), clock.pause, clock.read
    )
    assert line.startswith("the laptop is calm: plugged in, processor 20.0% busy, fixed work ")
    assert clock.now == 3 * machine_state.PAUSE_SECONDS


@pytest.mark.parametrize(
    ("battery", "busy", "reason"), [(True, 1.0, "plug it in"), (False, 80.0, "80.0% busy with other work")]
)
def test_it_gives_up_after_the_limit_and_names_the_reason(battery: bool, busy: float, reason: str) -> None:
    clock = _Clock()
    with pytest.raises(TimeoutError, match=reason):
        wait_until_calm(lambda: battery, lambda: busy, clock.pause, clock.read)
    assert clock.now == machine_state.WAIT_LIMIT_SECONDS


def test_a_system_that_gives_no_answer_stops_nothing() -> None:
    clock = _Clock()
    assert "power unknown, processor unknown" in wait_until_calm(lambda: None, lambda: None, clock.pause, clock.read)


def test_busy_is_the_part_of_the_time_that_was_not_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Of 1,000 new steps 750 were idle, so the processor was 25% busy; the time since the start does not count."""
    monkeypatch.setattr(machine_state, "_processor_times", _one_after_another([(9_000, 10_000), (9_750, 11_000)]))
    assert machine_state.busy_percent(seconds=0) == 25.0


def test_a_time_of_windows_is_put_together_from_its_halves() -> None:
    assert machine_state._FileTime(low=5, high=2).steps() == 2 * 2**32 + 5
