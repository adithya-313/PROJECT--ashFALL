# File: tests/unit/test_bank_pipeline.py
# Purpose: Unit tests for the live bank feature pipeline's day selection and polling loop (A-075 d).
"""Unit tests for features/bank_pipeline.py."""

from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

import features.bank_pipeline as bank_pipeline
from features.account_keys import get_default_settings
from features.account_summaries import IST
from features.bank_pipeline import days_to_close, run_bank_feature_pipeline

RUN_ID = "66db9aa439b092ee"


def _ist(year: int, month: int, day: int, hour: int = 0) -> datetime:
    """An IST instant."""
    return datetime(year, month, day, hour, tzinfo=IST)


def test_days_to_close_returns_finished_ist_midnights_in_order() -> None:
    """Every finished unclosed midnight is returned oldest first, at IST midnight."""
    due = days_to_close(
        clock_now=_ist(2026, 11, 29, 6),
        last_closed=_ist(2026, 11, 26),
        allowed_lateness_seconds=0,
    )

    assert due == [_ist(2026, 11, 27), _ist(2026, 11, 28), _ist(2026, 11, 29)]
    assert all(boundary.tzinfo is IST and boundary.hour == 0 for boundary in due)


def test_days_to_close_waits_for_allowed_lateness() -> None:
    """A boundary inside the lateness window is not due yet; one exactly at its edge is."""
    clock_now = _ist(2026, 11, 29, 0)
    last_closed = _ist(2026, 11, 28)

    # The 29th's midnight is one second inside the lateness window, so it is not due yet.
    assert days_to_close(clock_now, last_closed, allowed_lateness_seconds=1) == []
    assert days_to_close(clock_now, last_closed, allowed_lateness_seconds=0) == [
        _ist(2026, 11, 29),
    ]


def test_days_to_close_is_empty_when_nothing_new_finished() -> None:
    """No boundary is due before the next midnight passes the lateness window."""
    assert days_to_close(_ist(2026, 11, 26, 12), _ist(2026, 11, 26), 0) == []


def test_days_to_close_refuses_naive_datetimes_and_negative_lateness() -> None:
    """A naive timestamp would silently shift every boundary, so it is refused."""
    with pytest.raises(ValueError, match="clock_now must be timezone-aware"):
        days_to_close(datetime(2026, 11, 29, 6), _ist(2026, 11, 26), 0)
    with pytest.raises(ValueError, match="last_closed must be timezone-aware"):
        days_to_close(_ist(2026, 11, 29, 6), datetime(2026, 11, 26), 0)
    with pytest.raises(ValueError, match="non-negative"):
        days_to_close(_ist(2026, 11, 29, 6), _ist(2026, 11, 26), -1)


@pytest.mark.anyio
async def test_pipeline_closes_each_day_once_and_sleeps_the_poll_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each due day is closed once, the bank's marker advances, and every tick sleeps the interval."""
    settings = replace(
        get_default_settings(),
        allowed_lateness_seconds=0,
        live_pipeline_poll_interval_seconds=0.15,
    )
    closed: list[tuple[str, datetime]] = []

    async def fake_close(pg: Any, redis: Any, **kwargs: Any) -> Any:
        closed.append((kwargs["bank_id"], kwargs["boundary"]))
        return SimpleNamespace(lock_acquired=True)

    monkeypatch.setattr(bank_pipeline, "close_bank_day", fake_close)

    class TwoTicks:
        """Stop event that lets the loop run twice."""

        def __init__(self) -> None:
            self.ticks = 0

        def is_set(self) -> bool:
            return self.ticks >= 2

    stop = TwoTicks()
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        stop.ticks += 1

    closed_through = {"bank_0": _ist(2026, 11, 27)}
    await run_bank_feature_pipeline(
        pg=object(),
        redis_client=object(),
        run_id=RUN_ID,
        banks=["bank_0"],
        scorer=SimpleNamespace(),
        closed_through=closed_through,
        settings=settings,
        clock=lambda: _ist(2026, 11, 29, 6),
        stop_event=stop,
        sleep=fake_sleep,
    )

    assert closed == [("bank_0", _ist(2026, 11, 28)), ("bank_0", _ist(2026, 11, 29))]
    assert closed_through["bank_0"] == _ist(2026, 11, 29)
    assert sleeps == [0.15, 0.15]


@pytest.mark.anyio
async def test_pipeline_refuses_a_bank_without_a_starting_boundary() -> None:
    """The loop never invents where a bank's closing starts."""
    with pytest.raises(ValueError, match="no starting boundary"):
        await run_bank_feature_pipeline(
            pg=object(),
            redis_client=object(),
            run_id=RUN_ID,
            banks=["bank_1"],
            scorer=SimpleNamespace(),
            closed_through={},
            settings=get_default_settings(),
        )


@pytest.mark.anyio
async def test_a_day_closes_only_after_its_payments_were_consumed(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    The wall clock says the day is long over, but it closes only once the bank's watermark passes the day end plus
    the allowed lateness. The close is also told to read the shared (not run-scoped) watermarks.
    """
    settings = replace(get_default_settings(), live_pipeline_poll_interval_seconds=0.01)
    day_end = _ist(2026, 11, 28)
    needed = day_end + timedelta(seconds=settings.allowed_lateness_seconds)
    watermarks = iter([None, needed - timedelta(seconds=1), needed])
    closed: list[tuple[datetime, bool]] = []
    ticks: list[float] = []

    async def fake_close(pg: Any, redis: Any, **kwargs: Any) -> Any:
        closed.append((kwargs["boundary"], kwargs["run_scoped_watermarks"]))
        return SimpleNamespace(lock_acquired=True)

    async def fake_sleep(seconds: float) -> None:
        ticks.append(seconds)

    monkeypatch.setattr(bank_pipeline, "close_bank_day", fake_close)
    closed_after_tick: list[int] = []

    class ThreeTicks:
        def is_set(self) -> bool:
            if ticks:
                closed_after_tick.append(len(closed))
            return len(ticks) >= 3

    await run_bank_feature_pipeline(
        pg=object(),
        redis_client=object(),
        run_id=RUN_ID,
        banks=["bank_0"],
        scorer=SimpleNamespace(),
        closed_through={"bank_0": _ist(2026, 11, 27)},
        settings=settings,
        clock=lambda: _ist(2027, 1, 1),
        consumed_through=lambda bank_id: next(watermarks),
        run_scoped_watermarks=False,
        stop_event=ThreeTicks(),
        sleep=fake_sleep,
    )

    assert closed_after_tick == [0, 0, 1]
    assert closed == [(day_end, False)]
