# File: tests/unit/test_load_run.py
# Purpose: The load run reads k6's numbers correctly, and a step only counts when everything about it was right.
"""
The dangerous mistake of a load test is a good number that was not earned: the rules answer instead of the model,
requests that were never sent, a peak above a step that failed. Each of these has its own test.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import orjson
import pytest

from api.v1 import decision_scoring
from benchmarks.load_run import (
    ANSWER_KINDS,
    day_the_pipeline_closes,
    judge_step,
    load_plan,
    measure,
    peak_rate,
    read_part,
    run,
)
from decisions import payment_scorer


def _summary(part: str, answers: dict[str, int], p99: float, dropped: int = 0) -> dict[str, Any]:
    """A summary as k6 writes it, with one part. k6 leaves a counter out when nothing was counted."""
    metrics: dict[str, Any] = {
        f"decision_answers{{scenario:{part},kind:{kind}}}": {"values": {"count": count, "rate": 1.0}}
        for kind, count in answers.items()
    }
    answered = sum(count for kind, count in answers.items() if kind != "lost")
    metrics[f"decision_ms{{scenario:{part}}}"] = {
        "values": {"count": answered, "med": 25.04, "p(99)": p99, "max": p99 + 1}
    }
    if dropped:
        metrics[f"dropped_iterations{{scenario:{part}}}"] = {"values": {"count": dropped}}
    return {"metrics": metrics}


def test_the_numbers_of_one_part_are_read_and_the_other_parts_left_out() -> None:
    summary = _summary("step_8", {"model": 470, "rules_timeout": 10}, 61.27, dropped=3)
    summary["metrics"].update(_summary("beyond", {"rules_overload": 900}, 400.0)["metrics"])
    assert read_part(summary, "step_8") == {
        "requests": 480, "not_sent_in_time": 3, "answers": {"model": 470, "rules_timeout": 10},
        "p50_ms": 25.0, "p99_ms": 61.3, "max_ms": 62.3,
    }


def test_a_part_without_any_answer_has_no_time_instead_of_a_time_of_zero() -> None:
    numbers = read_part(_summary("step_8", {"lost": 5}, 0.0), "step_8")
    assert numbers["p99_ms"] is None
    assert len(judge_step(numbers, 100.0, 0.99)) == 3  # lost, no model decision, no time


@pytest.mark.parametrize(("answers", "p99", "dropped", "reason"), [
    ({"model": 1000}, 100.0, 0, None),
    ({"model": 990, "rules_timeout": 10}, 60.0, 0, None),
    ({"model": 989, "rules_timeout": 11}, 60.0, 0, "the model decided"),
    ({"model": 1000}, 100.1, 0, "p99 is"),
    ({"model": 1000}, 60.0, 1, "could not be sent"),
    ({"model": 1000, "lost": 1}, 60.0, 0, "got no answer"),
])
def test_one_wrong_number_is_enough_to_miss_a_step(
    answers: dict[str, int], p99: float, dropped: int, reason: str | None
) -> None:
    reasons = judge_step(read_part(_summary("s", answers, p99, dropped), "s"), 100.0, 0.99)
    assert (reason is None and reasons == []) or (len(reasons) == 1 and reason is not None and reason in reasons[0])


def test_a_step_without_requests_is_not_reached() -> None:
    assert judge_step(read_part({"metrics": {}}, "s"), 100.0, 0.99) == ["no request was sent"]


def test_the_peak_never_lies_above_a_step_that_failed() -> None:
    assert peak_rate({4: [], 8: [], 16: ["p99"], 32: []}) == 8
    assert peak_rate({4: ["p99"], 8: []}) is None


def test_the_day_to_fill_is_one_that_may_be_closed_already() -> None:
    """26 December 21:40 UTC is the 27th, 03:10, in India. The 26th still waits for late events, the 25th does not."""
    assert day_the_pipeline_closes(datetime(2026, 12, 26, 21, 40, tzinfo=timezone.utc)).isoformat() == "2026-12-25"


def test_every_reason_for_the_rules_has_its_own_counter() -> None:
    """A reason without a counter would be hidden in "other"."""
    reasons = {
        payment_scorer.FALLBACK_OVERLOAD, payment_scorer.FALLBACK_TIMEOUT, payment_scorer.FALLBACK_MODEL_ERROR,
        payment_scorer.FALLBACK_ENCODING_ERROR, decision_scoring.PAYEE_RISK_ERROR, decision_scoring.FEATURE_ERROR,
        decision_scoring.FEATURE_NO_WATERMARK, "incomplete_request",
    }
    assert {f"rules_{reason}" for reason in reasons} == set(ANSWER_KINDS) - {"model", "lost", "other"}


class _FakePlant:
    """A plant that answers perfectly, and remembers what it was asked to do."""

    api_url_for_k6 = "http://api:8000"
    prometheus_url = "http://prometheus"
    run_id = "ab" * 8

    def __init__(self, pipeline_survives: bool = True) -> None:
        self.pipeline_survives = pipeline_survives
        self.settings: list[dict[str, Any]] = []
        self.sent: list[tuple[str, bytes, str]] = []
        self.bank_client = self

    async def post(self, path: str, body: bytes, key: str) -> None:
        self.sent.append((path, body, key))

    def bank_access(self) -> dict[str, str]:
        return {"api_key": "key", "signing_secret": "secret"}

    async def use_configuration(self, *, pipeline: bool, live_facts: bool) -> None:
        pass

    async def run_k6(self, settings: dict[str, Any]) -> dict[str, Any]:
        self.settings.append(settings)
        metrics: dict[str, Any] = {}
        for rate in settings["plan"]["step_rates"]:
            metrics |= _summary(f"step_{rate}", {"model": 100}, 50.0 if rate < 16 else 150.0)["metrics"]
        return {"metrics": metrics}

    async def compare_ways(self, payments_per_second: int) -> dict[str, Any]:
        return {"payments_per_second": {"in_process": 60.0}, "pace": payments_per_second}

    async def memory_mib(self) -> dict[str, float]:
        return {"api": 900.0}

    async def fetch(self, query: str, *arguments: Any) -> list[dict[str, Any]]:
        if "status, count" in query:
            return [{"status": "complete", "number": 6}]
        return [{"complaints": 7}]

    def pipeline_running(self) -> bool:
        return self.pipeline_survives

    def pipeline_output(self) -> str:
        return (
            "INFO features.day_close day close run ab bank bank_0 at x: 400 accounts, 400 snapshots written, 400 keys\n"
            "INFO features.live_account_risk live account risk for run ab bank bank_0: 8 accounts scored\n"
            "INFO features.live_account_risk live account risk for run ab bank bank_0: 10 accounts scored\n"
        )

    def now(self) -> datetime:
        return datetime(2026, 12, 27, tzinfo=timezone.utc)

    async def stop(self) -> None:
        pass


@pytest.fixture
def no_charts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The charts have their own tests in test_live_dashboard.py."""
    async def save(*_: Any) -> dict[str, str]:
        return {"data": "x.json", "picture": "x.svg"}

    monkeypatch.setattr("benchmarks.load_run.save_charts", save)
    monkeypatch.setattr("benchmarks.load_run.UNFINISHED_PATH", tmp_path / "unfinished.json")


@pytest.mark.anyio
async def test_a_report_holds_every_configuration_with_its_peak_and_its_live_facts(no_charts: None) -> None:
    plan, configurations, share = load_plan()
    plan |= {"accounts": 3, "step_rates": [4, 8, 16]}
    plant = _FakePlant()
    report = await run(plant, plan, configurations, share)  # type: ignore[arg-type]

    results = report["configurations"]
    assert list(results) == ["decisions_alone", "with_pipeline_and_day_close", "with_tracer_and_live_scoring"]
    assert {result["peak_per_second"] for result in results.values()} == {8}
    assert results["decisions_alone"]["live_facts"] is None
    facts = results["with_tracer_and_live_scoring"]["live_facts"]
    assert facts == {"traces": {"complete": 6}, "complaints": 7, "days_closed": 1, "accounts_in_closed_days": 400,
                     "live_scoring_rounds": 2, "live_scores_written": 18}
    assert report["in_process_mode"]["pace"] == 4  # the festival peak
    # The feed runs with the pipeline, the complaints only with the tracer that answers them.
    assert [(s["feed"], s["complaints"]) for s in plant.settings] == [(False, False), (True, False), (True, True)]
    # Three payments of an earlier day with two sides each, and no request key is used twice.
    assert len({key for _, _, key in plant.sent}) == 6
    assert all(b'"event_time":"2026-12-25T12:00:00+05:30"' in body for _, body, _ in plant.sent)


@pytest.mark.anyio
async def test_a_run_that_breaks_at_its_end_keeps_what_was_measured(
    no_charts: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On 27 December 2026 the last part failed after 24 minutes, and the numbers of the first three were gone."""
    async def breaks(_self: _FakePlant, _pace: int) -> dict[str, Any]:
        raise RuntimeError("the last part broke")

    monkeypatch.setattr(_FakePlant, "compare_ways", breaks)
    plan, configurations, share = load_plan()
    with pytest.raises(RuntimeError, match="the last part broke"):
        await run(_FakePlant(), plan | {"accounts": 3}, configurations, share)  # type: ignore[arg-type]
    kept = orjson.loads((tmp_path / "unfinished.json").read_bytes())
    assert list(kept) == list(configurations)
    assert kept["decisions_alone"]["steps_per_second"]["4"]["p99_ms"] == 50.0


@pytest.mark.anyio
async def test_a_pipeline_that_died_under_the_load_stops_the_run(no_charts: None) -> None:
    """Its last measurements would still be there and look like a plant at rest."""
    plan, configurations, share = load_plan()
    with pytest.raises(RuntimeError, match="stopped during the load"):
        await measure(
            _FakePlant(pipeline_survives=False), "x",  # type: ignore[arg-type]
            configurations["with_pipeline_and_day_close"], plan, share,
        )
