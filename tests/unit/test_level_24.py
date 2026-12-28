# File: tests/unit/test_level_24.py
# Purpose: The judges of the Level 24 showcase refuse every way in which the plant can fail.
"""
Each test starts from numbers of a healthy plant and changes one thing. When a judge would forget a rule, exactly one
of these cases would pass and turn red.
"""

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import orjson
import pytest

from showcase import level_24_checks as c


def _step(model: int, p99: float = 60.0) -> dict[str, Any]:
    """A part of a k6 run in which the model made every decision."""
    return {"requests": model, "not_sent_in_time": 0, "answers": {"model": model}, "p50_ms": 30.0, "p99_ms": p99,
            "max_ms": p99 + 5}


HEALTHY: dict[str, Any] = {
    "24-1": {
        "steps_per_second": {"4": _step(120), "8": _step(240)},
        "beyond_per_second": 240,
        "beyond": {"requests": 3000, "answers": {"model": 1000, "rules_incomplete_request": 2000}},
        "after": {"requests": 120, "answers": {"model": 120}},
    },
    "24-2": {"repetitions": 5, "bursts": {
        size: {"answers": {"model": int(size) * 5}, "ten_calm_ones_after": {"model": 10}} for size in ("8", "16", "32")
    }},
    "24-3": {"scored_after_seconds": 7.0, "score_includes_facts_up_to": "2026-12-27T03:00:05+00:00",
             "payment_time": "2026-12-27T03:00:00+00:00", "payments_sent_to_the_topic": 1},
    "24-4": {
        "phases": {"before": {"model": 80}, "while_stopped": {"rules:model_error": 80}, "after": {"model": 80}},
        "live_scoring": {"tries_without_the_model": 4, "rounds_after_it_came_back": 9, "pipeline_still_running": True},
    },
}


def test_a_healthy_plant_passes_every_check() -> None:
    texts = {check_id: judge(HEALTHY) for check_id, judge in c.JUDGES.items()}
    assert texts["24-1"] == "4/s: p50 30.0 ms, p99 60.0 ms, 8/s: p50 30.0 ms, p99 60.0 ms (budget 100 ms)"
    assert "0 dropped" in texts["24-2"] and "2000 decisions by the rules" in texts["24-2"]
    assert texts["24-3"] == "scored 7.0 s after the payment, with no further message"
    assert texts["24-4"].startswith("while stopped 80 of 80 by the rules")


Change = Callable[[dict[str, Any]], Any]
FAULTS: list[tuple[str, str, Change]] = [
    ("24-1", "p99 is", lambda n: n["24-1"]["steps_per_second"]["8"].update(p99_ms=100.5)),
    ("24-1", "the steps are", lambda n: n["24-1"]["steps_per_second"].pop("8")),
    ("24-2", "dropped requests",
     lambda n: n["24-2"]["bursts"]["32"].update(answers={"model": 159, "lost:ReadError": 1})),
    ("24-2", "results for 160 requests", lambda n: n["24-2"]["bursts"]["32"].update(answers={"model": 159})),
    ("24-2", "the bursts are", lambda n: n["24-2"]["bursts"].pop("32")),
    ("24-2", "did not take over again",
     lambda n: n["24-2"]["bursts"]["16"].update(ten_calm_ones_after={"model": 9, "rules:timeout": 1})),
    ("24-2", "were no overload", lambda n: n["24-1"]["beyond"].update(answers={"model": 3000})),
    ("24-2", "after the overload the model",
     lambda n: n["24-1"]["after"].update(answers={"rules_incomplete_request": 120})),
    ("24-3", "never got a live score", lambda n: n["24-3"].update(scored_after_seconds=None)),
    ("24-3", "was not quiet", lambda n: n["24-3"].update(payments_sent_to_the_topic=2)),
    ("24-3", "only includes facts up to",
     lambda n: n["24-3"].update(score_includes_facts_up_to="2026-12-27T02:59:59+00:00")),
    ("24-4", "without an answer", lambda n: n["24-4"]["phases"].update(while_stopped={"lost:500": 1, "rules:x": 79})),
    ("24-4", "although it was stopped", lambda n: n["24-4"]["phases"].update(while_stopped={"model": 80})),
    ("24-4", "after the outage", lambda n: n["24-4"]["phases"].update(after={"rules:model_error": 80})),
    ("24-4", "never noticed", lambda n: n["24-4"]["live_scoring"].update(tries_without_the_model=0)),
    ("24-4", "did not survive", lambda n: n["24-4"]["live_scoring"].update(pipeline_still_running=False)),
    ("24-4", "no account was scored", lambda n: n["24-4"]["live_scoring"].update(rounds_after_it_came_back=0)),
]


@pytest.mark.parametrize(("check_id", "reason", "change"), FAULTS, ids=[f"{f[0]} {f[1]}" for f in FAULTS])
def test_one_fault_is_enough_to_fail(check_id: str, reason: str, change: Change) -> None:
    numbers = copy.deepcopy(HEALTHY)
    change(numbers)
    with pytest.raises(Exception, match=reason):
        c.JUDGES[check_id](numbers)


def test_evidence_is_judged_again_and_refused_when_a_file_changed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(c, "EVIDENCE_PATH", tmp_path / "evidence.json")
    c.write_evidence(HEALTHY)
    assert c.read_evidence()["checks"] == HEALTHY

    document = orjson.loads(c.EVIDENCE_PATH.read_bytes())
    document["inputs_sha256"]["features/registry_prefetch.py"] = "of an older version"
    c.EVIDENCE_PATH.write_bytes(orjson.dumps(document))
    with pytest.raises(Exception, match="registry_prefetch"):
        c.read_evidence()


def test_a_failed_run_does_not_replace_the_evidence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(c, "EVIDENCE_PATH", tmp_path / "evidence.json")
    broken = copy.deepcopy(HEALTHY)
    broken["24-4"]["phases"]["after"] = {"rules:model_error": 80}
    with pytest.raises(Exception, match="after the outage"):
        c.write_evidence(broken)
    assert not c.EVIDENCE_PATH.exists()


@pytest.mark.anyio
async def test_the_numbers_of_a_failed_run_are_kept_apart(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without them the reason of a failure on the laptop could only be guessed. They are never taken for evidence."""
    slow = copy.deepcopy(HEALTHY)
    slow["24-1"]["steps_per_second"]["8"]["p99_ms"] = 104.8

    async def measured() -> dict[str, Any]:
        return slow

    monkeypatch.setattr(c, "measure_plant", measured)
    monkeypatch.setattr(c, "is_quick", lambda: False)
    monkeypatch.setattr(c, "_MEASURED", {})
    monkeypatch.setattr(c, "EVIDENCE_PATH", tmp_path / "evidence.json")
    monkeypatch.setattr(c, "UNJUDGED_PATH", tmp_path / "unjudged.json")
    with pytest.raises(Exception, match="104.8 ms"):
        await c.plant_check("24-1")(None)
    assert orjson.loads(c.UNJUDGED_PATH.read_bytes()) == slow
    assert not c.EVIDENCE_PATH.exists()


@pytest.fixture
def report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """A complete load report whose charts lie in a folder of the test."""
    monkeypatch.setattr(c, "REPO_ROOT", tmp_path)
    sections = {
        section: [{"title": chart.title, "unit": chart.unit, "lines": [{"name": "x", "points": [[0, 1]]}]}
                  for chart in charts]
        for section, charts in c.SECTIONS.items()
    }
    (tmp_path / "charts.json").write_bytes(orjson.dumps({"sections": sections}))
    (tmp_path / "charts.svg").write_text("<svg/>", encoding="utf-8")
    plan, configurations, _ = c.load_plan()
    steps = {str(rate): _step(rate * 60, 60.0 if rate <= 16 else 140.0) for rate in plan["step_rates"]}
    result = {"steps_per_second": steps, "peak_per_second": 16,
              "charts": {"data": "charts.json", "picture": "charts.svg"}}
    return {
        "budget_ms": 100.0, "configurations": {name: copy.deepcopy(result) for name in configurations},
        "in_process_mode": {"payments_per_second": {"over_http": 30.0, "in_process": 60.0, "without": 62.0}},
    }


def test_a_complete_report_is_accepted_and_names_the_peaks(report: dict[str, Any]) -> None:
    assert "decisions alone 16/s, p99 60.0 ms" in c.judge_report(report)


@pytest.mark.parametrize(("reason", "change"), [
    ("judged by", lambda r: r.update(budget_ms=200.0)),
    ("a configuration is missing", lambda r: r["configurations"].pop("with_tracer_and_live_scoring")),
    ("the peak is 16", lambda r: r["configurations"]["decisions_alone"].update(peak_per_second=64)),
    ("festival peak", lambda r: r["configurations"]["decisions_alone"]["steps_per_second"]["4"].update(p99_ms=101.0)),
    ("is missing", lambda r: r["configurations"]["decisions_alone"]["charts"].update(picture="gone.svg")),
    ("in-process", lambda r: r["in_process_mode"].update(payments_per_second={})),
])
def test_an_incomplete_or_flattering_report_is_refused(report: dict[str, Any], reason: str, change: Change) -> None:
    change(report)
    with pytest.raises(Exception, match=reason):
        c.judge_report(report)


def test_charts_without_decisions_are_refused(report: dict[str, Any], tmp_path: Path) -> None:
    document = orjson.loads((tmp_path / "charts.json").read_bytes())
    next(iter(document["sections"].values()))[0]["lines"] = []
    (tmp_path / "charts.json").write_bytes(orjson.dumps(document))
    with pytest.raises(Exception, match="is empty"):
        c.judge_report(report)
