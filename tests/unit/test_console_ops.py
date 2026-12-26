# File: tests/unit/test_console_ops.py
# Purpose: The Ops page repeats the committed load report number by number, and says when there is none (Level 24u).

from pathlib import Path
from typing import Any

import orjson
import pytest

from api.v1 import console_ops
from api.v1.console_ops import LAG_CHARTS, chart_picture_path, get_ops_page
from api.v1.errors import ApiError
from scripts.build_live_dashboard import SECTIONS


def _part(answers: dict[str, int]) -> dict[str, Any]:
    """One part of a run as benchmarks/load_run.py writes it."""
    return {"requests": sum(answers.values()), "not_sent_in_time": 0, "answers": answers, "p50_ms": 30.0,
            "p99_ms": 61.5, "max_ms": 70.0}


@pytest.fixture
def report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """A committed load run with two configurations in a folder of the test."""
    folder = tmp_path / "reports" / "loadtest"
    folder.mkdir(parents=True)
    sections = {section: [{"title": chart.title, "unit": chart.unit, "lines": []} for chart in charts]
                for section, charts in SECTIONS.items()}
    for chart in sections["4. Live facts and the machine"]:
        if chart["title"] == "Age of the facts a decision may use":
            chart["lines"] = [{"name": "bank_0", "points": [[0, 5.0], [5, None], [10, 7.5]]},
                              {"name": "bank_1", "points": [[0, 6.0]]}]
    (folder / "charts.json").write_bytes(orjson.dumps({"sections": sections}))
    (folder / "charts.svg").write_text("<svg/>", encoding="utf-8")

    def result(pipeline: bool) -> dict[str, Any]:
        return {
            "configuration": {"pipeline": pipeline, "live_facts": pipeline}, "peak_per_second": 4,
            "steps_per_second": {
                "4": {**_part({"model": 239, "rules_timeout": 1}), "not_reached_because": []},
                "8": {**_part({"model": 400, "rules_timeout": 50, "rules_overload": 28, "lost": 2}),
                      "not_reached_because": ["2 requests got no answer"]},
            },
            "beyond": _part({"model": 10, "rules_incomplete_request": 90}), "after": _part({"model": 60}),
            "charts": {"data": "reports/loadtest/charts.json", "picture": "reports/loadtest/charts.svg"},
        }

    document = {
        "recorded_at": "2026-12-27T04:00:00+00:00", "recorded_on": "Windows", "commit": "abc", "budget_ms": 100.0,
        "model_share_min": 0.99, "plan": {"beyond_rate": 240},
        "configurations": {"decisions_alone": result(False), "with_everything": result(True)},
        "in_process_mode": {"payments_per_second": {"over_http": 30.0}, "isolation_cost_ms_per_payment": 0.9},
    }
    path = folder / "level_24b_load.json"
    path.write_bytes(orjson.dumps(document))
    monkeypatch.setattr(console_ops, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(console_ops, "REPORT_PATH", path)
    return document


def test_the_page_repeats_the_report(report: dict[str, Any]) -> None:
    page = get_ops_page().report
    assert page is not None
    alone, everything = page.configurations
    assert (alone.name, alone.peak_per_second, page.budget_ms) == ("decisions_alone", 4, 100.0)
    failed = alone.steps[1]
    assert failed.answers.model_dump() == {"requests": 480, "by_model": 400, "by_rules": 78, "lost": 2}
    assert failed.not_reached_because == ["2 requests got no answer"]
    assert (failed.p50_ms, failed.p99_ms) == (30.0, 61.5)
    assert everything.overload.per_second == 240
    assert everything.overload.during.by_rules == 90 and everything.overload.afterwards.by_model == 60


def test_the_age_of_the_live_facts_is_the_highest_point_of_the_saved_chart(report: dict[str, Any]) -> None:
    page = get_ops_page().report
    assert page is not None
    alone, everything = page.configurations
    assert alone.lag == [], "without the pipeline there are no live facts"
    assert {line.title: line.highest for line in everything.lag} == {
        "Rows waiting for the pollers": None, "Age of the facts a decision may use": 7.5,
        "Accounts waiting for a live score": None, "From an event to the score that includes it": None,
    }


def test_the_named_charts_exist_on_the_dashboard() -> None:
    assert set(LAG_CHARTS) <= {chart.title for charts in SECTIONS.values() for chart in charts}


def test_without_a_report_the_page_says_so(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(console_ops, "REPORT_PATH", tmp_path / "none.json")
    assert get_ops_page().report is None


def test_half_a_report_is_refused_instead_of_shown(report: dict[str, Any]) -> None:
    del report["configurations"]["with_everything"]["after"]
    console_ops.REPORT_PATH.write_bytes(orjson.dumps(report))
    with pytest.raises(ApiError) as refused:
        get_ops_page()
    assert refused.value.status == 503 and "after" in str(refused.value.message)


def test_a_picture_is_found_by_the_name_in_the_report_only(report: dict[str, Any]) -> None:
    assert chart_picture_path("with_everything").name == "charts.svg"
    for name in ("../../.env", "charts", "nothing"):
        with pytest.raises(ApiError) as refused:
            chart_picture_path(name)
        assert refused.value.status == 404
