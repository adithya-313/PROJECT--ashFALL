# File: api/v1/console_ops.py
# Purpose: What the Ops page shows: the saved result of the load run, in the words and order of the page (Level 24u).
"""
The page shows a committed measurement of the author's laptop, not the state of the running plant. That is on purpose:
a number that changes while one looks at it cannot be compared with a report. The live picture is Grafana.

Two files are read, both written by benchmarks/load_run.py:
    reports/loadtest/level_24b_load.json              the times, the answers and the peak of every configuration
    reports/loadtest/level_24b_<configuration>.json   the lines of the dashboard's charts during that configuration
Nothing is measured, estimated or filled in here. The only sums are "by the rules", which adds up the reasons, and the
highest point of a chart's lines.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson

from api.v1.console_models import ConsoleModel
from api.v1.errors import ApiError

__all__ = ["OpsResponse", "chart_picture_path", "get_ops_page"]

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "reports" / "loadtest" / "level_24b_load.json"

#: The charts that say how old the live facts were. The names are those of scripts/build_live_dashboard.py.
LAG_CHARTS = (
    "Rows waiting for the pollers",
    "Age of the facts a decision may use",
    "Accounts waiting for a live score",
    "From an event to the score that includes it",
)


class AnswerCounts(ConsoleModel):
    """How the requests of one part of the run ended. `lost` got no answer within the caller's patience."""

    requests: int
    by_model: int
    by_rules: int
    lost: int


class LoadStep(ConsoleModel):
    """One pace that was held for a while. `not_reached_because` is empty when everything about it was right."""

    per_second: int
    answers: AnswerCounts
    not_sent_in_time: int
    p50_ms: float | None
    p99_ms: float | None
    not_reached_because: list[str]


class Overload(ConsoleModel):
    """A pace far beyond the capacity, and the calm time after it."""

    per_second: int
    during: AnswerCounts
    afterwards: AnswerCounts


class LagLine(ConsoleModel):
    """The highest point of one chart about the live facts. `unit` is "s" for seconds and "short" for a number."""

    title: str
    unit: str
    highest: float | None


class LoadConfiguration(ConsoleModel):
    """One of the three ways the plant was run, with everything that was measured in it."""

    name: str
    with_pipeline: bool
    with_live_facts: bool
    peak_per_second: int | None
    steps: list[LoadStep]
    overload: Overload
    lag: list[LagLine]


class InProcessMode(ConsoleModel):
    """Payments per second with and without HTTP, and the cost of row-level security. A pace, never a waiting time."""

    payments_per_second: dict[str, float]
    isolation_cost_ms_per_payment: float


class LoadReport(ConsoleModel):
    """The committed load run."""

    recorded_at: str
    recorded_on: str
    commit: str
    budget_ms: float
    model_share_min: float
    configurations: list[LoadConfiguration]
    in_process: InProcessMode


class OpsResponse(ConsoleModel):
    """The Ops page. `report` is null as long as no load run was committed; that is a normal state."""

    report: LoadReport | None


def _answers(part: dict[str, Any]) -> AnswerCounts:
    """Adds up the reasons of the rules. Example: {"model": 90, "rules_timeout": 8, "lost": 2} -> 90, 8 and 2."""
    answers: dict[str, int] = part["answers"]
    return AnswerCounts(
        requests=part["requests"],
        by_model=answers.get("model", 0),
        by_rules=sum(count for name, count in answers.items() if name.startswith("rules_")),
        lost=answers.get("lost", 0),
    )


def _lag(sections: dict[str, list[dict[str, Any]]]) -> list[LagLine]:
    """The highest point of each of LAG_CHARTS, or None for a chart without points."""
    charts = {chart["title"]: chart for section in sections.values() for chart in section}
    lines = []
    for title in LAG_CHARTS:
        chart = charts[title]
        values = [value for line in chart["lines"] for _, value in line["points"] if value is not None]
        lines.append(LagLine(title=title, unit=chart["unit"], highest=max(values, default=None)))
    return lines


def _configuration(name: str, result: dict[str, Any], plan: dict[str, Any]) -> LoadConfiguration:
    """Puts one configuration of the report into the page's form."""
    charts = orjson.loads((REPO_ROOT / result["charts"]["data"]).read_bytes())
    return LoadConfiguration(
        name=name,
        with_pipeline=result["configuration"]["pipeline"],
        with_live_facts=result["configuration"]["live_facts"],
        peak_per_second=result["peak_per_second"],
        steps=[
            LoadStep(
                per_second=int(rate), answers=_answers(step), not_sent_in_time=step["not_sent_in_time"],
                p50_ms=step["p50_ms"], p99_ms=step["p99_ms"], not_reached_because=step["not_reached_because"],
            )
            for rate, step in result["steps_per_second"].items()
        ],
        overload=Overload(
            per_second=plan["beyond_rate"], during=_answers(result["beyond"]), afterwards=_answers(result["after"])
        ),
        # Without the pipeline there are no live facts, so their charts are empty and would only show dashes.
        lag=_lag(charts["sections"]) if result["configuration"]["pipeline"] else [],
    )


def get_ops_page() -> OpsResponse:
    """
    Reads the committed load report. Without one the answer is a page without a report. A report whose files are
    incomplete answers 503, naming the problem, because half a report would look like a whole one.
    """
    if not REPORT_PATH.is_file():
        return OpsResponse(report=None)
    try:
        report = orjson.loads(REPORT_PATH.read_bytes())
        in_process = report["in_process_mode"]
        return OpsResponse(report=LoadReport(
            recorded_at=report["recorded_at"], recorded_on=report["recorded_on"], commit=report["commit"],
            budget_ms=report["budget_ms"], model_share_min=report["model_share_min"],
            configurations=[
                _configuration(name, result, report["plan"]) for name, result in report["configurations"].items()
            ],
            in_process=InProcessMode(
                payments_per_second=in_process["payments_per_second"],
                isolation_cost_ms_per_payment=in_process["isolation_cost_ms_per_payment"],
            ),
        ))
    except (OSError, KeyError, ValueError) as error:
        raise ApiError(
            503, "load_report_unreadable", f"The load report is incomplete: {type(error).__name__}: {error}"
        ) from error


def chart_picture_path(configuration: str) -> Path:
    """
    The saved picture of one configuration's charts. The name is looked up in the report and never used as a path, so
    "../../.env" is simply unknown. Raises ApiError 404 for an unknown name or a missing picture.
    """
    if REPORT_PATH.is_file():
        result = orjson.loads(REPORT_PATH.read_bytes())["configurations"].get(configuration)
        if result is not None and (REPO_ROOT / result["charts"]["picture"]).is_file():
            return REPO_ROOT / str(result["charts"]["picture"])
    raise ApiError(404, "chart_not_found", "No saved charts for this configuration")
