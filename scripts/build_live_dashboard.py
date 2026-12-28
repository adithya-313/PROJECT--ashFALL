# File: scripts/build_live_dashboard.py
# Purpose: Builds the Grafana dashboard "ashFALL live plant" from a short list of its charts (Level 24b).
"""
Grafana reads a dashboard from a JSON file of several hundred lines, most of which is layout. Here a chart is one short
entry of SECTIONS, and this script writes the file:

    python scripts/build_live_dashboard.py

A test compares the file with this list, so run the script after every change. benchmarks/load_run.py reads the same
list to save the charts of a load run, so a saved chart shows exactly what Grafana showed.

The query language is PromQL. The three forms used here:
    rate(x[30s])                     how fast the counter x grew per second, over the last 30 seconds
    sum by (path) (...)              adds up everything except the label "path"
    histogram_quantile(0.99, ...)    the time that 99 of 100 stayed under, estimated from a histogram's groups
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["Chart", "DASHBOARD_PATH", "SECTIONS", "build_dashboard"]

DASHBOARD_PATH = (
    Path(__file__).resolve().parent.parent / "infra" / "grafana" / "provisioning" / "dashboards" / "live_plant.json"
)
PROMETHEUS = {"type": "prometheus", "uid": "prometheus"}


@dataclass(frozen=True)
class Chart:
    """
    One chart.

    Fields:
        title: What it answers, in a few words.
        unit: Grafana's name of the unit: "s" (seconds), "ops" (per second), "percentunit" (0 to 1 as percent), "short"
            (a plain number) or "bytes".
        lines: (name of the line, PromQL query). "{{bank}}" in a name is filled in with the value of that label.
    """

    title: str
    unit: str
    lines: tuple[tuple[str, str], ...]


def _quantile(share: float, histogram: str) -> str:
    """The PromQL for "this share of the values stayed under", for example 0.99 of ashfall_decision_seconds."""
    return f"histogram_quantile({share}, sum by (le) (rate({histogram}_bucket[30s])))"


SECTIONS: dict[str, tuple[Chart, ...]] = {
    "1. Decisions and latency against the budget": (
        Chart("Decisions per second, by the way they were made", "ops", (
            ("{{path}}", "sum by (path) (rate(ashfall_decisions_total[30s]))"),
        )),
        Chart("Time of a decision, budget 100 ms", "s", (
            ("half stay under", _quantile(0.5, "ashfall_decision_seconds")),
            ("99 of 100 stay under", _quantile(0.99, "ashfall_decision_seconds")),
            ("budget", "vector(0.1)"),
        )),
        Chart("Share of decisions within the budget", "percentunit", (
            ("within 100 ms", 'sum(rate(ashfall_decision_seconds_bucket{le="0.1"}[30s]))'
                              " / sum(rate(ashfall_decision_seconds_count[30s]))"),
            ("needed", "vector(0.99)"),
        )),
    ),
    "2. Fallbacks and overload": (
        Chart("Decisions made by the rules, by reason", "ops", (
            ("{{reason}}", 'sum by (reason) (rate(ashfall_decisions_total{path="rules"}[30s]))'),
        )),
        Chart("Share made by the rules", "percentunit", (
            ("rules", '(sum(rate(ashfall_decisions_total{path="rules"}[30s])) or vector(0))'
                      " / sum(rate(ashfall_decisions_total[30s]))"),
        )),
        Chart("Errors, and registry questions that ran out of time", "ops", (
            ("errors", 'sum(rate(http_requests_total{status="5xx"}[30s])) or vector(0)'),
            ("registry questions out of time", "sum(rate(ashfall_registry_timeouts_total[30s])) or vector(0)"),
        )),
    ),
    "3. The analysts' queue": (
        Chart("Open cases against what a bank can review in a day", "short", (
            ("open, {{bank}}", "ashfall_cases_open"),
            ("per day", "max(ashfall_cases_per_day)"),
        )),
        Chart("Labels that have arrived, by source", "short", (
            ("{{source}}", "sum by (source) (ashfall_labels_known)"),
        )),
    ),
    "4. Live facts and the machine": (
        Chart("Rows waiting for the pollers", "short", (
            ("{{bank}} {{source}}", "ashfall_poller_rows_waiting"),
        )),
        Chart("Age of the facts a decision may use", "s", (("{{bank}}", "ashfall_watermark_age_seconds"),)),
        Chart("Accounts waiting for a live score", "short", (("{{bank}}", "ashfall_accounts_awaiting_score"),)),
        Chart("From an event to the score that includes it", "s", (
            ("half stay under", _quantile(0.5, "ashfall_live_score_delay_seconds")),
            ("99 of 100 stay under", _quantile(0.99, "ashfall_live_score_delay_seconds")),
        )),
        Chart("Live scores missing for the tracer (1 = missing)", "short", (
            ("missing", "max(ashfall_live_scores_unavailable)"),
        )),
        Chart("GPU in use", "percent", (("GPU", "max(gpu_utilization_percent)"),)),
        Chart("Memory of the graphics card", "decmbytes", (("in use", "max(gpu_vram_used_mb)"),)),
        Chart("Memory of the API", "bytes", (("all processes", "sum(ashfall_api_memory_bytes)"),)),
    ),
}


def _panel(chart: Chart, number: int, x: int, y: int, width: int) -> dict[str, Any]:
    """One chart in Grafana's own form. x, y and width are places in a grid of 24 columns."""
    return {
        "id": number,
        "type": "timeseries",
        "title": chart.title,
        "datasource": PROMETHEUS,
        "gridPos": {"h": 8, "w": width, "x": x, "y": y},
        "fieldConfig": {
            "defaults": {"unit": chart.unit, "min": 0, "custom": {"lineWidth": 2, "fillOpacity": 10}},
            "overrides": [],
        },
        "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
        "targets": [
            {"datasource": PROMETHEUS, "expr": query, "legendFormat": name, "refId": chr(ord("A") + position)}
            for position, (name, query) in enumerate(chart.lines)
        ],
    }


def build_dashboard() -> dict[str, Any]:
    """Puts the sections under each other, three charts to a row (two when a section has only two)."""
    panels: list[dict[str, Any]] = []
    y = 0
    for section, charts in SECTIONS.items():
        panels.append({
            "id": len(panels) + 1, "type": "row", "title": section, "collapsed": False, "panels": [],
            "gridPos": {"h": 1, "w": 24, "x": 0, "y": y},
        })
        y += 1
        per_row = min(len(charts), 3)
        width = 24 // per_row
        for position, chart in enumerate(charts):
            column = position % per_row
            row = position // per_row
            panels.append(_panel(chart, len(panels) + 1, column * width, y + row * 8, width))
        y += 8 * ((len(charts) + per_row - 1) // per_row)
    return {
        "uid": "ashfall-live-plant",
        "title": "ashFALL live plant",
        "tags": ["ashfall", "level-24"],
        "schemaVersion": 39,
        "refresh": "5s",
        "time": {"from": "now-30m", "to": "now"},
        "panels": panels,
    }


def main() -> None:
    """Writes the dashboard file."""
    DASHBOARD_PATH.write_text(json.dumps(build_dashboard(), indent=2) + "\n", encoding="utf-8")
    print(f"written: {DASHBOARD_PATH}")


if __name__ == "__main__":
    main()
