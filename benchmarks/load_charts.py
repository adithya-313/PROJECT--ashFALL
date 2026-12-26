# File: benchmarks/load_charts.py
# Purpose: Saves the dashboard's charts of one load run as a data file and as a picture (Level 24b).
"""
Grafana shows live numbers and forgets them after a while. A report needs charts that stay. So after a run this file
asks Prometheus the very same questions as the dashboard (scripts/build_live_dashboard.py, SECTIONS), and writes
    reports/loadtest/level_24b_<configuration>.json    every line of every chart as numbers
    reports/loadtest/level_24b_<configuration>.svg     the charts as one picture, which a browser can open

SVG is a picture written as text. No drawing library is needed for it, and it stays sharp at any size.
"""

from __future__ import annotations

import math
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import httpx
import orjson

from scripts.build_live_dashboard import SECTIONS, Chart

__all__ = ["CHART_FOLDER", "draw_charts", "read_charts", "save_charts"]

REPO_ROOT = Path(__file__).resolve().parent.parent
CHART_FOLDER = REPO_ROOT / "reports" / "loadtest"

#: Seconds between two points of a line. Prometheus itself reads the plant every 5 seconds.
SECONDS_BETWEEN_POINTS = 5

# The picture: two charts to a row. All sizes are in the picture's own units, which a browser shows as pixels.
CHART_WIDTH, CHART_HEIGHT, MARGIN = 560, 190, 24
PLOT_LEFT, PLOT_TOP, PLOT_BOTTOM = 62, 34, 34
COLOURS = ("#2f6fde", "#d9822b", "#2e9e6b", "#b4458c", "#7a6fd0", "#8a8f98", "#c0392b", "#16868f")
LARGEST_NAMES_SHOWN = 4

Line = dict[str, Any]


def _name_of(pattern: str, labels: dict[str, str]) -> str:
    """Fills "{{bank}}" in a line's name with the label's value, as Grafana does."""
    for label, value in labels.items():
        pattern = pattern.replace("{{" + label + "}}", value)
    return pattern


async def read_charts(prometheus_url: str, started: datetime, ended: datetime) -> dict[str, list[dict[str, Any]]]:
    """
    Asks Prometheus for every chart of the dashboard between two moments.

    Returns the charts by section: title, unit and lines, each line with a name and points [seconds since the start,
    value]. A value that does not exist (NaN, "not a number") becomes None. A line without points is left out.
    Raises httpx.HTTPError when Prometheus does not answer or refuses a query.
    """
    sections: dict[str, list[dict[str, Any]]] = {}
    async with httpx.AsyncClient(base_url=prometheus_url, timeout=30) as client:
        for section, charts in SECTIONS.items():
            sections[section] = [await _read_chart(client, chart, started, ended) for chart in charts]
    return sections


async def _read_chart(client: httpx.AsyncClient, chart: Chart, started: datetime, ended: datetime) -> dict[str, Any]:
    """Reads the lines of one chart."""
    lines: list[Line] = []
    for name, query in chart.lines:
        response = await client.get("/api/v1/query_range", params={
            "query": query, "start": started.timestamp(), "end": ended.timestamp(), "step": SECONDS_BETWEEN_POINTS,
        })
        response.raise_for_status()
        for series in response.json()["data"]["result"]:
            points = []
            for moment, text in series["values"]:
                value = float(text)
                points.append([round(moment - started.timestamp()), None if math.isnan(value) else round(value, 6)])
            lines.append({"name": _name_of(name, series["metric"]), "points": points})
    return {"title": chart.title, "unit": chart.unit, "lines": lines}


def _shown(value: float, unit: str) -> str:
    """A value with its unit, short enough for an axis: 0.1 s -> "100 ms", 0.99 of 1 -> "99 %"."""
    if unit == "s":
        return f"{value * 1000:.0f} ms" if value < 1 else f"{value:.1f} s"
    if unit == "percentunit":
        return f"{value * 100:.0f} %"
    if unit == "percent":
        return f"{value:.0f} %"
    if unit == "bytes":
        return f"{value / 1024 ** 2:.0f} MiB"
    if unit == "decmbytes":
        return f"{value:.0f} MB"
    if unit == "ops":
        return f"{value:.1f}/s"
    return f"{value:.0f}" if value >= 10 or value == int(value) else f"{value:.1f}"


def _path_of(points: list[list[Any]], seconds: float, top: float) -> str:
    """
    The drawing command of one line: "M" moves the pen, "L" draws to a point. A missing value lifts the pen, so a gap
    in the numbers is a gap in the picture and not a line that was never measured.
    """
    width = CHART_WIDTH - PLOT_LEFT - 10
    height = CHART_HEIGHT - PLOT_TOP - PLOT_BOTTOM
    command, pen_is_down = "", False
    for second, value in points:
        if value is None:
            pen_is_down = False
            continue
        x = PLOT_LEFT + width * second / seconds
        y = PLOT_TOP + height * (1 - value / top)
        command += f"{'L' if pen_is_down else 'M'}{x:.1f} {y:.1f}"
        pen_is_down = True
    return command


def _draw_chart(chart: dict[str, Any], seconds: float, x: float, y: float) -> str:
    """One chart as SVG: title, two grid lines with their values, the lines, and their names below."""
    values = [value for line in chart["lines"] for _, value in line["points"] if value is not None]
    top = max(values, default=0.0) or 1.0
    bottom_y, right_x = CHART_HEIGHT - PLOT_BOTTOM, CHART_WIDTH - 10
    parts = [
        f'<g transform="translate({x} {y})">',
        f'<rect width="{CHART_WIDTH}" height="{CHART_HEIGHT}" rx="8" class="card"/>',
        f'<text x="14" y="21" class="title">{escape(chart["title"])}</text>',
    ]
    for share in (0.0, 1.0):
        line_y = PLOT_TOP + (bottom_y - PLOT_TOP) * (1 - share)
        parts.append(f'<path d="M{PLOT_LEFT} {line_y:.1f}H{right_x}" class="grid"/>')
        value = _shown(top * share, chart["unit"])
        parts.append(f'<text x="{PLOT_LEFT - 6}" y="{line_y + 4:.1f}" class="axis">{value}</text>')
    if not values:
        middle = f'x="{CHART_WIDTH / 2}" y="{CHART_HEIGHT / 2}"'
        parts.append(f'<text {middle} class="empty">no such numbers in this run</text>')
    names = []
    for position, line in enumerate(chart["lines"]):
        colour = COLOURS[position % len(COLOURS)]
        parts.append(f'<path d="{_path_of(line["points"], seconds, top)}" stroke="{colour}" class="line"/>')
        if position < LARGEST_NAMES_SHOWN:
            names.append(f'<tspan fill="{colour}" dx="12">{escape(line["name"])}</tspan>')
    if len(chart["lines"]) > LARGEST_NAMES_SHOWN:
        names.append(f'<tspan dx="12">and {len(chart["lines"]) - LARGEST_NAMES_SHOWN} more</tspan>')
    parts.append(f'<text x="{PLOT_LEFT - 12}" y="{CHART_HEIGHT - 11}" class="names">{"".join(names)}</text></g>')
    return "".join(parts)


def draw_charts(name: str, sections: dict[str, list[dict[str, Any]]], started: datetime, ended: datetime) -> str:
    """The whole picture: a heading, then every section with its charts, two to a row."""
    seconds = max((ended - started).total_seconds(), 1.0)
    parts, y = [], 64
    for section, charts in sections.items():
        parts.append(f'<text x="{MARGIN}" y="{y + 16}" class="section">{escape(section)}</text>')
        y += 30
        for position, chart in enumerate(charts):
            x = MARGIN + (position % 2) * (CHART_WIDTH + MARGIN)
            parts.append(_draw_chart(chart, seconds, x, y + (position // 2) * (CHART_HEIGHT + 14)))
        y += ((len(charts) + 1) // 2) * (CHART_HEIGHT + 14) + 14
    width = 2 * CHART_WIDTH + 3 * MARGIN
    heading = f"{name.replace('_', ' ')} - {started:%d %B %Y %H:%M} UTC, {seconds / 60:.1f} minutes, SIMULATED"
    style = (
        "text{font-family:system-ui,sans-serif;fill:#1d2430}.heading{font-size:20px;font-weight:600}"
        ".section{font-size:15px;font-weight:600}.title{font-size:13px;font-weight:600}.axis{font-size:10px;"
        "text-anchor:end;fill:#5b6472}.names{font-size:11px}.empty{font-size:12px;text-anchor:middle;fill:#5b6472}"
        ".card{fill:#fff;stroke:#d9dee6}.grid{stroke:#e6e9ef;fill:none}.line{fill:none;stroke-width:1.8}"
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {y}" width="{width}" height="{y}">'
        f"<style>{style}</style><rect width=\"100%\" height=\"100%\" fill=\"#f5f7fa\"/>"
        f'<text x="{MARGIN}" y="40" class="heading">{escape(heading)}</text>{"".join(parts)}</svg>\n'
    )


async def save_charts(prometheus_url: str, name: str, started: datetime, ended: datetime) -> dict[str, str]:
    """
    Reads and writes the charts of one configuration. Returns where they are, as the repository writes it.
    Raises ValueError when not a single decision was counted: then Prometheus did not reach the API, and an empty
    picture would look like a quiet plant.
    """
    sections = await read_charts(prometheus_url, started, ended)
    decisions = next(iter(sections.values()))[0]
    if not decisions["lines"]:
        raise ValueError("Prometheus has no decisions of this run; is its target ashfall-api up?")
    CHART_FOLDER.mkdir(parents=True, exist_ok=True)
    data_path, picture_path = CHART_FOLDER / f"level_24b_{name}.json", CHART_FOLDER / f"level_24b_{name}.svg"
    document = {"name": name, "started_at": started.isoformat(), "ended_at": ended.isoformat(), "sections": sections}
    data_path.write_bytes(orjson.dumps(document) + b"\n")
    picture_path.write_text(draw_charts(name, sections, started, ended), encoding="utf-8")
    return {
        "data": data_path.relative_to(REPO_ROOT).as_posix(), "picture": picture_path.relative_to(REPO_ROOT).as_posix(),
    }
