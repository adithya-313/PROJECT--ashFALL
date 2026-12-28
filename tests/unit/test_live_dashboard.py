# File: tests/unit/test_live_dashboard.py
# Purpose: The live dashboard is the one of its script, asks only for metrics that exist, and its charts can be saved.
"""
A wrong name in a dashboard gives no error. The chart is just empty, and an operator reads "nothing happens". So the
second test takes every metric name out of every query and looks for it in the program.
"""

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from xml.etree import ElementTree

import httpx
import pytest

from benchmarks import load_charts
from core.memory_monitor import read_own_memory_bytes
from scripts.build_live_dashboard import DASHBOARD_PATH, SECTIONS, build_dashboard

REPO_ROOT = Path(__file__).resolve().parents[2]
START = datetime(2026, 12, 27, 3, 0, tzinfo=timezone.utc)
#: Words of the query language itself and labels, which look like metric names.
PROMQL_WORDS = {"sum", "max", "by", "or", "rate", "vector", "histogram_quantile", "le", "path", "reason", "source",
                "status", "s"}


def test_the_dashboard_file_is_the_one_its_script_builds() -> None:
    assert json.loads(DASHBOARD_PATH.read_text(encoding="utf-8")) == build_dashboard(), (
        "run: python scripts/build_live_dashboard.py"
    )


def test_every_metric_of_the_dashboard_exists_in_the_program() -> None:
    program = "\n".join(
        path.read_text(encoding="utf-8")
        for folder in ("api", "core", "features", "decisions") for path in (REPO_ROOT / folder).rglob("*.py")
    )
    asked = set()
    for charts in SECTIONS.values():
        for chart in charts:
            for _, query in chart.lines:
                without_texts = re.sub(r'"[^"]*"', "", query)
                asked |= set(re.findall(r"[a-z_]+", without_texts)) - PROMQL_WORDS
    # http_requests_total comes from the library prometheus-fastapi-instrumentator.
    asked.discard("http_requests_total")
    assert "ashfall_decisions_total" in asked

    # Prometheus itself adds _bucket and _count to the name of a histogram.
    missing = [name for name in sorted(asked) if f'"{re.sub("_(bucket|count)$", "", name)}"' not in program]
    assert missing == []


def test_the_four_questions_of_the_operator_have_a_section_each() -> None:
    rows = [panel["title"] for panel in build_dashboard()["panels"] if panel["type"] == "row"]
    assert rows == list(SECTIONS) and len(rows) == 4


class _Prometheus:
    """Answers every query with one line of three points; the middle one is "not a number"."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(request.url.params["query"])
        begin = float(request.url.params["start"])
        points = [[begin, "0.05"], [begin + 5, "NaN"], [begin + 10, "0.02"]]
        return httpx.Response(200, json={"data": {"result": [
            {"metric": {"path": "model", "bank": "bank_0", "source": "x", "reason": "y"}, "values": points}
        ]}})


@pytest.fixture
def prometheus(monkeypatch: pytest.MonkeyPatch) -> _Prometheus:
    """Puts the pretended Prometheus behind every AsyncClient of load_charts."""
    answers = _Prometheus()
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        load_charts.httpx, "AsyncClient",
        lambda **options: real_client(transport=httpx.MockTransport(answers), **options),
    )
    return answers


@pytest.mark.anyio
async def test_a_saved_chart_asks_what_grafana_asks_and_shows_a_gap_as_a_gap(prometheus: _Prometheus) -> None:
    sections = await load_charts.read_charts("http://prometheus", START, START + timedelta(seconds=10))

    assert prometheus.asked == [q for charts in SECTIONS.values() for chart in charts for _, q in chart.lines]
    decisions = next(iter(sections.values()))[0]
    assert decisions["lines"] == [{"name": "model", "points": [[0, 0.05], [5, None], [10, 0.02]]}]

    picture = load_charts.draw_charts("a_run", sections, START, START + timedelta(seconds=10))
    drawn = [path.get("d") for path in ElementTree.fromstring(picture).iter() if path.get("class") == "line"]
    # Two points with a gap between them: the pen is set down twice ("M") and draws no line ("L") across the gap.
    assert drawn[0].count("M") == 2 and "L" not in drawn[0]


@pytest.mark.anyio
async def test_no_chart_is_saved_when_prometheus_never_reached_the_api(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def nothing(*_: object) -> dict[str, list[dict[str, object]]]:
        return {"1. Decisions": [{"title": "Decisions", "unit": "ops", "lines": []}]}

    monkeypatch.setattr(load_charts, "read_charts", nothing)
    monkeypatch.setattr(load_charts, "CHART_FOLDER", tmp_path)
    with pytest.raises(ValueError, match="ashfall-api"):
        await load_charts.save_charts("http://prometheus", "a_run", START, START)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("value", "unit", "shown"), [
    (0.0681, "s", "68 ms"), (12.34, "s", "12.3 s"), (0.995, "percentunit", "100 %"), (3 * 1024**2, "bytes", "3 MiB"),
    (4.25, "ops", "4.2/s"), (144, "short", "144"), (2.5, "short", "2.5"),
])
def test_values_are_shown_with_their_unit(value: float, unit: str, shown: str) -> None:
    assert load_charts._shown(value, unit) == shown


def test_the_memory_of_a_process_is_pages_times_page_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    status_file = tmp_path / "statm"
    status_file.write_text("90000 25000 3000 1 0 20000 0", encoding="ascii")
    monkeypatch.setattr("os.sysconf", lambda _: 4096, raising=False)
    assert read_own_memory_bytes(status_file) == 25000 * 4096
    assert read_own_memory_bytes(tmp_path / "not_there") is None
