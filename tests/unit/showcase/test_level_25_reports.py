# File: tests/unit/showcase/test_level_25_reports.py
# Purpose: The showcase judges the laptop's reports itself: a good set passes, and each way to be bad or absent fails.

import json
from pathlib import Path
from typing import Any

import pytest

from evaluation.copilot_template import review_sheet
from showcase import level_25_checks as checks

pytestmark = pytest.mark.anyio


@pytest.fixture
def reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A complete set of made-up reports. A test changes one of them and then calls write()."""
    monkeypatch.setattr(checks, "REPORT_DIR", tmp_path)
    rows = [
        {
            "case_id": number, "status": "grounded", "score_origin": "live" if number % 2 else "day_close",
            "cautious": number % 3 == 0, "reasons_from": "case_reasons", "values": 5, "wrong": [], "invented": [],
            "seconds": 2.0, "prompt_tokens": 300, "answer_tokens": 60,
        }
        for number in range(200)
    ]
    texts = [{"case_id": f"r/{n}", "copilot": f"C{n}", "template": f"T{n}", "cautions": ""} for n in range(200)]
    page, key = review_sheet(texts, 20, 25)
    return {
        "evaluation.json": {
            "checks": rows, "summary": {"problems": []},
            "worlds": [{"seed": 1, "explanations": 100}, {"seed": 2, "explanations": 100}],
        },
        "texts.json": texts, "review.md": page.replace("Better:\n", "Better: A\n"), "review_key.json": key,
        "soak.json": {
            "minutes": 10, "machine": "laptop", "model": "m",
            "raw": {
                "seconds": [2.0] * 300, "memory_mb": [3_000.0] * 120, "power_watts": [36.0] * 120,
                "failures": {"bad_answer": 0, "unavailable": 0},
            },
        },
        "busy_decisions.json": {"raw": {
            "at its pace": {"load 1, laptop": {"notes": []}, "load 1, 4 per second": {
                "requests": 100, "not_sent_in_time": 0, "answers": {"model": 100}, "p50_ms": 30.0, "p99_ms": 80.0,
            }},
            "models": {"at its pace": {
                "answers": 9, "bad_answers": 0, "unavailable": 0, "busy_seconds": 4.5, "seconds": 95.0,
                "rest_seconds": 10,
            }},
        }},
    }


def write(reports: dict[str, Any]) -> None:
    """Writes the reports where the checks look for them."""
    for name, content in reports.items():
        text = content if isinstance(content, str) else json.dumps(content)
        (checks.REPORT_DIR / name).write_text(text, encoding="utf-8")


async def test_a_complete_set_of_reports_passes(reports: dict[str, Any]) -> None:
    write(reports)
    assert (await checks.check_five_texts(None)).key_number == "5 texts, 25 values, all verified"
    evaluation = await checks.check_evaluation(None)
    assert evaluation.key_number.startswith("200 explanations, 100.0% may be shown, 0 invented")
    votes = evaluation.evidence["votes"]
    assert ("NOT better than" in evaluation.key_number) is (votes["copilot"] <= votes["template"])
    soak = (await checks.check_soak(None)).key_number
    assert "0.0200 Wh each" in soak and "p99 80.0 ms" in soak


async def test_decisions_that_a_busy_model_slows_down_fail(reports: dict[str, Any]) -> None:
    reports["busy_decisions.json"]["raw"]["at its pace"]["load 1, 4 per second"]["p99_ms"] = 130.0
    write(reports)
    with pytest.raises(ValueError, match="p99 is 130.0 ms"):
        await checks.check_soak(None)


async def test_the_rows_are_judged_and_not_the_summary_in_the_file(reports: dict[str, Any]) -> None:
    reports["evaluation.json"]["checks"][7]["invented"] = ["two"]
    write(reports)
    with pytest.raises(ValueError, match="1 invented values"):
        await checks.check_evaluation(None)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r["evaluation.json"].update(checks=r["evaluation.json"]["checks"][:150]), "200 are needed"),
        (lambda r: r["evaluation.json"].update(worlds=[{"seed": 1, "explanations": 200}]), "1 world"),
        (lambda r: r.update({"review.md": r["review.md"].replace("Better: A\n", "Better:\n", 1)}), "not been read"),
        (lambda r: r.pop("review.md"), "does not exist"),
    ],
)
async def test_an_evaluation_that_is_not_complete_fails(reports: dict[str, Any], change: Any, message: str) -> None:
    change(reports)
    write(reports)
    with pytest.raises(ValueError, match=message):
        await checks.check_evaluation(None)


async def test_a_soak_that_was_short_or_grew_fails(reports: dict[str, Any]) -> None:
    reports["soak.json"]["minutes"] = 1
    write(reports)
    with pytest.raises(ValueError, match="1 minutes only"):
        await checks.check_soak(None)
    reports["soak.json"].update(minutes=10)
    reports["soak.json"]["raw"]["memory_mb"] = [3_000.0 + 10 * number for number in range(120)]
    write(reports)
    with pytest.raises(ValueError, match="memory grew"):
        await checks.check_soak(None)
