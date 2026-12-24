# File: tests/unit/test_level_23_c.py
# Purpose: The Level 23 part c showcase refuses a day, a latency report or an evidence file that proves nothing.
"""Unit tests for showcase/level_23_c.py, showcase/level_23_live_day.py and benchmarks/live_risk_latency.py."""

import copy
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import orjson
import pytest

from benchmarks.live_risk_latency import live_scoring_beside
from features.account_summaries import IST
from showcase import level_23_c as c
from showcase.framework import PASS
from showcase.level_23_live_day import DayOutcome, find_same_day_complaint, hours_until_day_close, record_world

ACCOUNT = "acc_person_000000"
SWITCHED_ON = DayOutcome(
    live_scores=True,
    complaint={"complaint_id": "L1", "victim_bank": "bank_1", "accused_bank": "bank_0", "accused_account": ACCOUNT,
               "received_at": "2026-09-02T14:54:00+05:30"},
    disputed_paise=2_802_370,
    first_activity="2026-09-02T12:51:00+05:30",
    traced_at="2026-09-02T15:50:00+05:30",
    day_close_scores=19,
    accused_day_close_score=None,
    accused_live_score={"moment": "2026-09-02T12:51:00+05:30", "raw_score": 0.797, "rules_fired": 0},
    scored_at="2026-09-02T14:10:00+05:30",
    trace_states={"bank_0": ["complete"], "bank_1": ["complete"], "bank_2": []},
    proposal={"account_id": ACCOUNT, "skip_reason": None, "held_paise": 2_802_370},
    queue=[(ACCOUNT, c.LIEN)],
)
SWITCHED_OFF = replace(
    SWITCHED_ON, live_scores=False, accused_live_score=None, scored_at=None, queue=[],
    proposal={"account_id": ACCOUNT, "skip_reason": "no_prior_day_score", "held_paise": 0},
)


def test_the_two_days_are_accepted_as_they_should_be() -> None:
    c.judge_switched_on(SWITCHED_ON)
    c.judge_switched_off(SWITCHED_OFF)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"first_activity": "2026-09-01T12:51:00+05:30"}, "earlier day"),
        ({"traced_at": "2026-09-03T00:10:00+05:30"}, "the day closed before"),
        ({"day_close_scores": 0}, "no day close ran"),
        ({"accused_day_close_score": 0.8}, "already had a day-close score"),
        ({"accused_live_score": None}, "no live score"),
        ({"scored_at": "2026-09-02T15:50:00+05:30"}, "only scored after"),
        ({"accused_live_score": {"moment": "2026-09-02T14:54:00+05:30", "raw_score": 0.8, "rules_fired": 0}},
         "not older than"),
        ({"proposal": {"skip_reason": "already_held", "held_paise": 0}}, "no lien was proposed"),
        ({"proposal": {"skip_reason": None, "held_paise": 0}}, "0 paise held"),
        ({"proposal": {"skip_reason": None, "held_paise": 2_802_371}}, "held of"),
        ({"queue": []}, "no lien case"),
        ({"queue": [("somebody", c.LIEN)]}, "no lien case"),
    ],
)
def test_a_day_that_proves_nothing_is_refused_with_the_switch_on(change: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        c.judge_switched_on(replace(SWITCHED_ON, **change))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"accused_live_score": SWITCHED_ON.accused_live_score}, "with the switch off"),
        ({"proposal": {"skip_reason": "no_balance", "held_paise": 0}}, "the skip reason is"),
        ({"proposal": {"skip_reason": "no_prior_day_score", "held_paise": 1}}, "held without a score"),
        ({"queue": [(ACCOUNT, c.LIEN)]}, "a case was opened"),
        ({"day_close_scores": 0}, "no day close ran"),
    ],
)
def test_a_day_that_proves_nothing_is_refused_with_the_switch_off(change: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        c.judge_switched_off(replace(SWITCHED_OFF, **change))


def latency_report() -> dict[str, Any]:
    """A report with the pre-registered number of calls and all budgets kept."""
    result = {
        "runtime": "container",
        "runs": [{"timed_count": 1000}] * 3,
        "models": {"model_scored": 3000},
        "medians_of_run_p99_ms": {"decision": 80.0, "feature_compute": 40.0},
    }
    return {
        "started_at": "2026-12-25T00:00:00+00:00",
        "without_live_scoring": copy.deepcopy(result),
        "with_live_scoring": copy.deepcopy(result),
        "live_scoring_load": {"accounts_scored": 5000, "rounds": 40, "accounts_scored_per_second": 70.0},
    }


def change_medians(name: str, value: float) -> Callable[[dict[str, Any]], None]:
    def change(report: dict[str, Any]) -> None:
        report["with_live_scoring"]["medians_of_run_p99_ms"][name] = value

    return change


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (change_medians("decision", 100.1), "decision p99"),
        (change_medians("feature_compute", 50.1), "features p99"),
        (lambda report: report["with_live_scoring"].update(runs=[{"timed_count": 5}]), "measured calls"),
        (lambda report: report["with_live_scoring"].update(runtime="host"), "Linux container"),
        (lambda report: report["with_live_scoring"].update(models={"model_scored": 0}), "scored no decision"),
        (lambda report: report["live_scoring_load"].update(accounts_scored=0), "did nothing"),
    ],
)
def test_a_latency_report_that_does_not_hold_is_refused(
    change: Callable[[dict[str, Any]], None], reason: str
) -> None:
    report = latency_report()
    assert c.judge_latency(report)["decision_p99_ms"] == 80.0
    change(report)
    with pytest.raises(ValueError, match=reason):
        c.judge_latency(report)


def test_evidence_is_judged_again_and_refused_when_the_code_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "evidence.json"
    monkeypatch.setattr(c, "EVIDENCE_PATH", path)
    monkeypatch.setattr(c, "_RECORDS", {
        "23c-1": {"status": PASS, "key_number": "held", "numbers": SWITCHED_ON.as_numbers()},
    })
    c.write_evidence()
    assert not path.exists(), "a run with only one passed check wrote evidence"
    c._RECORDS["23c-2"] = {"status": PASS, "key_number": "skipped", "numbers": SWITCHED_OFF.as_numbers()}
    c.write_evidence()
    assert c.read_evidence("23c-1").key_number.endswith("held")
    assert c.read_evidence("23c-2").key_number.endswith("skipped")

    document = orjson.loads(path.read_bytes())
    document["checks"]["23c-1"]["numbers"]["queue"] = []
    path.write_bytes(orjson.dumps(document))
    with pytest.raises(ValueError, match="no lien case"):
        c.read_evidence("23c-1")

    document["inputs_sha256"].pop("features/live_account_risk.py")
    path.write_bytes(orjson.dumps(document))
    with pytest.raises(ValueError, match="changed since the evidence was recorded.*live_account_risk"):
        c.read_evidence("23c-2")


@pytest.mark.anyio
async def test_the_world_has_the_complaint_the_showcase_is_about() -> None:
    """The real generator, the committed gang and the committed seed: paid at 12:51, complained at 14:54."""
    recorded, feed = record_world()
    start = recorded.output.plan.clock.start_date
    complaint, first = find_same_day_complaint(feed, datetime(start.year, start.month, start.day, tzinfo=IST))
    assert complaint.reported_account == ACCOUNT
    assert (complaint.bank_id, complaint.reported_bank_id) == ("bank_1", "bank_0")
    assert (first.isoformat(), complaint.received_at.isoformat()) == (
        SWITCHED_ON.first_activity, SWITCHED_ON.complaint["received_at"]
    )


def test_hours_until_the_day_closes() -> None:
    assert hours_until_day_close("2026-09-02T14:30:00+05:30") == 9.5


FAKE_LOAD = """
import sys, pathlib
{before}
print("ready", flush=True)
{during}
sys.stdin.read()
pathlib.Path(sys.argv[2]).write_text('{{"rounds": 3}}')
{after}
"""


def fake_load(before: str = "", during: str = "", after: str = "") -> list[str]:
    """A stand-in for the load process, with extra lines at three places."""
    return [sys.executable, "-c", FAKE_LOAD.format(before=before, during=during, after=after)]


def test_the_load_runs_beside_the_measurement_and_hands_over_its_numbers() -> None:
    with live_scoring_beside(fake_load()) as finish:
        assert finish() == {"rounds": 3}


def test_a_load_that_did_not_start_stopped_early_or_failed_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="did not start, exit code 4"), live_scoring_beside(
        fake_load(before="sys.exit(4)")
    ):
        pass
    with live_scoring_beside(fake_load(during="sys.exit(5)")) as finish:
        with pytest.raises(RuntimeError, match="exit code 5"):
            time.sleep(1)
            finish()
    with live_scoring_beside(fake_load(after="sys.exit(6)")) as finish, pytest.raises(RuntimeError, match="code 6"):
        finish()
