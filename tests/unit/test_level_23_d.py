# File: tests/unit/test_level_23_d.py
# Purpose: The Level 23 part d showcase refuses numbers that prove nothing, and the engine-day runner switches on only
#          what its caller asked for.
"""Unit tests for showcase/level_23_d.py and replay/engine_day.py. The real runs are in the showcase itself."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest

from core.config import config
from replay import engine_day
from replay.engine_day import EngineDayOptions, run_engine_day
from showcase import level_23_d as d
from showcase.framework import PASS
from showcase.level_23_checks import setting
from showcase.level_23_live_day import DayOutcome

ACCOUNT = "acc_person_000000"
SCORED = "2026-09-02T12:51:00+05:30"
DAY = DayOutcome(
    live_scores=True,
    complaint={"complaint_id": "L1", "victim_bank": "bank_1", "accused_bank": "bank_0", "accused_account": ACCOUNT,
               "received_at": "2026-09-02T14:54:00+05:30"},
    disputed_paise=2_802_370,
    first_activity=SCORED,
    traced_at="2026-09-02T15:50:00+05:30",
    day_close_scores=19,
    accused_day_close_score=None,
    accused_live_score={"moment": SCORED, "raw_score": 0.797, "rules_fired": 0},
    scored_at="2026-09-02T14:10:00+05:30",
    trace_states={"bank_0": ["complete"], "bank_1": ["complete"], "bank_2": []},
    proposal={"account_id": ACCOUNT, "skip_reason": None, "held_paise": 2_802_370},
    queue=[(ACCOUNT, "lien_on_disputed_amount")],
    risk_source="live",
    risk_scored_at=SCORED,
)


def dataset_numbers(**changes: Any) -> dict[str, Any]:
    """The numbers of a dataset that has not changed, with the given changes."""
    return {"content_hash": setting("dataset_content_hash"), "row_counts": {"payments": 1}, "complaints_traced": False,
            **changes}


def test_a_dataset_that_changed_or_traced_complaints_is_refused() -> None:
    d.judge_dataset(dataset_numbers())
    with pytest.raises(ValueError, match="dataset hash is other"):
        d.judge_dataset(dataset_numbers(content_hash="other"))
    with pytest.raises(ValueError, match="nobody asked for it"):
        d.judge_dataset(dataset_numbers(complaints_traced=True))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"risk_source": "day_close"}, "came from 'day_close'"),
        ({"risk_source": None, "risk_scored_at": None}, "came from None"),
        ({"risk_scored_at": "2026-09-02T00:00:00+05:30"}, "the decision says 2026-09-02T00"),
        ({"queue": []}, "no lien case"),
    ],
)
def test_a_decision_that_names_another_score_is_refused(change: dict[str, Any], reason: str) -> None:
    d.judge_source(DAY)
    with pytest.raises(ValueError, match=reason):
        d.judge_source(replace(DAY, **change))


def test_evidence_is_judged_again_and_refused_when_the_code_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "evidence.json"
    monkeypatch.setattr(d, "EVIDENCE_PATH", path)
    monkeypatch.setattr(d, "_RECORDS", {"23d-3": {"status": PASS, "key_number": "x", "numbers": dataset_numbers()}})
    with pytest.raises(ValueError, match="is missing"):
        d.read_evidence("23d-3")
    d.write_evidence()
    assert not path.exists(), "a run with only one passed check wrote evidence"
    d._RECORDS["23d-4"] = {"status": PASS, "key_number": "y", "numbers": DAY.as_numbers()}
    d.write_evidence()
    assert d.read_evidence("23d-3").key_number.endswith("x")
    assert d.read_evidence("23d-4").key_number.endswith("y")

    document = orjson.loads(path.read_bytes())
    document["checks"]["23d-4"]["numbers"]["risk_source"] = "day_close"
    path.write_bytes(orjson.dumps(document))
    with pytest.raises(ValueError, match="came from 'day_close'"):
        d.read_evidence("23d-4")

    document["inputs_sha256"].pop("features/ingest_watermark.py")
    path.write_bytes(orjson.dumps(document))
    with pytest.raises(ValueError, match="changed since the evidence was recorded.*ingest_watermark"):
        d.read_evidence("23d-3")


@pytest.fixture
def replay_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replaces the replay by one that only writes down how it was called."""
    calls: list[dict[str, Any]] = []

    async def note_the_call(*_: Any, **options: Any) -> str:
        calls.append(options)
        return "the replay's result"

    monkeypatch.setattr(engine_day, "run_replay", note_the_call)
    return calls


async def run(**options: Any) -> Any:
    """Calls the runner with a world that is only a run id."""
    recorded: Any = SimpleNamespace(output=SimpleNamespace(result=SimpleNamespace(run_id="run-1")))
    feed: Any = None
    return await run_engine_day(
        recorded, feed, database_url="postgres://", base_redis_url="redis://", redis_client_factory=lambda _: None,
        **options,
    )


@pytest.mark.anyio
async def test_switches_left_on_in_the_environment_start_nothing(
    replay_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "money_tracer_enabled", True)
    monkeypatch.setattr(config, "live_account_risk_enabled", True)
    assert await run() == "the replay's result"
    [call] = replay_calls
    assert call["before_decision_hook"] is None
    assert call["trace_complaints"] is False
    assert call["account_settings"].replay_payee_risk_scoring is False


@pytest.mark.anyio
async def test_each_option_reaches_the_replay(replay_calls: list[dict[str, Any]]) -> None:
    await run(options=EngineDayOptions(day_close_scores=True))
    await run(options=EngineDayOptions(trace_complaints=True))
    day_close, traces = replay_calls
    assert day_close["account_settings"].replay_payee_risk_scoring is True
    assert (day_close["trace_complaints"], day_close["before_decision_hook"]) == (False, None)
    assert traces["trace_complaints"] is True and traces["before_decision_hook"] is not None
    assert traces["account_settings"].replay_payee_risk_scoring is False


@pytest.mark.anyio
async def test_live_scores_without_a_model_are_refused_before_anything_runs(
    replay_calls: list[dict[str, Any]]
) -> None:
    with pytest.raises(ValueError, match="need a scorer"):
        await run(options=EngineDayOptions(live_scores=True))
    assert replay_calls == []
