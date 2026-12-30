# File: tests/integration/test_copilot_evaluation.py
# Purpose: The evaluation of the copilot finds every wrong or invented value, and its report cannot hide one.

import asyncio
import json
import random
from dataclasses import replace
from datetime import timedelta
from typing import Any

import pytest

from benchmarks.copilot_soak import judge, soak
from core.config_validator import validate_file
from evaluation import copilot_cases
from evaluation.copilot_cases import CaseCollector, DailyReview
from evaluation.copilot_scoring import Checked, check_explanation, find_invented, read_back, read_truth, summarize
from evaluation.copilot_template import count_votes, review_sheet
from evaluation.run_copilot_evaluation import CONFIG_PATH, load_settings, record_world
from features.live_risk_store import write_live_risk
from features.payee_risk_store import AccountRisk
from llm.client import LlmBadAnswer, LlmUnavailable
from llm.facts import write_value
from replay.engine_day import EngineStep
from showcase.level_23_banks import BANKS, RUN, START, Banks
from tests.integration.test_case_copilot import cases_with_reasons, copilot
from tests.integration.test_case_reasons import make_explainer
from tests.integration.test_trace_actions import banks as banks

# ruff: noqa: F811  (pytest finds the imported fixture "banks" by the name of the argument)
pytestmark = pytest.mark.anyio

GOOD = Checked(1, "grounded", "live", True, "case_reasons", 5, (), (), 2.0, 200, 40)


def test_every_written_value_reads_back_and_a_neighbouring_one_does_not() -> None:
    """The writer of llm/facts.py and the reader of the evaluation were written apart. 5,000 values per kind."""
    draw = random.Random(25)
    values: dict[str, Any] = {
        "paise": lambda: draw.randrange(10 ** draw.randint(1, 11)),
        "count": lambda: draw.randrange(10 ** draw.randint(1, 7)),
        "probability": lambda: draw.choice([0.0, 1.0, draw.random(), draw.random() ** 9, 1 - draw.random() ** 9]),
        "ratio": lambda: draw.random() * 10 ** draw.randint(0, 3),
        "number": lambda: draw.random() * 5,
        "days": lambda: draw.random() * 10 ** draw.randint(0, 4),
        "seconds": lambda: draw.random() * 10 ** draw.randint(0, 7),
        "flag": lambda: draw.randint(0, 1),
        "time": lambda: START + timedelta(seconds=draw.randrange(10 ** 8)),
    }
    for kind, make in values.items():
        for _ in range(5_000):
            value = make()
            assert read_back(kind, write_value(kind, value), value), (kind, value)
    far = {
        "paise": (100, 101), "count": (18, 19), "probability": (0.923, 0.925), "ratio": (1.25, 1.35),
        "number": (0.45, 0.47), "days": (2.5, 3.0), "seconds": (119, 120), "flag": (1, 0),
        "time": (START, START + timedelta(minutes=1)),
    }
    assert set(far) == set(values)
    for kind, (shown, stored) in far.items():
        assert not read_back(kind, write_value(kind, shown), stored), kind


def test_numbers_that_belong_to_no_value_are_found() -> None:
    own = [[{"text": "The ", "fact": None}, {"text": "18", "fact": "reason_a"}, {"text": " payers.", "fact": None}]]
    assert find_invented(own) == []
    for text in ("Eighteen people", "about 2,000 rupees", "twenty-one", "half of it", "₹5", "in 24 hours"):
        assert find_invented([[{"text": text, "fact": None}]]), text
    assert find_invented([[{"text": "someone often weighed the tension", "fact": None}]]) == []


async def collect(banks: Banks) -> CaseCollector:
    """Has the three cases of Sita's story explained and checked by the collector."""
    await cases_with_reasons(banks)
    collector = CaseCollector(BANKS, make_explainer(), copilot(), cases_wanted=100)
    step = EngineStep(START + timedelta(days=1), RUN, banks.pool, banks.redis)
    assert await collector.look(step) is False, "three cases are fewer than the hundred that end a world"
    await collector.finish()
    await collector.finish()
    return collector


async def test_good_explanations_pass_and_are_collected_once(banks: Banks) -> None:
    collector = await collect(banks)
    assert [(check.status, check.wrong, check.invented) for check in collector.checks] == [("grounded", (), ())] * 3
    assert min(check.values for check in collector.checks) >= 5
    assert len(collector.texts) == len(collector.requests) == 3
    text = collector.texts[0]
    assert "reason is that the number of different payers in the last 24 hours was 18." in text["template"]
    assert json.loads(json.dumps(collector.requests)) == collector.requests


async def test_each_kind_of_damage_to_a_stored_text_is_found(banks: Banks) -> None:
    """The stored text is damaged after its own checker has called it grounded."""
    await collect(banks)
    [row] = await banks.rows("SELECT * FROM case_explanations ORDER BY case_id LIMIT 1")
    truth = await read_truth(banks.owner, row["case_id"])
    assert check_explanation(row, truth).wrong == ()
    pieces = {piece["fact"]: piece["text"] for one in json.loads(row["sentences"]) for piece in one if piece["fact"]}
    damage = {
        "score": "91.0%", "score_time": "01 Jan 2020, 00:00 IST", "action": "a full freeze of the account",
        "score_origin": "a live score made during the day",
        # The right number with the words of another fact is just as wrong.
        "reason_a": "the number of different payers in the last hour was 18",
    }
    assert set(damage) <= set(pieces)
    for fact, text in damage.items():
        damaged = {**row, "sentences": row["sentences"].replace(pieces[fact], text)}
        assert damaged["sentences"] != row["sentences"]
        assert check_explanation(damaged, truth).wrong == (fact,), fact
    extra = {**row, "cautions": json.dumps([[{"text": "Two more people paid.", "fact": None}]])}
    assert check_explanation(extra, truth).invented == ("two",)


async def test_the_amounts_of_the_trace_are_read_from_the_trace_itself(banks: Banks) -> None:
    await cases_with_reasons(banks)
    await banks.owner.execute(
        "UPDATE traces SET result = jsonb_set(result, '{stopped,cash_out,fifo_paise}', '2000') WHERE bank_id = 'bank_1'"
    )
    await banks.owner.execute("UPDATE trace_holds SET status = 'requested', held_paise = NULL, answered_at = NULL")
    collector = CaseCollector(["bank_1"], make_explainer(), copilot(), cases_wanted=100)
    await collector.look(EngineStep(START, RUN, banks.pool, banks.redis))
    await collector.finish()
    assert [(check.cautious, check.wrong) for check in collector.checks] == [(True, ())] * 2
    [row, _] = await banks.rows("SELECT * FROM case_explanations ORDER BY case_id")
    truth = await read_truth(banks.owner, row["case_id"])
    assert (truth["taken_as_cash"], truth["unanswered"]) == (2_000, 1_500_000)
    for name in ("taken_as_cash", "unanswered"):
        assert check_explanation(row, {**truth, name: truth[name] + 1}).wrong == (name,)


def test_the_report_names_everything_that_is_below_the_bar() -> None:
    day_close = replace(GOOD, score_origin="day_close")
    assert summarize([GOOD, day_close], 2)["problems"] == []
    # A bad text that is never shown lowers the rate, but is not a false statement to a reviewer.
    hidden = replace(GOOD, status="not_grounded", wrong=("score",), invented=("two",))
    summary = summarize([GOOD, day_close, hidden, hidden], 2)
    assert (summary["grounding_rate"], summary["problems"]) == (0.5, [])
    assert summary["all_texts"] == {"wrong_values": 2, "invented_values": 2}
    for checks, wanted, words in (
        ([GOOD, day_close], 3, "3 are needed"),
        ([GOOD], 1, "no day close cases"),
        ([day_close], 1, "no live score cases"),
        ([GOOD, replace(day_close, cautious=False), replace(GOOD, wrong=("score",))], 2, "1 wrong values"),
        ([GOOD, replace(day_close, invented=("two",))], 2, "1 invented values"),
        ([replace(GOOD, cautious=False), replace(day_close, cautious=False)], 2, "no cases with missing evidence"),
        ([replace(GOOD, status="bad_answer"), replace(day_close, status="bad_answer")], 2, "no text may be shown"),
        ([], 1, "no text may be shown"),
    ):
        assert any(words in problem for problem in summarize(checks, wanted)["problems"]), words


def test_the_review_hides_which_text_is_which_and_the_votes_find_it_again() -> None:
    texts = [
        {"case_id": f"run/{number}", "copilot": f"C{number}", "template": f"T{number}", "cautions": ""}
        for number in range(30)
    ]
    page, key = review_sheet(texts, 20, 25)
    assert page.count("Better:") == 21, "20 cases and the instruction"
    assert set(key.values()) == {"copilot", "template"}, "the copilot must not always be A"
    assert "copilot:" not in page and "template" not in page
    assert count_votes(page, key) == {"copilot": 0, "template": 0, "no_difference": 0, "open": 20}

    # A reader who always likes the copilot's text, whichever letter it has.
    filled = []
    for block in page.split("\n## ")[1:]:
        letter = "A" if key[block.splitlines()[0].rsplit(" ", 1)[1]] == "copilot" else "B"
        filled.append("## " + block.replace("Better:", f"Better: {letter}"))
    assert count_votes("\n".join(filled), key)["copilot"] == 20
    with pytest.raises(ValueError, match="write A, B or ="):
        count_votes(filled[0].replace("Better: ", "Better: maybe "), key)


async def test_the_soak_counts_answers_failures_and_memory() -> None:
    asked: list[str] = []

    async def ask(request: dict[str, Any]) -> float:
        asked.append(request["name"])
        await asyncio.sleep(0.001)
        if request["name"] == "bad":
            raise LlmBadAnswer("cut off")
        return 0.5

    raw = await soak(ask, [{"name": "good"}, {"name": "bad"}], lambda: (4_000.0, 36.0), 0.4, reading_pause=0.02)
    assert asked[:4] == ["good", "bad", "good", "bad"]
    assert raw["failures"]["bad_answer"] + len(raw["seconds"]) == len(asked)
    result = judge(raw, 50)
    assert result["problems"] == []
    assert result["energy_wh_per_answer"] == pytest.approx(0.005), "36 watts for half a second"

    async def gone(_: dict[str, Any]) -> float:
        raise LlmUnavailable("refused")

    problems = judge(await soak(gone, [{}], lambda: (4_000.0, 36.0), 0.1, reading_pause=0.02), 50)["problems"]
    assert "no question was answered" in problems


def test_growing_memory_fails_the_soak_and_a_filling_cache_at_the_start_does_not() -> None:
    def result(memory: list[float]) -> list[str]:
        failures = {"bad_answer": 0, "unavailable": 0}
        raw = {"seconds": [1.0], "memory_mb": memory, "power_watts": [36.0], "failures": failures}
        return list(judge(raw, 50)["problems"])

    assert result([1_000.0, 2_500.0] + [4_000.0] * 6) == []
    assert "grew by" in result([4_000.0 + 20 * number for number in range(40)])[0]
    assert "too few" in result([4_000.0] * 3)[0]


async def test_the_worlds_of_the_config_have_complaints_about_several_accounts() -> None:
    assert validate_file(CONFIG_PATH) == []
    settings = load_settings()
    _, feed = record_world(settings["world_seeds"][0], settings)
    complaints = [complaint for bank in feed.complaints_by_bank.values() for complaint in bank]
    assert len(complaints) >= 10
    assert len({complaint.reported_account for complaint in complaints}) >= 3


async def test_the_daily_review_judges_the_highest_scores_once_per_score_and_hour(
    banks: Banks, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine's own chooser opens the cases, and what it decides is explained with the missing trace named."""
    await cases_with_reasons(banks)
    before = {row["id"] for row in await banks.rows("SELECT id FROM analyst_cases")}
    # 10:00 in India is START. The look of 9 o'clock is due, the one of 15 o'clock is not.
    start = START + timedelta(days=1)
    # The real calibrator is a model file that CI does not have. The desk of the test banks has a made-up one.
    monkeypatch.setattr(copilot_cases, "build_trace_desk", lambda *_, **__: banks.desk)
    review = DailyReview([9, 15], accounts_per_bank=1)

    async def look(after: timedelta) -> list[dict[str, Any]]:
        await review.look(EngineStep(start + after, RUN, banks.pool, banks.redis), ["bank_1"])
        return [dict(row) for row in await banks.rows(
            "SELECT c.id, d.account_id, d.mule_probability, d.case_id FROM analyst_cases c "
            "JOIN decisions d ON d.id = c.decision_id ORDER BY c.id"
        ) if row["id"] not in before]

    for name, score in (("mule-1", 0.99), ("mule-2", 0.5)):
        risk = AccountRisk(start - timedelta(hours=1), score, 0)
        write_live_risk(banks.redis, RUN, "bank_1", name, risk, kept_scores=5)
    [first] = await look(timedelta())
    assert (first["account_id"], first["case_id"].split(":")[0]) == ("mule-1", "acct")
    assert await look(timedelta(hours=4)) == [first], "the next hour has not come"
    assert await look(timedelta(hours=6)) == [first], "the score is the one that was judged already"
    risk = AccountRisk(start + timedelta(hours=20), 0.98, 0)
    write_live_risk(banks.redis, RUN, "bank_1", "mule-1", risk, kept_scores=5)
    assert len(await look(timedelta(hours=24))) == 2, "a new score on a new day"
