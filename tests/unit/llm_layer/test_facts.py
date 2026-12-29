# File: tests/unit/llm_layer/test_facts.py
# Purpose: Stored values are written correctly, unusable facts are refused, and names stay hidden from the model.

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml

from core.config_validator import validate_file
from llm.facts import Fact, FactSheet, Topic, write_value
from llm.settings import LLM_CONFIG_PATH, load_llm_settings
from tests.unit.llm_layer.support import HOSTILE_NAME, make_sheet, source


@pytest.mark.parametrize(
    ("kind", "value", "text"),
    [
        ("count", 0, "0"),
        ("count", 234965, "2,34,965"),
        ("paise", 5, "₹0.05"),
        ("paise", 23_496_575, "₹2,34,965.75"),
        ("probability", 0.923, "92.3%"),
        ("probability", 0, "0%"),
        ("probability", 1.0, "100%"),
        # Rounding must not claim certainty.
        ("probability", 0.99996, "over 99.9%"),
        ("probability", 0.00001, "under 0.1%"),
        # 22:13 in UTC is the next day in India.
        ("time", datetime(2026, 12, 27, 22, 13, tzinfo=timezone.utc), "28 Dec 2026, 03:43 IST"),
        ("text", "Ravi", "Ravi"),
        ("ratio", 1.254, "125.4%"),
        ("number", 0.4567, "0.46"),
        ("days", 0.4, "less than a day"),
        ("days", 1.9, "1 day"),
        ("days", 1200, "1,200 days"),
        ("seconds", 0, "less than a second"),
        ("seconds", 119, "1 minute"),
        ("seconds", 400, "6 minutes"),
        ("seconds", 90_000, "1 day"),
        ("flag", 1.0, "found"),
        ("flag", False, "not found"),
    ],
)
def test_a_value_is_written_as_the_reader_should_see_it(kind: str, value: Any, text: str) -> None:
    assert write_value(kind, value) == text


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("count", -1), ("count", True), ("count", 1.5), ("count", None), ("paise", 10.0), ("probability", 1.01),
        ("probability", float("nan")), ("probability", None), ("time", datetime(2026, 1, 1)), ("text", " "),
        ("weight", 3), ("ratio", -0.1), ("days", None), ("seconds", True), ("flag", 2),
    ],
)
def test_a_value_that_does_not_fit_its_kind_is_refused(kind: str, value: Any) -> None:
    with pytest.raises(ValueError):
        write_value(kind, value)


@pytest.mark.parametrize("name", ["", "Score", "score2", "score time", "_score", "score}", "a|b"])
def test_a_name_the_model_could_not_write_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        Fact(name, "count", 1, "something", source("x"))


def test_a_sheet_refuses_no_facts_a_repeated_name_and_an_unknown_required_fact() -> None:
    fact = Fact("payers", "count", 18, "how many paid", source("payers"))
    with pytest.raises(ValueError, match="at least one"):
        FactSheet(())
    with pytest.raises(ValueError, match="twice"):
        FactSheet((fact, fact))
    with pytest.raises(ValueError, match="not on the sheet"):
        FactSheet((fact,), frozenset({"score"}))


def test_the_model_is_told_what_a_fact_means_but_never_its_value() -> None:
    sheet = make_sheet()
    described = sheet.describe_for_model()
    assert described.startswith(
        'Sentence "risk", with these facts in this order:\n{score}: the score\n{score_time}: the score_time\n'
    )
    assert HOSTILE_NAME not in described
    # With a value in sight the real model tried to copy it and wrote nonsense, because no digit is allowed.
    assert not any(sign.isdigit() for sign in described)
    assert all(fact.shown not in described for fact in sheet.facts)


@pytest.mark.parametrize(
    ("topics", "problem"),
    [
        ((Topic("a", ("payers",), ("the",)),), "every fact once"),
        ((Topic("a", ("payers", "score", "payers"), ("the",)),), "every fact once"),
        ((Topic("a", ("payers",), ("the",)), Topic("a", ("score",), ("the",))), "topic name is used twice"),
    ],
)
def test_topics_that_do_not_hold_every_fact_once_are_refused(topics: tuple[Topic, ...], problem: str) -> None:
    facts = tuple(Fact(name, "count", 1, name, source(name)) for name in ("payers", "score"))
    with pytest.raises(ValueError, match=problem):
        FactSheet(facts, topics=topics)


@pytest.mark.parametrize("word", ["two", "a dozen of", "The", "18", "a|b", "", "a  b", "it."])
def test_a_word_that_states_a_number_or_breaks_the_form_is_refused(word: str) -> None:
    with pytest.raises(ValueError, match="cannot be used"):
        Topic("risk", ("score",), ("the", word))


def test_the_settings_file_is_valid_and_can_be_loaded() -> None:
    assert validate_file(LLM_CONFIG_PATH) == []
    assert load_llm_settings().max_answer_tokens >= 1


@pytest.mark.parametrize("bad", [0, True, "6", None])
def test_an_unusable_setting_is_named(tmp_path: Path, bad: Any) -> None:
    data = yaml.safe_load(LLM_CONFIG_PATH.read_text(encoding="utf-8"))
    data["max_answer_tokens"]["value"] = bad
    path = tmp_path / "llm.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="max_answer_tokens"):
        load_llm_settings(path)


def test_a_fact_is_shown_in_its_own_words_and_refuses_an_unknown_code() -> None:
    payers = Fact("payers", "count", 18, "m", source("x"), phrase="the number of payers in 24 hours was {value}")
    assert (payers.shown, payers.write(19)) == (
        "the number of payers in 24 hours was 18", "the number of payers in 24 hours was 19"
    )
    origin = Fact("origin", "text", "live", "m", source("x"), words={"live": "a live score"})
    assert origin.shown == "a live score"
    with pytest.raises(ValueError, match="no words"):
        origin.write("day_close")
