# File: tests/unit/llm_layer/test_grounding.py
# Purpose: The model cannot bring a number or a name of its own into a text, and only stored values are verified.
"""
Always true, whatever the model writes: every value in a text accepted as grounded is the stored one, and the words
around it state no number. The last test tries this with thousands of made-up answers.
"""

import json
import random
import re
from typing import Any

import pytest

from llm.facts import FactSheet
from llm.grounding import check_grounding, fill_sentences
from llm.structured_output import AnswerNotInForm, answer_schema, parse_sentences
from tests.unit.llm_layer.support import ANSWER, STORED, database, make_sheet

pytestmark = pytest.mark.anyio

RISK, PEOPLE = ANSWER["risk"], ANSWER["people"]
#: A sentence the form would refuse. The checker must judge it all the same, because it is the last check.
GOOD = "the account was scored {score} at {score_time}, after {payers} payments."


@pytest.mark.parametrize(
    "sentence",
    [
        "the account was scored 92 {score} at {score_time}.",
        "the account was scored ९२ {score} at {score_time}.",
        "the Account was scored {score} at {score_time}.",
        # A claim nobody has recorded. No check of values could find it.
        "the suspicious account was scored {score} at {score_time}.",
        "the account was scored {score}.",
        "the account was scored {score_time} at {score}.",
        "the account was scored {score} from {score} at {score_time}.",
        "the account was scored {risk} at {score_time}.",
        "the account was scored {payers} at {score_time}.",
        "the account was scored {score at {score_time}.",
        "the account was scored {score} at {score_time}",
        "the account was scored {score} at {score_time}.\n",
        "the account was scored {score} at {score_time} from.",
        "the  account was scored {score} at {score_time}.",
        "the " * 11 + "{score} at {score_time}.",
        "<b>the account</b> {score} {score_time}.",
        ".",
        "",
        7,
    ],
)
def test_a_sentence_outside_the_form_is_refused(sentence: Any) -> None:
    assert parse_sentences(ANSWER, make_sheet()) == (RISK, PEOPLE)
    with pytest.raises(AnswerNotInForm):
        parse_sentences({**ANSWER, "risk": sentence}, make_sheet())


@pytest.mark.parametrize("answer", [None, [], {}, {"risk": RISK}, {**ANSWER, "note": "x"}, [RISK, PEOPLE]])
def test_an_answer_of_another_shape_is_refused(answer: Any) -> None:
    with pytest.raises(AnswerNotInForm):
        parse_sentences(answer, make_sheet())


def test_the_form_sent_to_the_server_has_one_sentence_per_topic() -> None:
    schema = answer_schema(make_sheet())
    assert list(schema["properties"]) == schema["required"] == ["risk", "people"]
    assert schema["additionalProperties"] is False
    assert r"\{score\}" in schema["properties"]["risk"]["pattern"]
    assert r"\{payers\}" not in schema["properties"]["risk"]["pattern"]
    assert json.loads(json.dumps(schema)) == schema, "the form must survive the way to the server"
    with pytest.raises(ValueError, match="without topics"):
        answer_schema(FactSheet(make_sheet().facts))


def test_the_sentences_come_in_the_order_of_the_topics() -> None:
    assert parse_sentences({"people": PEOPLE, "risk": RISK}, make_sheet()) == (RISK, PEOPLE)


async def test_a_good_text_is_filled_and_every_value_is_verified() -> None:
    sheet = make_sheet()
    filled = fill_sentences(parse_sentences(ANSWER, sheet), sheet)
    assert "".join(piece.text for piece in filled[0]) == "The account was scored 92.3% at 28 Dec 2026, 03:43 IST."
    report = await check_grounding(filled, sheet, database())
    assert report.grounded
    assert [claim.fact_name for claim in report.claims] == ["score", "score_time", "payers", "account"]


async def test_a_text_that_starts_with_a_name_leaves_the_name_as_it_is_stored() -> None:
    sheet = make_sheet()
    filled = fill_sentences(["{account} was scored {score}."], sheet)
    assert filled[0][0].text == STORED["account"]


async def test_only_the_value_that_differs_from_the_stored_one_is_not_verified() -> None:
    sheet = make_sheet()
    # 0.9231 is also written 92.3%. The stored value is still another one than the explanation was made from.
    report = await check_grounding(fill_sentences([GOOD], sheet), sheet, database({"score": 0.9231}))
    assert not report.grounded
    assert {claim.fact_name: claim.verified for claim in report.claims} == {
        "score": False, "score_time": True, "payers": True,
    }


async def test_a_missing_record_and_an_unfitting_value_are_not_verified() -> None:
    sheet = make_sheet()
    report = await check_grounding(
        fill_sentences([GOOD], sheet), sheet, database({"payers": None}, frozenset({"score"}))
    )
    problems = {claim.fact_name: claim.problem for claim in report.claims}
    assert problems["score"] == "the stored record is missing"
    assert problems["payers"] == "the stored value is different"


async def test_a_database_that_cannot_be_read_gives_no_verdict() -> None:
    async def broken(_: Any) -> Any:
        raise ConnectionError("database is down")

    sheet = make_sheet()
    with pytest.raises(ConnectionError):
        await check_grounding(fill_sentences([GOOD], sheet), sheet, broken)


@pytest.mark.parametrize(
    ("words", "found"),
    [
        ("eighteen people paid", ("eighteen",)),
        ("twenty-one people paid", ("twenty", "one")),
        ("it received two lakh", ("two", "lakh")),
        # Words that only contain a number word are harmless.
        ("someone often phoned at tension", ()),
    ],
)
async def test_a_number_written_as_a_word_is_found(words: str, found: tuple[str, ...]) -> None:
    sheet = make_sheet()
    report = await check_grounding(fill_sentences([f"{words}, scored {{score}}."], sheet), sheet, database())
    assert report.invented == found
    assert report.grounded is (not found)


async def test_a_required_fact_that_is_not_mentioned_is_reported() -> None:
    sheet = make_sheet()
    report = await check_grounding(fill_sentences(["there were {payers} payments."], sheet), sheet, database())
    assert report.missing == ("score",)
    assert not report.grounded


async def test_no_made_up_answer_gets_a_foreign_value_or_word_into_a_text() -> None:
    """20,000 random sentences, built from good and bad parts. Accepted ones hold stored values and listed words."""
    sheet = make_sheet()
    shown = {fact.name: fact.shown for fact in sheet.facts}
    parts = [
        "{score}", "{score_time}", "the", "account", "was scored", "at", "{score} at {score_time}", "{payers}",
        "{risk}", "{score", "eighteen", "18", "Ravi", "often", "₹500", ",", "(", "\n", "<b>", "%", "é", "{}",
        "{score}{score}",
    ]
    choose = random.Random(25)
    refused = accepted = 0
    for _ in range(20_000):
        allowed = parts[:7] if choose.random() < 0.5 else parts
        sentence = " ".join(choose.choices(allowed, k=choose.randint(2, 4))) + "."
        try:
            written = parse_sentences({**ANSWER, "risk": sentence}, sheet)
        except AnswerNotInForm:
            refused += 1
            continue
        accepted += 1
        filled = fill_sentences(written, sheet)
        assert (await check_grounding(filled, sheet, database())).grounded, sentence
        assert [piece.fact_name for piece in filled[0] if piece.fact_name] == ["score", "score_time"], sentence
        for piece in filled[0]:
            if piece.fact_name is None:
                assert set(re.findall(r"\w+", piece.text.lower())) <= set(sheet.topics[0].words), sentence
            else:
                assert piece.text == shown[piece.fact_name]
    # The test only means something when both ways were taken often.
    assert min(refused, accepted) > 100, (refused, accepted)
