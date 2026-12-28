# File: tests/unit/llm_layer/test_grounding.py
# Purpose: The model cannot bring a number or a name of its own into a text, and only stored values are verified.
"""
Always true, whatever the model writes: every value in a text accepted as grounded is the stored one, and the words
around it state no number. The last test tries this with thousands of made-up answers.
"""

import json
import random
from typing import Any

import pytest

from llm.grounding import check_grounding, fill_sentences
from llm.structured_output import AnswerNotInForm, answer_schema, parse_sentences
from tests.unit.llm_layer.support import STORED, database, make_sheet

pytestmark = pytest.mark.anyio

GOOD = "the account was scored {score} at {score_time}, after {payers} payments."


@pytest.mark.parametrize(
    "sentence",
    [
        "the account was scored 92.",
        "the account was scored ९२.",
        "the account belongs to Ravi.",
        "the account was scored {risk}.",
        "the account was scored {score.",
        "the account was scored {score}",
        "the account was scored {score}.\n",
        "<b>the account</b>.",
        ".",
        "",
        7,
    ],
)
def test_a_sentence_outside_the_form_is_refused(sentence: Any) -> None:
    with pytest.raises(AnswerNotInForm):
        parse_sentences({"sentences": [sentence]}, make_sheet(), 3)


@pytest.mark.parametrize(
    "answer", [None, [], {}, {"sentences": []}, {"sentences": [GOOD] * 4}, {"sentences": [GOOD], "note": "x"}]
)
def test_an_answer_of_another_shape_is_refused(answer: Any) -> None:
    with pytest.raises(AnswerNotInForm):
        parse_sentences(answer, make_sheet(), 3)


def test_the_form_sent_to_the_server_names_every_fact_and_limits_the_sentences() -> None:
    schema = answer_schema(make_sheet(), 3)
    sentences = schema["properties"]["sentences"]
    assert (sentences["minItems"], sentences["maxItems"]) == (1, 3)
    assert "(score|score_time|payers|account)" in sentences["items"]["pattern"]
    assert json.loads(json.dumps(schema)) == schema, "the form must survive the way to the server"


async def test_a_good_text_is_filled_and_every_value_is_verified() -> None:
    sheet = make_sheet()
    filled = fill_sentences(parse_sentences({"sentences": [GOOD]}, sheet, 3), sheet)
    assert "".join(piece.text for piece in filled[0]) == (
        "The account was scored 92.3% at 28 Dec 2026, 03:43 IST, after 18 payments."
    )
    report = await check_grounding(filled, sheet, database())
    assert report.grounded
    assert [claim.fact_name for claim in report.claims] == ["score", "score_time", "payers"]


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


async def test_no_made_up_answer_gets_a_foreign_value_into_a_grounded_text() -> None:
    """20,000 random sentences, built from good and bad parts. Accepted ones may only hold stored values."""
    sheet = make_sheet()
    shown = {fact.name: fact.shown for fact in sheet.facts}
    parts = [
        "{score}", "{payers}", "{account}", "{risk}", "{score", " the account ", " was scored ", " eighteen ", "18",
        " Ravi ", "₹500", " lakh ", ", ", "(", ")", "\n", "<b>", "%", "é", "{}", "{score}{payers}",
    ]
    choose = random.Random(25)
    refused = grounded = not_grounded = 0
    for _ in range(20_000):
        sentence = "".join(choose.choices(parts, k=choose.randint(1, 4))).strip() + "."
        try:
            written = parse_sentences({"sentences": [sentence]}, sheet, 3)
        except AnswerNotInForm:
            refused += 1
            continue
        filled = fill_sentences(written, sheet)
        report = await check_grounding(filled, sheet, database())
        own_words = "".join(piece.text for piece in filled[0] if piece.fact_name is None)
        assert not any(sign.isdigit() for sign in own_words), sentence
        for piece in filled[0]:
            assert piece.fact_name is None or piece.text == shown[piece.fact_name]
        if report.grounded:
            grounded += 1
            assert "eighteen" not in own_words.lower() and "lakh" not in own_words.lower(), sentence
            assert "{score}" in sentence
        else:
            not_grounded += 1
    # The test only means something when all three ways were taken often.
    assert min(refused, grounded, not_grounded) > 100, (refused, grounded, not_grounded)
