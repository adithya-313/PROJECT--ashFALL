# File: llm/structured_output.py
# Purpose: Describe exactly what the model may write, and refuse an answer that is anything else.
"""
What this file does
    The LLM server can be given a form that the answer has to follow, called a JSON schema. The server then only lets
    the model choose letters that keep the answer inside the form. Our form is a list of sentences made of small
    letters, simple punctuation and the places of our facts. It has no digits and no capital letters, so the model
    cannot write a number in figures, and a name can only be a fact.

    Allowed:  "the account was scored {score} at {score_time}."
    Refused:  "the account was scored 92%."          a digit
    Refused:  "the account belongs to Ravi."         a capital letter
    Refused:  "the account was scored {risk}."       no fact has this name

What the form cannot stop
    Numbers written as words ("eighteen people"). llm/grounding.py looks for them.

Why the answer is checked again here
    A server that is set up wrongly could ignore the form. parse_sentences trusts nothing and applies the same rule.

Read next
    llm/grounding.py
"""

from __future__ import annotations

import re
from typing import Any

from llm.facts import FactSheet

__all__ = ["AnswerNotInForm", "answer_schema", "parse_sentences", "sentence_pattern"]


class AnswerNotInForm(ValueError):
    """The model's answer does not follow the form. The message says what is wrong with it."""


def sentence_pattern(sheet: FactSheet) -> str:
    """
    Builds the pattern one sentence has to match.

    A pattern (regular expression) describes text piece by piece. This one reads:
        ^                      from the very start
        [a-z]                  a small letter, or a place, comes first
        [a-z ,;'()-]           after it any small letter, space or simple punctuation mark
        \\{(score|amount)\\}     or the place of one of our facts
        *                      any number of these
        \\.$                    and one full stop at the very end
    """
    places = r"\{(" + "|".join(sheet.names) + r")\}"
    return rf"^([a-z]|{places})([a-z ,;'()-]|{places})*\.$"


def answer_schema(sheet: FactSheet, max_sentences: int) -> dict[str, Any]:
    """Returns the form for the LLM server: an object with one list of 1 to max_sentences sentences."""
    return {
        "type": "object",
        "properties": {
            "sentences": {
                "type": "array",
                "items": {"type": "string", "pattern": sentence_pattern(sheet)},
                "minItems": 1,
                "maxItems": max_sentences,
            }
        },
        "required": ["sentences"],
        "additionalProperties": False,
    }


def parse_sentences(answer: Any, sheet: FactSheet, max_sentences: int) -> tuple[str, ...]:
    """
    Takes the sentences out of an answer after checking it against the form.

    Input: the answer after it was read as JSON. Returns the sentences in order.
    Raises AnswerNotInForm for anything the form does not allow.
    """
    if not isinstance(answer, dict) or set(answer) != {"sentences"}:
        raise AnswerNotInForm('the answer must be an object with only "sentences"')
    sentences = answer["sentences"]
    if not isinstance(sentences, list) or not 1 <= len(sentences) <= max_sentences:
        raise AnswerNotInForm(f"the answer must have 1 to {max_sentences} sentences")
    pattern = re.compile(sentence_pattern(sheet))
    for sentence in sentences:
        # fullmatch, because "$" alone would also accept a line break after the full stop.
        if not isinstance(sentence, str) or pattern.fullmatch(sentence) is None:
            raise AnswerNotInForm(f"this sentence is not in the allowed form: {sentence!r}")
    return tuple(sentences)
