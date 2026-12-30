# File: llm/structured_output.py
# Purpose: Describe exactly what the model may write, and refuse an answer that is anything else.
"""
What this file does
    The LLM server can be given a form that the answer has to follow, called a JSON schema. The server then only lets
    the model choose letters that keep the answer inside the form. Our form has one sentence for each topic of the
    fact sheet. A sentence holds the places of the topic's facts, each once and in order, and between them only words
    from the topic's list. What is left to the model is which of these words to use.

    Allowed:  "the account was scored {score}, which was {score_origin}."
    Refused:  "the account was scored 92%."                   a digit
    Refused:  "the account belongs to Ravi."                  a capital letter and a word that is not on the list
    Refused:  "the suspicious account was scored {score}."    a word that is not on the list
    Refused:  "the account was scored {score}."               the fact {score_origin} is missing

What the form cannot stop
    A clumsy sentence. The explanations read by a person (evaluation/copilot_template.py) are there for that.

Why the answer is checked again here
    A server that is set up wrongly could ignore the form. parse_sentences trusts nothing and applies the same rule.

Read next
    llm/grounding.py
"""

from __future__ import annotations

import re
from typing import Any

from llm.facts import FactSheet, Topic

__all__ = ["AnswerNotInForm", "answer_schema", "parse_sentences", "sentence_pattern"]

#: How many entries of the word list may stand before the first fact and between two facts. First choices, made with the
#: texts of the real model on 30 December 2026: its good sentences used up to 7 and 5. Nothing may follow the last fact:
#: the model only used that room to leave a sentence hanging ("a score of {score} which.").
WORDS_BEFORE, WORDS_BETWEEN = 10, 8


class AnswerNotInForm(ValueError):
    """The model's answer does not follow the form. The message says what is wrong with it."""


def sentence_pattern(topic: Topic) -> str:
    """
    Builds the pattern the sentence of one topic has to match.

    A pattern (regular expression) describes text piece by piece. For the facts a and b and the words "it" and "was":
        ^((it|was),? ){1,10}      from the start: 1 to 10 words of the list, each with a space and maybe a comma
        \\{a\\}                     the place of the first fact
        ,? ((it|was),? ){0,8}     maybe a comma, a space, and up to 8 words
        \\{b\\}                     the place of the second fact
        \\.$                       one full stop at the very end
    """
    word = f"({'|'.join(topic.words)})"
    between = f",? ({word},? ){{0,{WORDS_BETWEEN}}}"
    places = between.join(rf"\{{{name}\}}" for name in topic.facts)
    return rf"^({word},? ){{1,{WORDS_BEFORE}}}{places}\.$"


def answer_schema(sheet: FactSheet) -> dict[str, Any]:
    """
    Returns the form for the LLM server: an object with one sentence per topic, under the topic's name.
    Raises ValueError for a sheet without topics, which is not meant for the model.
    """
    if not sheet.topics:
        raise ValueError("a sheet without topics cannot be given to the model")
    return {
        "type": "object",
        "properties": {topic.name: {"type": "string", "pattern": sentence_pattern(topic)} for topic in sheet.topics},
        "required": [topic.name for topic in sheet.topics],
        "additionalProperties": False,
    }


def parse_sentences(answer: Any, sheet: FactSheet) -> tuple[str, ...]:
    """
    Takes the sentences out of an answer after checking it against the form.

    Input: the answer after it was read as JSON. Returns the sentences in the order of the topics.
    Raises AnswerNotInForm for anything the form does not allow.
    """
    names = [topic.name for topic in sheet.topics]
    if not isinstance(answer, dict) or not names or set(answer) != set(names):
        raise AnswerNotInForm(f"the answer must be an object with exactly these sentences: {names}")
    for topic in sheet.topics:
        sentence = answer[topic.name]
        # fullmatch, because "$" alone would also accept a line break after the full stop.
        if not isinstance(sentence, str) or re.fullmatch(sentence_pattern(topic), sentence) is None:
            raise AnswerNotInForm(f"this sentence is not in the allowed form: {sentence!r}")
    return tuple(answer[name] for name in names)
