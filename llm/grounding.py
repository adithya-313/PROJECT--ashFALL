# File: llm/grounding.py
# Purpose: Put the stored values into the model's sentences, and check every value against the stored record again.
"""
What this file does
    "Grounded" means that everything in the text can be traced back to a stored record. Two steps lead there:

    1. fill_sentences cuts each sentence into pieces: the model's words, and our values in the places of the facts.
    2. check_grounding reads each value from its source again and compares, and looks for numbers the model wrote as
       words. The result says for every value whether it is verified, so a screen can mark each one.

What the checker cannot see
    Whether the model's words are fair. "Only {payers} people paid" and "as many as {payers} people paid" hold the same
    verified value. That is why the evaluation of Level 25 also has explanations read by a person.

Read next
    llm/grounded_writer.py, which runs both steps after a model call.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from llm.facts import Fact, FactSheet, FactSource, write_value

__all__ = ["Claim", "GroundingReport", "Piece", "StoredValueMissing", "check_grounding", "fill_sentences"]

#: Finds the places in a sentence. The part in brackets is the fact's name.
PLACE = re.compile(r"\{([a-z_]+)\}")

#: Words that state a number. "one" is among them although it can be harmless ("one of the banks"): refusing a good
#: sentence costs one explanation, while letting an invented number through costs the reader's trust.
NUMBER_WORDS: frozenset[str] = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred hundreds thousand thousands lakh "
    "lakhs crore crores million millions billion billions dozen dozens half quarter once twice thrice double triple "
    "percent".split()
)


class StoredValueMissing(LookupError):
    """Raised by the reader of stored values when the record of a fact is not there any more."""


#: Reads one value again from where it is stored, normally with a database query ("Awaitable": the caller waits for it).
#: Raises StoredValueMissing when the record is gone.
ReadStored = Callable[[FactSource], Awaitable[Any]]


@dataclass(frozen=True)
class Piece:
    """A part of a sentence. fact_name is the name of the fact it shows, or None for the model's own words."""

    text: str
    fact_name: str | None = None


@dataclass(frozen=True)
class Claim:
    """
    One value in the text and the result of its check.

    Fields:
        fact_name, shown: Which fact it is and what the reader sees.
        source: Where the value was read again.
        verified: True when the stored value is the same.
        problem: Why it is not verified, or None.
    """

    fact_name: str
    shown: str
    source: FactSource
    verified: bool
    problem: str | None = None


@dataclass(frozen=True)
class GroundingReport:
    """
    The result for one explanation.

    Fields:
        claims: One entry per fact the text shows, in order of appearance.
        invented: Number words the model wrote itself.
        missing: Required facts the text does not show.
    """

    claims: tuple[Claim, ...]
    invented: tuple[str, ...]
    missing: tuple[str, ...]

    @property
    def grounded(self) -> bool:
        """True only when every value is verified, nothing is invented and nothing required is missing."""
        return all(claim.verified for claim in self.claims) and not self.invented and not self.missing


def fill_sentences(sentences: Sequence[str], sheet: FactSheet) -> tuple[tuple[Piece, ...], ...]:
    """
    Cuts every sentence into pieces and puts the values into their places.

    Example: "scored {score} at {time}." becomes "Scored ", "92.3%", " at ", "28 Dec 2026, 03:43 IST", ".".

    The model writes small letters only, so the first letter of a sentence is made a capital here. A sentence that
    starts with a value is left alone: a stored name is never changed.
    Raises KeyError when a sentence names a fact the sheet does not have; parse_sentences has refused such a sentence.
    """
    filled = []
    for sentence in sentences:
        # re.split with one group returns the words and the names in turn: words, name, words, name, words.
        parts = PLACE.split(sentence)
        pieces = []
        for position, part in enumerate(parts):
            is_place = position % 2 == 1
            if is_place:
                pieces.append(Piece(sheet.fact(part).shown, part))
            elif part:
                pieces.append(Piece(part[0].upper() + part[1:] if position == 0 else part))
        filled.append(tuple(pieces))
    return tuple(filled)


async def _check_claim(fact: Fact, shown: str, read_stored: ReadStored) -> Claim:
    """Reads one value again. It must be the same value, and must be written the same way the reader sees it."""
    try:
        stored = await read_stored(fact.source)
        same = stored == fact.value and write_value(fact.kind, stored) == shown
        problem = None if same else "the stored value is different"
    except StoredValueMissing:
        problem = "the stored record is missing"
    except ValueError as error:
        problem = f"the stored value cannot be shown: {error}"
    return Claim(fact.name, shown, fact.source, verified=problem is None, problem=problem)


async def check_grounding(
    sentences: Sequence[Sequence[Piece]], sheet: FactSheet, read_stored: ReadStored
) -> GroundingReport:
    """
    Checks a filled text.

    Inputs:
        sentences: What fill_sentences returned.
        sheet: The facts the text was made from.
        read_stored: Reads a value again from where it is stored. It must really read, not return the sheet's own copy;
            otherwise the check compares a value with itself.

    Returns the report. A value shown several times is one claim. Errors of read_stored other than a missing record
    are passed on: when the database cannot be read, nothing may be called verified or wrong.
    """
    claims: dict[str, Claim] = {}
    invented: list[str] = []
    for sentence in sentences:
        for piece in sentence:
            if piece.fact_name is None:
                words = re.findall(r"[^\W_]+", piece.text.lower())
                # A digit cannot pass the form; it is looked for all the same, because this is the last check.
                invented += [word for word in words if word in NUMBER_WORDS or any(sign.isnumeric() for sign in word)]
            elif piece.fact_name not in claims:
                claims[piece.fact_name] = await _check_claim(sheet.fact(piece.fact_name), piece.text, read_stored)
    missing = tuple(sorted(sheet.required - set(claims)))
    return GroundingReport(tuple(claims.values()), tuple(invented), missing)
