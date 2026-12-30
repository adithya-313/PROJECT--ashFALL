# File: llm/facts.py
# Purpose: Hold the stored values an explanation may mention, and write each of them as text in one fixed way.
"""
What this file does
    A language model sometimes invents numbers. Here it never gets the chance: it writes sentences with empty places
    such as {score}, and our code puts the stored value there. A Fact is one such value together with the place in the
    database it was read from. A FactSheet is every fact that one explanation may use.

    Example. The model writes "the account was scored {score} at {score_time}." The reader sees
    "The account was scored 92.3% at 28 Dec 2026, 03:43 IST."

Why a fact knows where it came from
    The grounding checker (llm/grounding.py) reads that place again and compares it with what the reader would see. A
    mistake made while the sheet was filled is found that way too.

No value goes to the model
    It is told which facts exist and what they mean, never what they are. There are two reasons:
    - Account names and other texts can be written by a fraudster. An instruction hidden in a name cannot reach it.
    - A small model copies what it sees. On 29 December 2026 the first prompt showed "Value: 20.6%"; the model wanted to
      write 20.6%, the form allowed no digits, and it wrote nonsense in that place in 11 of 11 texts.

Topics
    A Topic is one sentence of the explanation: which facts it holds, in which order, and which words may stand between
    them. With free words the same model wrote "the account has been flagged multiple times", which nobody had
    recorded and no check of values can find. With a short list of neutral words it has no way to say that.

Read next
    llm/structured_output.py, which limits what the model may write around the facts.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

__all__ = ["Fact", "FactSheet", "FactSource", "NUMBER_WORDS", "Topic", "WRITERS", "write_value"]

#: India has one time zone, 5 hours 30 minutes ahead of UTC, without summer time.
INDIAN_TIME = timezone(timedelta(hours=5, minutes=30), "IST")

#: The kind for names and other texts. The model is never shown the value of such a fact.
TEXT = "text"

#: Words that state a number. "one" is among them although it can be harmless ("one of the banks"): refusing a good
#: sentence costs one explanation, while letting an invented number through costs the reader's trust.
NUMBER_WORDS: frozenset[str] = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred hundreds thousand thousands lakh "
    "lakhs crore crores million millions billion billions dozen dozens half quarter once twice thrice double triple "
    "percent".split()
)

#: What a fact may be called: small letters and underscores. No digits, because the model may not write any digit.
FACT_NAME = re.compile(r"[a-z]+(_[a-z]+)*")


def _indian_groups(number: int) -> str:
    """Puts commas the Indian way: the last three digits, then pairs. Example: 234965 -> 2,34,965."""
    digits = str(number)
    rest, last_three = digits[:-3], digits[-3:]
    groups = [last_three]
    while rest:
        groups.insert(0, rest[-2:])
        rest = rest[:-2]
    return ",".join(groups)


def _require_whole(value: Any) -> int:
    """Returns the value when it is a whole number of at least 0, and raises ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"expected a whole number of at least 0, got {value!r}")
    return value


def _write_count(value: Any) -> str:
    """Writes how many there are of something. Example: 1200 -> 1,200."""
    return _indian_groups(_require_whole(value))


def _write_paise(value: Any) -> str:
    """Writes an amount stored in paise as rupees, like the console does. Example: 23496575 -> ₹2,34,965.75."""
    rupees, paise = divmod(_require_whole(value), 100)
    return f"₹{_indian_groups(rupees)}.{paise:02d}"


def _write_probability(value: Any) -> str:
    """
    Writes a probability from 0 to 1 as a percentage with one decimal. Example: 0.923 -> 92.3%.

    Rounding must not turn "almost certain" into "certain": 0.9999 would become 100.0%. Such values are written as
    "over 99.9%" and "under 0.1%". Only an exact 1 or 0 is written as 100% or 0%.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"expected a probability, got {value!r}")
    if not 0 <= value <= 1:
        raise ValueError(f"a probability is from 0 to 1, got {value!r}")
    if value in (0, 1):
        return f"{int(value) * 100}%"
    text = f"{value * 100:.1f}%"
    if text == "100.0%":
        return "over 99.9%"
    if text == "0.0%":
        return "under 0.1%"
    return text


def _require_number(value: Any) -> float:
    """Returns the value as a number of at least 0, and raises ValueError for anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"expected a number of at least 0, got {value!r}")
    return float(value)


def _write_ratio(value: Any) -> str:
    """Writes a share or a ratio as a percentage. It may be over 100%. Example: 1.254 -> 125.4%."""
    return f"{_require_number(value) * 100:.1f}%"


def _write_number(value: Any) -> str:
    """Writes a measure without a unit, with two decimals. Example: 0.4567 -> 0.46."""
    return f"{_require_number(value):.2f}"


def _write_days(value: Any) -> str:
    """Writes a time in days, rounded down, as people count them. Example: 1.9 -> 1 day."""
    days = int(_require_number(value))
    if days == 0:
        return "less than a day"
    return "1 day" if days == 1 else f"{_indian_groups(days)} days"


def _write_seconds(value: Any) -> str:
    """Writes a short time in its largest fitting unit, rounded down. Example: 400 -> 6 minutes."""
    seconds = int(_require_number(value))
    for unit, length in (("day", 86_400), ("hour", 3_600), ("minute", 60), ("second", 1)):
        if seconds >= length:
            count = seconds // length
            return f"{count} {unit}" if count == 1 else f"{count} {unit}s"
    return "less than a second"


def _write_flag(value: Any) -> str:
    """Writes whether something was found. Stored as true or false, or as 1 or 0."""
    if value not in (0, 1):
        raise ValueError(f"expected yes or no, got {value!r}")
    return "found" if value else "not found"


def _write_time(value: Any) -> str:
    """Writes a moment in Indian time. Example: 27 December 22:13 UTC -> 28 Dec 2026, 03:43 IST."""
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError(f"expected a time with a timezone, got {value!r}")
    return value.astimezone(INDIAN_TIME).strftime("%d %b %Y, %H:%M IST")


def _write_text(value: Any) -> str:
    """Returns a name or another stored text unchanged. An empty one raises ValueError: the reader would see a gap."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected a text that is not empty, got {value!r}")
    return value


#: How each kind of value is written. To add a kind, write its function above and give it a name here.
WRITERS: dict[str, Callable[[Any], str]] = {
    "count": _write_count,
    "paise": _write_paise,
    "probability": _write_probability,
    "ratio": _write_ratio,
    "number": _write_number,
    "days": _write_days,
    "seconds": _write_seconds,
    "flag": _write_flag,
    "time": _write_time,
    TEXT: _write_text,
}


def write_value(kind: str, value: Any) -> str:
    """Writes a stored value as the text a reader sees. Raises ValueError for an unknown kind or an unfitting value."""
    if kind not in WRITERS:
        raise ValueError(f"unknown kind of fact {kind!r}; known are {sorted(WRITERS)}")
    return WRITERS[kind](value)


@dataclass(frozen=True)
class FactSource:
    """
    The one place in the database a value was read from.

    Fields:
        table: The table, for example decisions.
        row: The key of the row, for example 41.
        column: The column, or the name of the value inside a JSON column.
    """

    table: str
    row: str
    column: str


@dataclass(frozen=True)
class Fact:
    """
    One stored value an explanation may mention.

    Fields:
        name: What the model writes between curly brackets, for example score.
        kind: How the value is written; one of WRITERS.
        value: The value exactly as it is stored.
        meaning: What the value is, in our own words, for the model. Never a text from the database.
        source: Where the value was read.
        phrase: Our own words around the value; {value} is where it goes. Example: "the number of payers was {value}".
            They are needed when the words themselves state a number, such as "in the last 24 hours".
        words: For a stored code, the words for each code. Example: {"live": "a live score"}. The value is then not
            written by its kind, and another code than these is refused.

    Raises ValueError when it is made with a name the model could not write, or a value that does not fit its kind.
    """

    name: str
    kind: str
    value: Any
    meaning: str
    source: FactSource
    phrase: str = "{value}"
    words: Mapping[Any, str] | None = None

    def __post_init__(self) -> None:
        """Python calls this right after a Fact is made, so an unusable fact can never exist."""
        if FACT_NAME.fullmatch(self.name) is None:
            raise ValueError(f"a fact's name may only have small letters and single underscores, got {self.name!r}")
        self.write(self.value)

    def write(self, value: Any) -> str:
        """
        Writes any value the way this fact is shown. The checker uses it for the value it read again.
        Raises ValueError for a value that does not fit.
        """
        if self.words is None:
            return self.phrase.replace("{value}", write_value(self.kind, value))
        if value not in self.words:
            raise ValueError(f"no words for {value!r}; known are {sorted(self.words)}")
        return self.words[value]

    @property
    def shown(self) -> str:
        """The value as the reader sees it."""
        return self.write(self.value)


@dataclass(frozen=True)
class Topic:
    """
    One sentence of the explanation.

    Fields:
        name: What the sentence is about, for example score.
        facts: Names of the facts it holds. Each appears once, in this order.
        words: Every word the model may use around them, in small letters. An entry can be a few words that only make
            sense together, such as "a score of".

    Raises ValueError for a name or word the form cannot hold, for a word that states a number, and when facts or
    words are missing.
    """

    name: str
    facts: tuple[str, ...]
    words: tuple[str, ...]

    def __post_init__(self) -> None:
        """Python calls this right after a Topic is made, so an unusable topic can never exist."""
        if FACT_NAME.fullmatch(self.name) is None:
            raise ValueError(f"a topic's name may only have small letters and single underscores, got {self.name!r}")
        if not self.facts or not self.words:
            raise ValueError(f"the topic {self.name!r} needs at least one fact and one word")
        unusable = [
            entry for entry in self.words
            if re.fullmatch(r"[a-z]+( [a-z]+)*", entry) is None or NUMBER_WORDS & set(entry.split())
        ]
        if unusable:
            raise ValueError(f"the topic {self.name!r} has words that cannot be used: {unusable}")


@dataclass(frozen=True)
class FactSheet:
    """
    Everything one explanation may mention.

    Fields:
        facts: The facts, in the order the model is told about them.
        required: Names of the facts the explanation must mention, for example the score the decision used.
        topics: The sentences, in order. Together they hold every fact once. Empty for a sheet the model never sees,
            such as the one for our own cautions.
    """

    facts: tuple[Fact, ...]
    required: frozenset[str] = frozenset()
    topics: tuple[Topic, ...] = ()

    def __post_init__(self) -> None:
        """Refuses a sheet without facts, with a name twice, with an unknown required fact, or with unfitting topics."""
        names = self.names
        if not names:
            raise ValueError("an explanation needs at least one fact")
        if len(set(names)) != len(names):
            raise ValueError(f"a fact name is used twice: {sorted(names)}")
        unknown = self.required - set(names)
        if unknown:
            raise ValueError(f"required facts are not on the sheet: {sorted(unknown)}")
        placed = [name for topic in self.topics for name in topic.facts]
        if self.topics and sorted(placed) != sorted(names):
            raise ValueError(f"the topics must hold every fact once: {sorted(placed)} instead of {sorted(names)}")
        if len({topic.name for topic in self.topics}) != len(self.topics):
            raise ValueError("a topic name is used twice")

    @property
    def names(self) -> tuple[str, ...]:
        """The names of all facts, in order."""
        return tuple(fact.name for fact in self.facts)

    def fact(self, name: str) -> Fact:
        """Returns the fact with this name. Raises KeyError when the sheet has none."""
        for fact in self.facts:
            if fact.name == name:
                return fact
        raise KeyError(name)

    def describe_for_model(self) -> str:
        """
        Lists the sentences and their facts for the model. It sees what a fact means, never its value (see "No value
        goes to the model" at the top).

        Example:
            Sentence "score", with these facts in this order:
            {score}: the chance that the account is a mule account
            {score_time}: the moment the score was made for
        """
        parts = []
        for topic in self.topics:
            lines = [f"{{{name}}}: {self.fact(name).meaning}" for name in topic.facts]
            parts.append("\n".join([f'Sentence "{topic.name}", with these facts in this order:', *lines]))
        return "\n\n".join(parts)
