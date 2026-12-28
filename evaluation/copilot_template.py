# File: evaluation/copilot_template.py
# Purpose: The simplest way to explain a case, a text with fixed sentences, and a fair comparison with the copilot.
"""
Why this exists
    A fixed text never invents anything, costs nothing and is always there. Ground rule 9 of the plan says that a
    language model has to be better than such a simple solution, or the result is reported as negative. Correct values
    cannot decide it, because the fixed text always has them. What is left is whether a person finds the copilot's text
    easier to understand, and that only a person can say.

What this file does
    template_text writes the fixed text from the same facts the copilot gets.
    review_sheet puts both texts of a case side by side as A and B, in an order drawn by chance, so that the reader
    does not know which is which. The key is kept apart, and count_votes puts the two together.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from decisions.copilot_facts import REASON_NAMES
from llm.facts import FactSheet

__all__ = ["count_votes", "review_sheet", "template_text"]

COPILOT, TEMPLATE = "copilot", "template"


def template_text(sheet: FactSheet) -> str:
    """Writes the fixed text. Sentences whose facts the sheet does not have are left out."""
    shown = {fact.name: fact.shown for fact in sheet.facts}
    sentences = []
    if "score_origin" in shown:
        sentences.append(
            f"The account was scored {shown['score']}, from {shown['score_origin']}, for {shown['score_time']}."
        )
    else:
        sentences.append(f"The account was scored {shown['score']}.")
    reasons = [shown[name] for name in REASON_NAMES if name in shown]
    if reasons:
        sentences.append(f"The strongest reason is that {reasons[0]}.")
    sentences += [f"Another reason is that {reason}." for reason in reasons[1:]]
    sentences.append(f"The system chose {shown['action']}.")
    return " ".join(sentences)


def review_sheet(texts: Sequence[Mapping[str, Any]], count: int, seed: int) -> tuple[str, dict[str, str]]:
    """
    Purpose:
        Makes the page the owner reads by hand.

    Inputs:
        texts: One entry per case with case_id, copilot, template and cautions. Only cases with a copilot text that
            may be shown.
        count: How many cases to draw, 20 in the plan. All of them when there are fewer.
        seed: Makes the draw repeatable.

    Returns the page in Markdown and the key: case id -> which text is A.
    """
    draw = random.Random(seed)
    chosen = draw.sample(list(texts), min(count, len(texts)))
    lines = [
        "# Which text explains the case better?", "",
        "Read A and B and write A, B or = (no difference) after \"Better:\". Under \"Wrong:\" write what is false or "
        "misleading, or leave it empty. You are not told which text is the copilot's.", "",
    ]
    key = {}
    for number, entry in enumerate(chosen, start=1):
        first = draw.choice([COPILOT, TEMPLATE])
        second = TEMPLATE if first == COPILOT else COPILOT
        key[str(entry["case_id"])] = first
        lines += [
            f"## {number}. Case {entry['case_id']}", "", f"**A:** {entry[first]}", "", f"**B:** {entry[second]}", "",
            f"Shown under both: {entry['cautions'] or 'nothing'}", "", "Better:", "", "Wrong:", "",
        ]
    return "\n".join(lines), key


def count_votes(page: str, key: Mapping[str, str]) -> dict[str, int]:
    """
    Reads the filled page and counts the votes for each text.

    Returns the counts of copilot, template, no difference and still open. Raises ValueError for a vote that is not A,
    B or =, or a case the key does not know.
    """
    votes = {COPILOT: 0, TEMPLATE: 0, "no_difference": 0, "open": 0}
    case_id = None
    for line in page.splitlines():
        if line.startswith("## "):
            case_id = line.rsplit(" ", 1)[1]
            if case_id not in key:
                raise ValueError(f"case {case_id} is not in the key")
        elif line.startswith("Better:"):
            vote = line.removeprefix("Better:").strip().upper()
            if case_id is None or vote not in ("", "A", "B", "="):
                raise ValueError(f"case {case_id}: write A, B or =, not {vote!r}")
            if vote == "":
                votes["open"] += 1
            elif vote == "=":
                votes["no_difference"] += 1
            else:
                first_is_copilot = key[case_id] == COPILOT
                votes[COPILOT if (vote == "A") == first_is_copilot else TEMPLATE] += 1
    return votes
