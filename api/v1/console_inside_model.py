# File: api/v1/console_inside_model.py
# Purpose: One stored decision seen from inside the payment model: every tree's vote, the path through a tree, and
#          what the votes would be if one fact were different (Console round 4).
"""
How the model works, in four sentences
    The model is a list of small decision trees. Each tree asks a few questions about the facts of the payment, such as
    "is payee_risk below 0.31?", and ends at a number, its vote. All votes are added to a starting value. The sum is
    turned into a score between 0 and 1.

    Example with three trees: start -2.0, votes +0.8, -0.1 and +2.4. The sum is 1.1, and the score is
    1 / (1 + e^-1.1) = 0.750.

What is checked before anything is shown
    1. The path that this file walks through each tree must end where XGBoost itself ends. Otherwise the page would
       show a wrong question.
    2. The votes must add up to the score that was stored when the decision was made.
    If one of the two fails, the answer is "unavailable" with the reason, and no vote is given.

Nothing here writes, and nothing decides: a changed fact only shows what this one model would say. What the whole
engine would do, with its thresholds and rules, is the what-if of the Investigate page.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
import orjson

from api.v1.console_explain import (
    LARGEST_SCORE_DIFFERENCE,
    ExplanationUnavailable,
    ModelRow,
    feature_meaning,
    load_model_row,
    logged_fact_values,
)
from api.v1.console_models import ConsoleModel
from api.v1.errors import ApiError

__all__ = ["InsideModelRequest", "InsideModelResponse", "look_inside", "walk_tree"]


class FactChange(ConsoleModel):
    """One fact with another value. `value` is a number, one of the fact's words, or null for "not known"."""

    fact: str
    value: float | str | None


class InsideModelRequest(ConsoleModel):
    """What to show: which tree's path (counted from 1; null for the strongest vote), and an optional changed fact."""

    tree: int | None = None
    change: FactChange | None = None


class TreeQuestion(ConsoleModel):
    """
    One question on the way through a tree: is `fact` below `limit`? `answer` is "unknown" when the fact is missing; the
    tree then goes the way it learned for missing facts.
    """

    fact: str
    value: float | None
    limit: float
    answer: Literal["yes", "no", "unknown"]


class TreePath(ConsoleModel):
    """The questions one tree asked, in order, and the vote at the end."""

    tree: int
    questions: list[TreeQuestion]
    vote: float


class ModelFact(ConsoleModel):
    """One fact the model uses, with the value it had. `words` lists the allowed words of a fact made of words."""

    name: str
    value: Any
    group: str | None
    definition: str | None
    words: list[str] | None


class ModelVotes(ConsoleModel):
    """All votes for one set of facts. start + the sum of the votes = margin, and margin gives the score."""

    votes: list[float]
    margin: float
    score: float
    path: TreePath


class ChangedVotes(ModelVotes):
    """The votes with one fact changed. `moved_trees` are the trees (from 1) whose vote is another one now."""

    fact: str
    before: Any
    after: float | str | None
    moved_trees: list[int]


class InsideModelResponse(ConsoleModel):
    """The model from inside for one stored decision, or the reason why it cannot be shown."""

    available: bool
    reason: str | None = None
    tree_count: int | None = None
    fact_count: int | None = None
    #: The value all votes are added to, on the model's own scale.
    start: float | None = None
    stored_score: float | None = None
    logged: ModelVotes | None = None
    changed: ChangedVotes | None = None
    facts: list[ModelFact] | None = None


@dataclass(frozen=True)
class ReadableModel:
    """The trees of a booster as nested dictionaries, and the starting value."""

    trees: tuple[dict[str, Any], ...]
    start: float


@lru_cache(maxsize=2)
def read_model(booster: Any) -> ReadableModel:
    """
    Reads the trees out of the booster in memory. It is done once per booster, because it takes far longer than the
    walk. A booster is its own key here: two different ones never share an entry.
    """
    trees = tuple(orjson.loads(text) for text in booster.get_dump(dump_format="json"))
    settings = orjson.loads(booster.save_config())["learner"]
    if settings["objective"]["name"] != "binary:logistic":
        raise ExplanationUnavailable(f"the model's objective is {settings['objective']['name']}, not binary:logistic")
    # XGBoost writes the starting value as a probability in a text, "5E-1" or in newer versions "[5E-1]".
    probability = float(str(settings["learner_model_param"]["base_score"]).strip("[]"))
    return ReadableModel(trees, math.log(probability / (1 - probability)))


def _fact_index(split: str | int, names: list[str] | None) -> int:
    """The column of a question's fact. XGBoost writes "f12" for column 12, or the name when it knows the names."""
    if names is not None and split in names:
        return names.index(str(split))
    return int(str(split).removeprefix("f"))


def walk_tree(tree: dict[str, Any], facts: np.ndarray, names: list[str] | None) -> Iterator[dict[str, Any]]:
    """
    Follows one row of facts through one tree and gives every node on the way; the last one is the leaf.

    A question is "value < limit", in 32-bit numbers as in XGBoost: 0.1 in 64 bits is not below the 0.1 of a tree,
    but it can be in 32 bits, so the comparison has to use the same numbers.
    """
    node = tree
    while "leaf" not in node:
        yield node
        value = facts[_fact_index(node["split"], names)]
        if np.isnan(value):
            following = node["missing"]
        else:
            following = node["yes"] if np.float32(value) < np.float32(node["split_condition"]) else node["no"]
        node = next(child for child in node["children"] if child["nodeid"] == following)
    yield node


def _sigmoid(margin: float) -> float:
    """Turns a sum of votes into a score from 0 to 1. np.logaddexp keeps very large sums from overflowing."""
    return float(np.exp(-np.logaddexp(0.0, -margin)))


def _path(model: ReadableModel, row: ModelRow, facts: np.ndarray, tree_number: int) -> TreePath:
    """The questions and the vote of one tree, with the names of the facts."""
    questions = []
    *nodes, leaf = walk_tree(model.trees[tree_number - 1], facts, row.booster.feature_names)
    for node in nodes:
        column = _fact_index(node["split"], row.booster.feature_names)
        value, limit = float(facts[column]), float(node["split_condition"])
        answer: Literal["yes", "no", "unknown"]
        if math.isnan(value):
            answer = "unknown"
        else:
            answer = "yes" if np.float32(value) < np.float32(limit) else "no"
        questions.append(TreeQuestion(
            fact=row.feature_names[column], value=None if math.isnan(value) else value, limit=limit, answer=answer
        ))
    return TreePath(tree=tree_number, questions=questions, vote=float(leaf["leaf"]))


def _votes(model: ReadableModel, row: ModelRow, facts: np.ndarray, tree_number: int | None) -> ModelVotes:
    """
    Walks every tree and adds up. Raises ExplanationUnavailable when one walk ends at another leaf than XGBoost's own.
    """
    import xgboost as xgb

    leaves = [list(walk_tree(tree, facts, row.booster.feature_names))[-1] for tree in model.trees]
    own = row.booster.predict(
        xgb.DMatrix(facts.reshape(1, -1), feature_names=row.booster.feature_names), pred_leaf=True
    ).reshape(-1)
    if [int(leaf["nodeid"]) for leaf in leaves] != [int(leaf) for leaf in own]:
        raise ExplanationUnavailable("the paths through the trees differ from the model's own")
    votes = [float(leaf["leaf"]) for leaf in leaves]
    margin = model.start + math.fsum(votes)
    if tree_number is None:
        tree_number = max(range(len(votes)), key=lambda index: abs(votes[index])) + 1
    return ModelVotes(
        votes=votes, margin=margin, score=_sigmoid(margin), path=_path(model, row, facts, tree_number)
    )


def _changed_facts(row: ModelRow, change: FactChange) -> np.ndarray:
    """The row with one fact replaced. A word becomes its place in the fact's list, as when the model was trained."""
    if change.fact not in row.feature_names:
        raise ApiError(422, "unknown_fact", f"The model has no fact {change.fact!r}")
    words = row.categorical_encodings.get(change.fact)
    if change.value is None:
        number = math.nan
    elif words is not None:
        if change.value not in words:
            raise ApiError(422, "invalid_value", f"{change.fact} must be one of {', '.join(words)}")
        number = float(list(words).index(change.value))
    elif isinstance(change.value, str) or not math.isfinite(change.value):
        raise ApiError(422, "invalid_value", f"{change.fact} must be a number")
    else:
        number = float(change.value)
    facts = np.array(row.matrix[0], dtype=np.float32)
    facts[row.feature_names.index(change.fact)] = number
    return facts


async def look_inside(bank_id: str, payment_id: str, wanted: InsideModelRequest, request: Any) -> InsideModelResponse:
    """
    Shows one stored decision from inside the model. Only reads.
    Raises ApiError 404 for an unknown payment, 409 for a decision no model made, 422 for a tree, fact or value that
    does not exist. Everything else that is missing answers available=False with the reason.
    """
    try:
        row = await load_model_row(bank_id, payment_id, request)
        model = read_model(row.booster)
        if wanted.tree is not None and not 1 <= wanted.tree <= len(model.trees):
            raise ApiError(422, "unknown_tree", f"The model has the trees 1 to {len(model.trees)}")
        logged = _votes(model, row, np.asarray(row.matrix[0], dtype=np.float32), wanted.tree)
        if abs(logged.score - row.stored_score) > LARGEST_SCORE_DIFFERENCE:
            raise ExplanationUnavailable("the votes do not add up to the stored score")
        values = logged_fact_values(row)
        changed = None
        if wanted.change is not None:
            facts = _changed_facts(row, wanted.change)
            # Without a chosen tree the same tree is shown before and after, so that the two paths can be compared.
            now = _votes(model, row, facts, logged.path.tree)
            before_and_after = enumerate(zip(logged.votes, now.votes), start=1)
            changed = ChangedVotes(
                **now.model_dump(), fact=wanted.change.fact, before=values.get(wanted.change.fact),
                after=wanted.change.value,
                moved_trees=[number for number, (was, vote) in before_and_after if was != vote],
            )
    except (ExplanationUnavailable, ImportError) as error:
        reason = "xgboost not available" if isinstance(error, ImportError) else str(error)
        return InsideModelResponse(available=False, reason=reason)
    return InsideModelResponse(
        available=True, tree_count=len(model.trees), fact_count=len(row.feature_names), start=model.start,
        stored_score=row.stored_score, logged=logged, changed=changed,
        facts=[_fact(name, values.get(name), row.categorical_encodings.get(name)) for name in row.feature_names],
    )


def _fact(name: str, value: Any, words: Any) -> ModelFact:
    """One fact with its meaning in words. A missing number (NaN) becomes null, because JSON has no NaN."""
    group, definition = feature_meaning(name)
    missing = isinstance(value, float) and math.isnan(value)
    return ModelFact(
        name=name, value=None if missing else value, group=group, definition=definition,
        words=None if words is None else list(words),
    )
