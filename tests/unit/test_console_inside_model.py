# File: tests/unit/test_console_inside_model.py
# Purpose: What "Inside the model" shows is what the model did: the same leaves, votes that add up, honest refusals.
"""
A small model is trained here, with missing values and a fact made of words, so the real XGBoost checks our walk
through its trees. The real payment model is not in the repository; the showcase uses it on the laptop.
"""

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from api.v1 import console_inside_model
from api.v1.console_explain import ExplanationUnavailable, ModelRow
from api.v1.console_inside_model import FactChange, InsideModelRequest, look_inside, read_model, walk_tree
from api.v1.errors import ApiError

xgb = pytest.importorskip("xgboost")

pytestmark = [pytest.mark.ml, pytest.mark.anyio]

NAMES = ["amount", "age_days", "payee_risk", "channel"]
WORDS = ["atm", "upi_app", "web"]
TREES = 25


@pytest.fixture(scope="module")
def data() -> np.ndarray:
    """500 rows of facts. A fifth of all payee risks is missing, and the channel is the place of a word."""
    random = np.random.default_rng(7)
    rows = random.random((500, 4)).astype(np.float32)
    rows[:, 3] = random.integers(0, 3, 500)
    rows[random.random(500) < 0.2, 2] = np.nan
    return rows


@pytest.fixture(scope="module")
def booster(data: np.ndarray) -> Any:
    """A model of 25 trees. Its starting value is not 0.5, which would hide a forgotten starting value."""
    labels = ((np.nan_to_num(data[:, 2], nan=0.9) + data[:, 0] > 1.1) | (data[:, 3] == 2)).astype(int)
    return xgb.train(
        {"objective": "binary:logistic", "max_depth": 4, "base_score": 0.2, "seed": 1},
        xgb.DMatrix(data, label=labels), num_boost_round=TREES,
    )


def _row(booster: Any, facts: np.ndarray, stored: float | None = None) -> ModelRow:
    """A stored decision over these facts. Its score is the model's own unless the test gives another one."""
    score = float(booster.predict(xgb.DMatrix(facts.reshape(1, -1)))[0]) if stored is None else stored
    values = {name: float(value) for name, value in zip(NAMES, facts) if name != "payee_risk"}
    logged = SimpleNamespace(logged_values=values, payee_view=SimpleNamespace(raw_score=float(facts[2])))
    return ModelRow(
        logged=logged, feature_names=NAMES, matrix=facts.reshape(1, -1), categorical_encodings={"channel": WORDS},
        stored_score=score, booster=booster,
    )


@pytest.fixture
def ask(booster: Any, data: np.ndarray, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Asks the backend about one decision whose facts are a row of the data."""

    async def ask_about(index: int, stored: float | None = None, **wanted: Any) -> Any:
        async def load(*_: Any) -> ModelRow:
            return _row(booster, data[index], stored)

        monkeypatch.setattr(console_inside_model, "load_model_row", load)
        return await look_inside("bank_0", "pmt", InsideModelRequest(**wanted), None)

    return ask_about


async def test_every_walk_ends_at_the_models_own_leaf(booster: Any, data: np.ndarray) -> None:
    """All 500 rows through all 25 trees, missing facts included."""
    own = booster.predict(xgb.DMatrix(data), pred_leaf=True).astype(int)
    trees = read_model(booster).trees
    walked = [[list(walk_tree(tree, row, None))[-1]["nodeid"] for tree in trees] for row in data]
    assert np.array_equal(np.array(walked), own)


async def test_a_value_exactly_on_the_limit_goes_to_no(booster: Any, data: np.ndarray) -> None:
    """The question is "below", so the limit itself is not below. Data on a border is where a copy goes wrong."""
    tree = read_model(booster).trees[0]
    facts = data[0].copy()
    column = int(str(tree["split"]).removeprefix("f"))
    facts[column] = np.float32(tree["split_condition"])
    first_step = list(walk_tree(tree, facts, None))[1]
    assert first_step["nodeid"] == tree["no"]


async def test_the_votes_add_up_to_the_stored_score(ask: Any) -> None:
    answer = await ask(3)
    assert answer.available and (answer.tree_count, answer.fact_count) == (TREES, 4)
    assert answer.start == pytest.approx(math.log(0.2 / 0.8))
    logged = answer.logged
    assert len(logged.votes) == TREES
    assert logged.margin == pytest.approx(answer.start + sum(logged.votes))
    assert logged.score == pytest.approx(answer.stored_score, abs=1e-6)
    assert logged.path.vote == max(logged.votes, key=abs), "without a choice the strongest vote is explained"


async def test_the_questions_of_a_tree_lead_to_its_vote(ask: Any, booster: Any, data: np.ndarray) -> None:
    """The answers are checked by hand here: every "yes" is a value below its limit."""
    missing = int(np.flatnonzero(np.isnan(data[:, 2]))[0])
    unknown = 0
    for number in range(1, TREES + 1):
        path = (await ask(missing, tree=number)).logged.path
        assert path.tree == number and 1 <= len(path.questions) <= 4
        for question in path.questions:
            value = data[missing][NAMES.index(question.fact)]
            if question.answer == "unknown":
                assert question.fact == "payee_risk" and question.value is None
                unknown += 1
            else:
                assert (question.answer == "yes") == bool(value < np.float32(question.limit))
    assert unknown > 0


async def test_a_score_from_another_model_is_not_explained(ask: Any, booster: Any, data: np.ndarray) -> None:
    answer = await ask(3, stored=0.123)
    assert not answer.available and answer.logged is None and answer.facts is None
    assert answer.reason == "the votes do not add up to the stored score"


async def test_a_walk_that_differs_from_the_model_is_not_shown(ask: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    real = console_inside_model.walk_tree

    def always_the_first_child(tree: dict[str, Any], facts: Any, names: Any) -> Any:
        node = tree
        while "leaf" not in node:
            yield node
            node = node["children"][0]
        yield node

    assert (await ask(3)).available
    monkeypatch.setattr(console_inside_model, "walk_tree", always_the_first_child)
    answer = await ask(3)
    assert not answer.available and "differ from the model's own" in answer.reason
    assert real is not always_the_first_child


async def test_a_changed_fact_gives_the_votes_of_the_model_for_that_fact(
    ask: Any, booster: Any, data: np.ndarray
) -> None:
    answer = await ask(3, change=FactChange(fact="payee_risk", value=0.95))
    facts = data[3].copy()
    facts[2] = 0.95
    expected = float(booster.predict(xgb.DMatrix(facts.reshape(1, -1)))[0])
    changed = answer.changed
    assert changed.score == pytest.approx(expected, abs=1e-6)
    assert changed.moved_trees == [
        number for number, (was, now) in enumerate(zip(answer.logged.votes, changed.votes), 1) if was != now
    ]
    assert changed.moved_trees and changed.path.tree == answer.logged.path.tree
    assert answer.logged.score == pytest.approx(answer.stored_score, abs=1e-6), "the stored decision stays as it was"


async def test_a_word_and_not_known_can_be_chosen(ask: Any, booster: Any, data: np.ndarray) -> None:
    for fact, value, number in (("channel", "web", 2.0), ("payee_risk", None, math.nan)):
        facts = data[3].copy()
        facts[NAMES.index(fact)] = number
        expected = float(booster.predict(xgb.DMatrix(facts.reshape(1, -1)))[0])
        answer = await ask(3, change=FactChange(fact=fact, value=value))
        assert answer.changed.score == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(("wanted", "code"), [
    ({"tree": 0}, "unknown_tree"), ({"tree": TREES + 1}, "unknown_tree"),
    ({"change": {"fact": "shoe_size", "value": 1}}, "unknown_fact"),
    ({"change": {"fact": "channel", "value": "pigeon"}}, "invalid_value"),
    ({"change": {"fact": "amount", "value": "much"}}, "invalid_value"),
])
async def test_what_does_not_exist_is_refused(ask: Any, wanted: dict[str, Any], code: str) -> None:
    with pytest.raises(ApiError) as refused:
        await ask(3, **wanted)
    assert (refused.value.status, refused.value.code) == (422, code)


async def test_without_the_model_file_the_reason_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    async def missing(*_: Any) -> ModelRow:
        raise ExplanationUnavailable("model file not available")

    monkeypatch.setattr(console_inside_model, "load_model_row", missing)
    answer = await look_inside("bank_0", "pmt", InsideModelRequest(), None)
    assert answer.model_dump(exclude_none=True) == {"available": False, "reason": "model file not available"}
