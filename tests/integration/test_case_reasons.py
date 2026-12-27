# File: tests/integration/test_case_reasons.py
# Purpose: Level 25a: the reasons of a case belong to the score its decision used, or the case says that they do not.
"""
Real Postgres and Redis, the real day close, the real live scoring and the real chooser. Only the model is a small one
made here, because the account model is not in git. Always true: a case with reasons has the score of its decision.
"""

# ruff: noqa: F811  (pytest finds the two imported fixtures by the names of the arguments)
import hashlib
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import asyncpg
import numpy
import pytest
import redis
import xgboost

from api.v1.bank_scope import bank_scoped_transaction
from core.config_validator import load_yaml, validate_file
from decisions.account_calibration import calibrate_account_score
from decisions.action_chooser import ActionCase, ComplaintRef
from decisions.action_config import DEFAULT_COSTS_PATH, load_decision_costs
from decisions.action_runner import decide_and_store
from decisions.action_store import costs_file_sha256
from decisions.case_reason_worker import explain_all_banks
from decisions.case_reasons import (
    CONFIG_PATH,
    REASON_CODES_PATH,
    AccountExplainer,
    CaseReasonsConfig,
    explain_waiting_cases,
    load_case_reasons_config,
    load_explainer,
)
from decisions.copilot_facts import FACT_WORDS_PATH, _reason_fact, read_case_sheets
from decisions.mule_account_model import account_model_feature_names
from decisions.payment_calibration import Calibrator
from features.account_keys import get_default_settings
from features.day_close import close_bank_day, score_accounts_at
from features.live_account_risk import BankProgress, rescore_changed_accounts
from features.live_risk_store import live_risk_key, read_newest_risk, write_live_risk
from features.payee_risk_store import AccountRisk
from tests.integration.conftest import get_test_database_url
from tests.integration.test_live_score_equals_day_close import (
    ACCOUNTS,
    BANK,
    MIDDAY,
    MIDNIGHT,
    pay,
    seed,
    set_watermarks,
)
from tests.integration.test_live_score_equals_day_close import redis_client as redis_client
from tests.integration.test_live_score_equals_day_close import run_id as run_id

pytestmark = [pytest.mark.anyio, pytest.mark.needs_stack]

MULE = ACCOUNTS[0]
#: The newest payment that seed() gives the mule before MIDDAY, so the moment of its live score.
SCORED_AT = MIDDAY - timedelta(minutes=5)
COSTS = load_decision_costs()
#: Every score becomes a high probability, so every decision acts and opens a case. Different scores stay different.
RISING = Calibrator(x_thresholds=(0.0, 1.0), y_thresholds=(0.95, 0.99))
#: Every score becomes the same probability: only the raw score can show a difference.
FLAT = Calibrator(x_thresholds=(0.0, 1.0), y_thresholds=(0.97, 0.97))


def make_explainer(calibrator: Calibrator = RISING, rounds: int = 30) -> AccountExplainer:
    """A small model with the features of the account model. It learned noise, which is enough: it uses many of them."""
    names = account_model_feature_names()
    noise = numpy.random.default_rng(25)
    rows = noise.lognormal(3, 3, size=(600, len(names)))
    answers = (rows[:, :12].sum(axis=1) > numpy.median(rows[:, :12].sum(axis=1))).astype(int)
    booster = xgboost.train(
        {"objective": "binary:logistic", "max_depth": 4, "seed": 25}, xgboost.DMatrix(rows, label=answers), rounds
    )
    config = CaseReasonsConfig(REASON_CODES_PATH, "a" * 64, 3, 1e-5, 100, 1)
    return AccountExplainer(booster, config, calibrator, load_yaml(REASON_CODES_PATH)["features"])


class BoosterScorer:
    """Takes the place of Triton: the same model as the explainer, asked for its probability in the usual way."""

    def __init__(self, explainer: AccountExplainer) -> None:
        self._booster = explainer.booster

    async def score(self, rows: list[list[float]]) -> list[float]:
        return [float(value) for value in self._booster.predict(xgboost.DMatrix(rows))]


async def open_case(
    connection: Any, client: redis.Redis, run_id: str, explainer: AccountExplainer, source: str, **changes: Any
) -> int:
    """Scores the mule at the source's moment, decides on that score a little later, and returns the case."""
    live = source == "live"
    moment = MIDDAY if live else MIDNIGHT
    await seed(connection, client, run_id, moment)
    set_watermarks(client, run_id, moment)
    scorer = BoosterScorer(explainer)
    if live:
        await rescore_changed_accounts(
            connection, client, run_id=run_id, progress=BankProgress(BANK), scorer=scorer,
            settings=get_default_settings(), kept_scores=20, run_scoped_watermarks=True,
        )
    else:
        await close_bank_day(connection, client, run_id=run_id, bank_id=BANK, boundary=moment, scorer=scorer)
    return await decide(connection, client, run_id, explainer, moment + timedelta(minutes=5), live, **changes)


async def decide(
    connection: Any, client: redis.Redis, run_id: str, explainer: AccountExplainer, at: Any, live: bool, **changes: Any
) -> int:
    """Decides on the newest score before `at`, as the tracer does, and returns the id of the case it opened."""
    risk = read_newest_risk(client, run_id, BANK, MULE, at, live_scores=live)
    assert risk is not None
    assert not live or risk.moment == SCORED_AT, "SCORED_AT must be the moment the live scoring chose"
    values: dict[str, Any] = {
        "case_id": f"acct:{at.isoformat()}", "bank_id": BANK, "account_id": MULE, "case_kind": "account",
        "account_type": "person", "mule_probability": calibrate_account_score(explainer.calibrator, risk.raw_score),
        "balance_paise": 5_000_000, "payment_amount_paise": None,
        "complaints": tuple(ComplaintRef(f"c{number}", 100_000, False) for number in range(3)),
        "decided_at_minute": int(at.timestamp() // 60), "risk_source": risk.source, "risk_scored_at": risk.moment,
    }
    decision_id = await decide_and_store(
        connection, None, explainer.calibrator, COSTS, costs_file_sha256(DEFAULT_COSTS_PATH), run_id, BANK,
        ActionCase(**{**values, **changes}),
    )
    case_id = await connection.fetchval("SELECT id FROM analyst_cases WHERE decision_id = $1", decision_id)
    assert case_id is not None, "the decision must open a case"
    return int(case_id)


async def explain(connection: Any, client: redis.Redis, run_id: str, explainer: AccountExplainer) -> int:
    """One round, with the rights the job has."""
    async with bank_scoped_transaction(connection, BANK) as scoped:
        return await explain_waiting_cases(scoped, client, BANK, explainer, run_id=run_id)


async def stored(connection: Any, case_id: int) -> dict[str, Any]:
    """The stored row, with its JSON read."""
    row = dict(await connection.fetchrow("SELECT * FROM case_reasons WHERE case_id = $1", case_id))
    row["reasons"] = json.loads(row["reasons"])
    row["facts"] = None if row["facts"] is None else json.loads(row["facts"])
    return row


async def late_payment(connection: Any, client: redis.Redis, run_id: str) -> None:
    """A large payment that happened before the score but arrived after it, and is now taken in."""
    arrives = MIDDAY + timedelta(minutes=10)
    for number in range(30):
        happened = SCORED_AT - timedelta(minutes=1 + number)
        await pay(connection, client, run_id, MULE, "credit", 90_000_000 + number, happened, 95_000_000, arrives)
    set_watermarks(client, run_id, arrives)


@pytest.mark.parametrize("source", ["day_close", "live"])
async def test_the_reasons_are_those_of_the_score_the_decision_used(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str, source: str
) -> None:
    connection, _ = isolated_schema
    explainer = make_explainer()
    case_id = await open_case(connection, redis_client, run_id, explainer, source)
    assert await explain(connection, redis_client, run_id, explainer) == 1

    row = await stored(connection, case_id)
    assert (row["status"], row["problem"], row["checked_against"]) == ("verified", None, "raw_score")
    assert row["model_sha256"] == "a" * 64
    # The decision's own probability, from the score that was worked out again.
    probability = await connection.fetchval("SELECT mule_probability FROM decisions")
    assert calibrate_account_score(RISING, row["recomputed_score"]) == pytest.approx(probability, abs=1e-6)

    # The model is asked a second time here, without our code: the three largest upward shares, strongest first.
    names = account_model_feature_names()
    values = [numpy.nan if row["facts"][name] is None else float(row["facts"][name]) for name in names]
    shares = explainer.booster.predict(xgboost.DMatrix([values]), pred_contribs=True)[0][:-1]
    expected = [names[index] for index in numpy.argsort(-shares)[:3] if shares[index] > 0]
    assert expected, "the test needs a model that finds a reason"
    assert [reason["feature"] for reason in row["reasons"]] == expected
    for reason in row["reasons"]:
        assert reason["value"] == row["facts"][reason["feature"]]
        assert reason["code"] == explainer.feature_codes[reason["feature"]]

    # Every fact, exactly as it is stored, can be put into words for the copilot.
    words = load_yaml(FACT_WORDS_PATH)["facts"]
    for name in names:
        assert " was " in _reason_fact("reason_a", name, row["facts"][name], case_id, words).shown
    async with bank_scoped_transaction(connection, BANK) as scoped:
        sheets = await read_case_sheets(scoped, BANK, case_id)
    assert {"score", "score_origin", "score_time", "action", "reason_a"} <= set(sheets.for_model.names)


async def test_reasons_are_stored_once_and_do_not_follow_newer_scores(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str
) -> None:
    connection, _ = isolated_schema
    explainer = make_explainer()
    case_id = await open_case(connection, redis_client, run_id, explainer, "live")
    await explain(connection, redis_client, run_id, explainer)
    before = await stored(connection, case_id)
    await late_payment(connection, redis_client, run_id)
    assert await explain(connection, redis_client, run_id, explainer) == 0
    assert await stored(connection, case_id) == before


async def test_a_payment_that_arrived_after_the_score_makes_the_facts_uncertain(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str
) -> None:
    """
    Here the late payments change the facts but not the score of this small model. Without the check of the facts, the
    case would be verified with facts the decision never had.
    """
    connection, _ = isolated_schema
    explainer = make_explainer()
    case_id = await open_case(connection, redis_client, run_id, explainer, "live")
    await late_payment(connection, redis_client, run_id)
    [now] = await score_accounts_at(
        redis_client, run_id=run_id, bank_id=BANK, moments={MULE: SCORED_AT},
        arrival_cutoff=MIDDAY + timedelta(minutes=10), scorer=BoosterScorer(explainer),
    )
    risk = read_newest_risk(redis_client, run_id, BANK, MULE, MIDDAY + timedelta(minutes=5), live_scores=True)
    assert risk is not None and now.raw_score == risk.raw_score, "the test needs an unchanged score"

    assert await explain(connection, redis_client, run_id, explainer) == 1
    row = await stored(connection, case_id)
    assert row["status"] == "not_verified"
    assert "arrived later" in row["problem"]
    assert (row["reasons"], row["facts"]) == ([], None)


@pytest.mark.parametrize("calibrator", [RISING, FLAT], ids=["another probability", "the same probability"])
async def test_a_model_that_gives_another_score_gives_no_reasons(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str, calibrator: Calibrator
) -> None:
    """
    Each of the two checks has to work alone. With the rising calibrator the raw score is taken out of Redis, so only
    the probability is left. With the flat one every score has the same probability, so only the raw score is left.
    """
    connection, _ = isolated_schema
    explainer = make_explainer(calibrator)
    case_id = await open_case(connection, redis_client, run_id, explainer, "live")
    if calibrator is RISING:
        redis_client.delete(live_risk_key(run_id, BANK, MULE))
    assert await explain(connection, redis_client, run_id, make_explainer(calibrator, rounds=3)) == 1
    row = await stored(connection, case_id)
    assert row["problem"] == "the facts found now give another score than the decision used"
    assert (row["status"], row["reasons"], row["facts"]) == ("not_verified", [], None)


async def test_without_the_raw_score_the_weaker_check_is_named(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str
) -> None:
    connection, _ = isolated_schema
    explainer = make_explainer()
    case_id = await open_case(connection, redis_client, run_id, explainer, "live")
    redis_client.delete(live_risk_key(run_id, BANK, MULE))
    await explain(connection, redis_client, run_id, explainer)
    row = await stored(connection, case_id)
    assert (row["status"], row["checked_against"]) == ("verified", "probability")


async def test_a_score_that_replaced_the_decisions_one_is_not_compared_with(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str
) -> None:
    """A second score of the same moment replaces the first. It is not the decision's, so it proves nothing."""
    connection, _ = isolated_schema
    explainer = make_explainer()
    case_id = await open_case(connection, redis_client, run_id, explainer, "live")
    write_live_risk(redis_client, run_id, BANK, MULE, AccountRisk(SCORED_AT, 0.123, 0), kept_scores=20)
    await explain(connection, redis_client, run_id, explainer)
    row = await stored(connection, case_id)
    assert (row["status"], row["checked_against"]) == ("verified", "probability")


async def test_a_live_case_waits_for_the_watermark_and_does_not_hold_up_others(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str
) -> None:
    connection, _ = isolated_schema
    explainer = make_explainer()
    live_case = await open_case(connection, redis_client, run_id, explainer, "live")
    unnamed = await decide(
        connection, redis_client, run_id, explainer, MIDDAY + timedelta(hours=1), True,
        risk_source=None, risk_scored_at=None,
    )
    for key in redis_client.scan_iter(match=f"acctwm:{run_id}:*"):
        redis_client.delete(key)
    assert await explain(connection, redis_client, run_id, explainer) == 1
    assert (await stored(connection, unnamed))["problem"] == "the decision does not say which score it used"

    set_watermarks(redis_client, run_id, MIDDAY)
    assert await explain(connection, redis_client, run_id, explainer) == 1
    assert (await stored(connection, live_case))["status"] == "verified"


async def test_a_day_close_without_its_facts_is_said_in_words(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str
) -> None:
    connection, _ = isolated_schema
    explainer = make_explainer()
    case_id = await open_case(connection, redis_client, run_id, explainer, "day_close")
    await connection.execute("DELETE FROM account_snapshots")
    await explain(connection, redis_client, run_id, explainer)
    assert (await stored(connection, case_id))["problem"] == "the facts of the day-close score are not stored"


async def test_unusable_facts_are_stored_as_a_problem_so_the_job_goes_on(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str
) -> None:
    connection, _ = isolated_schema
    explainer = make_explainer()
    case_id = await open_case(connection, redis_client, run_id, explainer, "day_close")
    await connection.execute("UPDATE account_snapshots SET feature_values = '[1, 2]'::jsonb")
    assert await explain(connection, redis_client, run_id, explainer) == 1
    row = await stored(connection, case_id)
    assert row["status"] == "not_verified"
    assert row["problem"].startswith("the facts of the score cannot be used:")
    assert await explain(connection, redis_client, run_id, explainer) == 0


async def test_another_bank_sees_nothing_and_nobody_can_change_a_row(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str
) -> None:
    connection, _ = isolated_schema
    explainer = make_explainer()
    await open_case(connection, redis_client, run_id, explainer, "live")
    async with bank_scoped_transaction(connection, "bank_1") as scoped:
        assert await explain_waiting_cases(scoped, redis_client, "bank_1", explainer) == 0
    await explain(connection, redis_client, run_id, explainer)
    async with bank_scoped_transaction(connection, "bank_1") as scoped:
        assert await scoped.fetchval("SELECT count(*) FROM case_reasons") == 0
    for change in ("UPDATE case_reasons SET problem = 'x'", "DELETE FROM case_reasons"):
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            async with bank_scoped_transaction(connection, BANK) as scoped:
                await scoped.execute(change)


async def test_the_table_refuses_reasons_without_a_check(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str
) -> None:
    connection, _ = isolated_schema
    case_id = await open_case(connection, redis_client, run_id, make_explainer(), "live")
    with pytest.raises(asyncpg.CheckViolationError, match="ck_case_reasons_complete"):
        await connection.execute(
            "INSERT INTO case_reasons (case_id, run_id, bank_id, account_id, status, problem, model_sha256, reasons) "
            "VALUES ($1, 'r', 'bank_0', 'a', 'not_verified', 'x', repeat('0', 64), '[{\"feature\": \"f\"}]')", case_id,
        )


async def test_a_problem_at_one_bank_does_not_stop_the_job_for_the_others(
    isolated_schema: Any, redis_client: redis.Redis, run_id: str
) -> None:
    connection, schema = isolated_schema
    explainer = make_explainer()
    case_id = await open_case(connection, redis_client, run_id, explainer, "day_close")
    pool = await asyncpg.create_pool(
        get_test_database_url(), min_size=1, max_size=1, server_settings={"search_path": schema}
    )
    async with pool:
        # The first bank does not exist, so its transaction is refused.
        assert await explain_all_banks(pool, redis_client, ["no_such_bank", BANK], explainer) == 1
        assert await explain_all_banks(pool, redis_client, [BANK], explainer) == 0
    assert (await stored(connection, case_id))["status"] == "verified"


def test_the_settings_are_valid_and_another_model_file_is_refused(tmp_path: Path) -> None:
    assert validate_file(CONFIG_PATH) == []
    settings = load_case_reasons_config()
    path = tmp_path / "model.json"
    make_explainer().booster.save_model(path)
    with pytest.raises(ValueError, match="expected"):
        load_explainer(replace(settings, model_path=path), RISING)

    right = hashlib.sha256(path.read_bytes()).hexdigest()
    explainer = load_explainer(replace(settings, model_path=path, model_sha256=right), RISING)
    assert set(account_model_feature_names()) <= set(explainer.feature_codes)

    three_features = xgboost.train({}, xgboost.DMatrix([[1.0, 2.0, 3.0]], label=[1]), 1)
    three_features.save_model(path)
    wrong_shape = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="takes 3 features"):
        load_explainer(replace(settings, model_path=path, model_sha256=wrong_shape), RISING)
