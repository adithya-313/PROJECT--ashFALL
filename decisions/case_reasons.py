# File: decisions/case_reasons.py
# Purpose: Work out why the account model gave a case its score, prove that it is that score, and store the reasons.
"""
What this file does
    A case is opened because an account got a high score. This file finds the facts the score was made from, puts them
    through the same model again and asks it how much each fact pushed the score up or down. The three strongest
    upward pushes are the reasons. They are stored once (migration 0029); the case page, the copilot, the search and
    the agent all read them from there.

Why the score is calculated again
    Only the score of a decision is certain. If the same facts and the same model give the same score, the reasons
    belong to it. If the score is another one, something changed in between, and the case is stored as not verified,
    with the problem in words and without reasons.

Where the facts come from
    day_close   The day close stored them in account_snapshots.
    live        Nobody stored them. They are worked out again from the account's state in Redis, for the moment of the
                score.

Why the same score is not enough for a live score
    A model of trees often gives two slightly different sets of facts the same score. Say 18 people had paid when the
    score was made, and a late payment makes it 19. The score may stay the same, and "19 people paid" would be wrong
    for this decision. So the facts are worked out twice: with what had arrived when the score's newest event arrived,
    which is the least the score can have known, and with everything that has arrived by now. Only when both are equal
    are they surely the facts of the score.

How much a fact pushed (TreeSHAP)
    XGBoost can split a score exactly into one share per fact plus a starting value. The shares are in the unit the
    model adds up in (log-odds, called the margin). Example: start -2.0, distinct_payers_24h +3.1, account_age_days
    -0.6 gives a margin of 0.5, and the sigmoid function turns 0.5 into the score 0.622.

Off the decision path
    Nothing here is called while a decision is made. decisions/case_reason_worker.py runs it afterwards.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import asyncpg

from core.config_validator import load_yaml
from decisions.account_calibration import calibrate_account_score
from decisions.payment_calibration import Calibrator
from features.account_keys import get_default_settings
from features.account_snapshots import compute_snapshot_values
from features.day_close import account_score_matrix, stored_snapshot_features
from features.ingest_watermark import get_bank_watermark
from features.live_account_risk import FEEDS
from features.live_risk_store import read_live_risk
from features.payee_risk_store import read_day_close_risk

__all__ = [
    "AccountExplainer",
    "CaseReasonsConfig",
    "Reason",
    "explain_waiting_cases",
    "load_case_reasons_config",
    "load_explainer",
]

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_PATH: Path = REPO_ROOT / "config" / "case_reasons.yaml"
REASON_CODES_PATH: Path = REPO_ROOT / "config" / "feature_reason_codes.yaml"

LIVE = "live"
DAY_CLOSE = "day_close"


@dataclass(frozen=True)
class CaseReasonsConfig:
    """The values of config/case_reasons.yaml; what each one means is written there."""

    model_path: Path
    model_sha256: str
    reasons_per_case: int
    largest_score_difference: float
    cases_per_round: int
    pause_seconds: float


def load_case_reasons_config(path: Path = CONFIG_PATH) -> CaseReasonsConfig:
    """Reads the settings. Raises KeyError for a missing one and ValueError for a number that is not above 0."""
    data = load_yaml(path)
    config = CaseReasonsConfig(
        model_path=REPO_ROOT / data["model_path"]["value"],
        model_sha256=str(data["model_sha256"]["value"]),
        reasons_per_case=int(data["reasons_per_case"]["value"]),
        largest_score_difference=float(data["largest_score_difference"]["value"]),
        cases_per_round=int(data["cases_per_round"]["value"]),
        pause_seconds=float(data["pause_seconds"]["value"]),
    )
    for name in ("reasons_per_case", "largest_score_difference", "cases_per_round", "pause_seconds"):
        if getattr(config, name) <= 0:
            raise ValueError(f"{path}: {name}.value must be above 0")
    return config


@dataclass(frozen=True)
class Reason:
    """
    One fact that pushed a score up.

    Fields:
        feature: The fact's name, as in data/schemas/feature_set_m1.yaml.
        code: Its group, as in config/feature_reason_codes.yaml, for example INFLOW.
        value: The fact's value. None when it was not known; the model can learn from that too.
        contribution: How much it pushed, in the unit of the margin.
    """

    feature: str
    code: str
    value: Any
    contribution: float


@dataclass(frozen=True)
class AccountExplainer:
    """
    Everything needed to explain an account score. Made by load_explainer.

    Fields:
        booster: The account model in memory.
        config: The settings, with the model's fingerprint.
        calibrator: Turns the model's raw score into the probability a decision stores.
        feature_codes: Feature name -> reason code.
    """

    booster: Any
    config: CaseReasonsConfig
    calibrator: Calibrator
    feature_codes: Mapping[str, str]

    def explain(self, facts: Mapping[str, Any]) -> tuple[float, tuple[Reason, ...]]:
        """
        Calculates the raw score of these facts and its strongest reasons.

        Input: feature name -> value, with every feature of the account model.
        Returns the raw score from 0 to 1 and at most reasons_per_case reasons, the strongest first. Facts that pushed
        the score down are left out: they do not explain why it is high.
        Raises ValueError for a missing or unusable fact.
        """
        # Imported here and not at the top, so that a program that only reads stored reasons does not need xgboost.
        import xgboost

        from decisions.mule_account_model import account_model_feature_names

        names = account_model_feature_names()
        row = account_score_matrix([facts])
        shares = self.booster.predict(xgboost.DMatrix(row), pred_contribs=True)[0]
        # XGBoost puts the starting value after the shares of the facts. math.fsum adds without rounding on the way.
        margin = math.fsum(float(share) for share in shares)
        score = 1.0 / (1.0 + math.exp(-margin))

        upward = [(float(share), name) for share, name in zip(shares[:-1], names, strict=True) if share > 0]
        # Strongest first. sorted keeps the model's order for equal shares, so the result is always the same.
        strongest = sorted(upward, key=lambda pair: -pair[0])[: self.config.reasons_per_case]
        reasons = tuple(Reason(name, self.feature_codes[name], facts[name], share) for share, name in strongest)
        return score, reasons


def load_explainer(config: CaseReasonsConfig, calibrator: Calibrator) -> AccountExplainer:
    """
    Loads the account model after comparing its file with the expected fingerprint.

    Raises FileNotFoundError when the file is missing and ValueError when it is another file, does not take the
    features of the account model, or a feature has no reason code. The job then does not start.
    """
    import xgboost

    from decisions.mule_account_model import account_model_feature_names

    content = config.model_path.read_bytes()
    found = hashlib.sha256(content).hexdigest()
    if found != config.model_sha256:
        raise ValueError(f"{config.model_path} has sha256 {found}, expected {config.model_sha256}")
    booster = xgboost.Booster()
    # The bytes that were checked are the bytes that are used; the file is not opened a second time.
    booster.load_model(bytearray(content))

    names = account_model_feature_names()
    if booster.num_features() != len(names):
        raise ValueError(f"the model takes {booster.num_features()} features, expected {len(names)}")
    feature_codes = load_yaml(REASON_CODES_PATH)["features"]
    without_code = [name for name in names if name not in feature_codes]
    if without_code:
        raise ValueError(f"these features have no reason code in {REASON_CODES_PATH}: {without_code}")
    return AccountExplainer(booster, config, calibrator, feature_codes)


@dataclass(frozen=True)
class _Outcome:
    """What is stored for one case: either reasons with their facts, or a problem."""

    problem: str | None = None
    checked_against: str | None = None
    score: float | None = None
    reasons: tuple[Reason, ...] = ()
    facts: Mapping[str, Any] | None = None


class _FactsUncertain(ValueError):
    """The facts of a live score cannot be told for certain. The message says why."""


async def _first_known(connection: asyncpg.Connection, case: asyncpg.Record) -> datetime | None:
    """
    Finds when the event arrived that a live score belongs to, or None when there is no such event.

    The moment of a live score is the time of the account's newest event at that point, and the score was only made
    after that event had arrived. FEEDS are the same five tables in which live scoring looks for events. When several
    events share the moment, the earliest arrival is taken: it is the least the score can have known.
    """
    arrivals = []
    for feed in FEEDS:
        arrival = await connection.fetchval(
            f"""
            SELECT min({feed.arrival}) FROM {feed.table} f {feed.join}
            WHERE f.bank_id = $1 AND starts_with({feed.row_id}, $2) AND {feed.account} = $3
              AND {feed.event_time} = $4 AND {feed.only}
            """,
            case["bank_id"], f"{case['run_id']}-", case["account_id"], case["risk_scored_at"],
        )
        if arrival is not None:
            arrivals.append(arrival)
    return min(arrivals) if arrivals else None


async def _read_facts(
    connection: asyncpg.Connection, redis_client: Any, case: asyncpg.Record, watermark: datetime | None
) -> dict[str, Any] | None:
    """
    Finds the facts of the score a decision used (see "Where the facts come from" at the top).
    Returns None when the day close left no row for that moment. Raises _FactsUncertain for a live score whose facts
    may have been others when it was made.
    """
    if case["risk_source"] == DAY_CLOSE:
        row = await connection.fetchval(
            """
            SELECT feature_values FROM account_snapshots
            WHERE bank_id = $1 AND run_id = $2 AND account_id = $3 AND snapshot_time = $4 AND snapshot_kind = 'daily'
            """,
            case["bank_id"], case["run_id"], case["account_id"], case["risk_scored_at"],
        )
        return None if row is None else stored_snapshot_features(row)
    assert watermark is not None, "live cases are only read when there is a watermark"

    def facts_known_at(cutoff: datetime) -> list[Any]:
        """The facts at the moment of the score, from what had arrived up to the cutoff."""
        return compute_snapshot_values(
            redis_client, run_id=case["run_id"], bank_id=case["bank_id"], account_id=case["account_id"],
            snapshot_time=case["risk_scored_at"], arrival_cutoff=cutoff, settings=get_default_settings(),
        )

    first_known = await _first_known(connection, case)
    if first_known is None:
        raise _FactsUncertain("the event that led to the live score is not stored")
    values = facts_known_at(watermark)
    if facts_known_at(first_known) != values:
        raise _FactsUncertain("something that happened before the live score arrived later than its newest event")
    return stored_snapshot_features(values)


def _stored_raw_score(redis_client: Any, case: asyncpg.Record, calibrator: Calibrator) -> float | None:
    """
    Finds the raw score the decision used, if Redis still has it.

    Redis keeps two day-close and 20 live scores per account, and a second score of the same moment replaces the first.
    So the score found must be of the right moment and give exactly the probability of the decision. Otherwise it is a
    later one, and None is returned.
    """
    scored_at = case["risk_scored_at"]
    read = read_live_risk if case["risk_source"] == LIVE else read_day_close_risk
    # Both readers look strictly before a moment, so the smallest possible step is added to include it.
    risk = read(
        redis_client, case["run_id"], case["bank_id"], case["account_id"], scored_at + timedelta(microseconds=1)
    )
    if risk is None or risk.moment != scored_at:
        return None
    if calibrate_account_score(calibrator, risk.raw_score) != case["mule_probability"]:
        return None
    return risk.raw_score


def _fits_probability(score: float, probability: float, explainer: AccountExplainer) -> bool:
    """
    Says whether a raw score can have given the probability of the decision.

    The calibrator never falls when the raw score rises. So the probability must lie between those of the lowest and
    the highest raw score that would still count as the same.
    """
    allowed = explainer.config.largest_score_difference
    lowest = calibrate_account_score(explainer.calibrator, max(0.0, score - allowed))
    highest = calibrate_account_score(explainer.calibrator, min(1.0, score + allowed))
    return lowest <= probability <= highest


async def _explain_case(
    connection: asyncpg.Connection,
    redis_client: Any,
    case: asyncpg.Record,
    watermark: datetime | None,
    explainer: AccountExplainer,
) -> _Outcome:
    """
    Works out the reasons of one case and checks them.

    Facts that cannot be used are a problem of this one case and are stored as such; otherwise the job would meet the
    same case again and again. Errors of Postgres and Redis are passed on, because they say nothing about the case.
    """
    if case["risk_source"] is None:
        return _Outcome(problem="the decision does not say which score it used")
    try:
        facts = await _read_facts(connection, redis_client, case, watermark)
        if facts is None:
            return _Outcome(problem="the facts of the day-close score are not stored")
        score, reasons = explainer.explain(facts)
    except _FactsUncertain as error:
        return _Outcome(problem=str(error))
    except ValueError as error:
        return _Outcome(problem=f"the facts of the score cannot be used: {error}")

    if not _fits_probability(score, case["mule_probability"], explainer):
        return _Outcome(problem="the facts found now give another score than the decision used", score=score)
    raw_score = _stored_raw_score(redis_client, case, explainer.calibrator)
    if raw_score is None:
        return _Outcome(None, "probability", score, reasons, facts)
    if abs(score - raw_score) > explainer.config.largest_score_difference:
        return _Outcome(problem="the facts found now give another score than the decision used", score=score)
    return _Outcome(None, "raw_score", score, reasons, facts)


async def explain_waiting_cases(
    connection: asyncpg.Connection,
    redis_client: Any,
    bank_id: str,
    explainer: AccountExplainer,
    *,
    run_id: str | None = None,
) -> int:
    """
    Purpose:
        Stores the reasons of the bank's cases that have none yet, the oldest first.

    Inputs:
        connection: A connection inside a transaction with this bank's rights only.
        redis_client: Holds the account state and the scores.
        bank_id: The bank.
        explainer: From load_explainer.
        run_id: None in a live plant: cases of every run, and the bank's shared watermark. An id for a run on its own
            world clock: only its cases, and its own watermark.

    Returns:
        How many cases got a row; at most cases_per_round. 0 means that nothing is waiting.

    Side effects / errors:
        Adds one row per case and never changes one. Without a watermark, cases with a live score are left for later:
        their facts cannot be worked out yet. Errors of Postgres and Redis are passed on, and nothing of the round is
        stored.
    """
    watermark = get_bank_watermark(redis_client, bank_id, run_id=run_id)
    cases = await connection.fetch(
        """
        SELECT c.id AS case_id, c.run_id, c.bank_id, c.account_id, d.mule_probability, d.risk_source, d.risk_scored_at
        FROM analyst_cases c
        JOIN decisions d ON d.id = c.decision_id AND d.bank_id = c.bank_id
        WHERE c.bank_id = $1 AND ($2::text IS NULL OR c.run_id = $2)
          AND NOT EXISTS (SELECT 1 FROM case_reasons r WHERE r.case_id = c.id)
          AND ($3 OR d.risk_source IS DISTINCT FROM 'live')
        ORDER BY c.id
        LIMIT $4
        """,
        bank_id, run_id, watermark is not None, explainer.config.cases_per_round,
    )
    for case in cases:
        outcome = await _explain_case(connection, redis_client, case, watermark, explainer)
        reasons = [
            {"feature": r.feature, "code": r.code, "value": r.value, "contribution": r.contribution}
            for r in outcome.reasons
        ]
        # ON CONFLICT: should two jobs ever run at once, the first row stays.
        await connection.execute(
            """
            INSERT INTO case_reasons (
                case_id, run_id, bank_id, account_id, status, problem, checked_against, recomputed_score, model_sha256,
                reasons, facts
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb, $11::jsonb)
            ON CONFLICT (case_id) DO NOTHING
            """,
            case["case_id"], case["run_id"], bank_id, case["account_id"],
            "verified" if outcome.problem is None else "not_verified", outcome.problem, outcome.checked_against,
            outcome.score, explainer.config.model_sha256, json.dumps(reasons, allow_nan=False),
            None if outcome.facts is None else json.dumps(outcome.facts, allow_nan=False),
        )
    return len(cases)
