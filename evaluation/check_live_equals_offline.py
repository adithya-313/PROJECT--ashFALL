# File: evaluation/check_live_equals_offline.py
# Purpose: Proves, from inside a Linux container, that the live Triton payment scorer returns the frozen
#          native payment model's own scores, and that a stopped Triton falls back to the rules path.
"""
WHAT:
    Runs two checks of the Level 19 payment decision path on real logged validation payments.
    - parity: the first 1,000 validation payments are scored twice on the same build_matrix output:
      once through decisions.PaymentScorer, which asks Triton for `mule_payment_xgb`, and once through
      the frozen native model `runs/full/payment_model_v2/C1/frozen_model.json`. It prints how many rows
      were scored, the largest absolute difference between the two score columns, and the share of rows
      on which both give the same hold / warn / allow answer.
    - fallback: with Triton stopped, one validation payment goes through decide_payment in
      models_with_fallback, and the path and fallback reason it answers with are printed.

WHY:
    A-074 (f) makes the served model the live decision path, and the served ONNX file is an export of the
    frozen native model. A score that differs from the frozen model's own score is a decision that cannot
    be reproduced offline, so the equality is measured against real validation rows rather than assumed
    from the export. The second check proves the other half of the same contract: when the model cannot
    answer, the decision path answers through the rules path and names the failure instead of inventing a
    score.

TERM: parity: the served model and the frozen native model return the same raw score for the same row
      (to within MAX_ABS_DIFF_LIMIT, which covers float32 storage on the wire).
TERM: action agreement: the share of rows where both scores map to the same hold / warn / allow answer
      under the config thresholds. It must be 1.0, because a score difference that flips one decision is
      a serving defect even when it is numerically small.

How to read this file
    load_feature_order and load_rows give the frozen feature order and the real validation rows with
    their payee_risk already attached (the same loader the training run used, so the matrix is built the
    way the model was trained). run_parity scores those rows through the live scorer and the frozen model
    and compares them. run_fallback drives decide_payment once with the model unreachable. Both modes
    print the container's monotonic clock resolution first, because the deadline the scorer obeys can only
    be enforced on a clock fine enough to measure it.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import xgboost

from decisions.payment_encoding import build_matrix, load_payment_feature_order
from decisions.payment_scorer import (
    DEFAULT_FEATURE_ORDER_PATH,
    PAYEE_RISK,
    DecisionThresholds,
    PayeeView,
    PaymentScorer,
    PaymentServingSettings,
    Verdict,
    _action_for,
    decide_payment,
    load_decision_thresholds,
    load_payment_serving_settings,
)
from decisions.rules_config import RulesConfig, load_serving_rules_config
from evaluation.payment_model import load_split_rows

REPO_ROOT = Path(__file__).resolve().parents[1]
VALIDATION_SPLIT = "validation"
VALIDATION_DATASET_DIRS: tuple[Path, ...] = tuple(
    sorted((REPO_ROOT / "runs" / "full" / "datasets").glob("validation-*"))
)
OOF_ROOT = REPO_ROOT / "runs" / "full" / "payment_oof"
FROZEN_MODEL_PATH = REPO_ROOT / "runs" / "full" / "payment_model_v2" / "C1" / "frozen_model.json"

DEFAULT_ROWS = 1000
#: The served ONNX model stores its inputs as float32, so a score can differ in the last few bits.
MAX_ABS_DIFF_LIMIT = 1e-5
#: Every row must get the same decision from both score columns.
REQUIRED_ACTION_AGREEMENT = 1.0
#: The mode that asks the model and falls back to the rules when it cannot answer.
SCORING_MODE = "models_with_fallback"
#: The two fallback reasons an unreachable Triton may produce.
FALLBACK_REASONS = ("model_error", "timeout")
#: The payee view's fired-rule count used for the fallback check. It only routes the answer through the
#: rules path, so the value is not a measurement; zero keeps the answer deterministic ("allow").
FALLBACK_RULES_FIRED = 0


def clock_resolution() -> float:
    """
    WHAT: Returns this host's monotonic clock resolution, in seconds.

    WHY: The scorer's deadline is a fraction of a millisecond in config, so a coarse clock can expire it
    before the call runs. Printing the resolution proves the container's clock is fine enough to enforce it.
    """
    return time.get_clock_info("monotonic").resolution


def load_feature_order() -> tuple[list[str], dict[str, list[str]]]:
    """
    WHAT: Returns the frozen payment feature order and its frozen categorical encodings.

    WHY: Both come from `config/mule_payment_feature_order.yaml`, so the check builds its matrix in the
    same column order and with the same code tables the model was trained on.

    Raises:
        ValueError: If the frozen feature order is malformed or its sha256 does not match.
    """
    order = load_payment_feature_order(DEFAULT_FEATURE_ORDER_PATH)
    features: list[str] = list(order["features"])
    encodings: dict[str, list[str]] = {
        name: list(values) for name, values in order["categorical_encodings"].items()
    }
    return features, encodings


def load_rows(features: Sequence[str], rows: int) -> pa.Table:
    """
    WHAT: Returns the first `rows` validation payments with their payee_risk attached.

    WHY: The rows come from the logged validation datasets through `load_split_rows`, the same loader the
    training run used, so the check scores real payments in the frozen feature order instead of rows this
    script invented.

    Raises:
        SystemExit: If there is no validation dataset, or the split holds fewer rows than were asked for.
    """
    if not VALIDATION_DATASET_DIRS:
        raise SystemExit(f"no validation dataset under {REPO_ROOT / 'runs' / 'full' / 'datasets'}")
    table = load_split_rows(VALIDATION_DATASET_DIRS, VALIDATION_SPLIT, features, OOF_ROOT)
    if table.num_rows < rows:
        raise SystemExit(f"validation split holds {table.num_rows} rows, fewer than the {rows} asked for")
    return table.slice(0, rows)


def offline_scores(matrix: np.ndarray) -> np.ndarray:
    """
    WHAT: Scores `matrix` with the frozen native payment model and returns one raw score per row.

    WHY: This is the model the served ONNX file was exported from, so its scores are the reference the
    served scores must equal.
    """
    booster = xgboost.Booster(model_file=str(FROZEN_MODEL_PATH))
    scores = booster.predict(xgboost.DMatrix(matrix))
    return np.asarray(scores, dtype=np.float64).reshape(-1)


async def live_scores(matrix: np.ndarray, settings: PaymentServingSettings) -> list[float]:
    """
    WHAT: Scores each row of `matrix` through the live scorer, one payment per call, and returns the scores.

    WHY: The decision path asks Triton for one payment at a time under the configured deadline and
    in-flight cap, so the check sends the rows the same way rather than in one batch the live path never
    sends. A-074 (f) keeps one client per process and reuses its connection, so the connection is
    established by one warm-up call before the compared rows are scored: the first call to a new
    connection pays for opening it, which the deadline is not budgeted for and which cancels the call
    before it can finish. That call uses the scorer's own Triton call directly and its score is not part
    of the comparison; every compared row then goes through score() under decision_timeout_ms.

    Raises:
        RuntimeError: If a compared row takes longer than the deadline; the message names the row so a
            slow call is never reported as a score difference.
        RuntimeError: If the scorer ends with a call still counted in flight.
    """
    scorer = PaymentScorer(settings, True)
    await scorer._infer(matrix[0:1])
    scores: list[float] = []
    for index in range(matrix.shape[0]):
        try:
            scores.extend(await scorer.score(matrix[index : index + 1]))
        except asyncio.TimeoutError as error:
            raise RuntimeError(f"row {index} took longer than decision_timeout_ms") from error
    if scorer.in_flight != 0:
        raise RuntimeError(f"payment scorer left {scorer.in_flight} calls in flight")
    return scores


def run_parity(rows: int, triton_url: str) -> int:
    """
    WHAT: Compares the live Triton scores with the frozen native model's scores on `rows` validation rows.

    WHY: The two score columns must agree to within float32 storage, and every row must keep its decision.

    Returns:
        0 when the row count, the largest absolute difference and the action agreement all pass, else 1.
    """
    features, encodings = load_feature_order()
    table = load_rows(features, rows)
    matrix = build_matrix(table, features, encodings)

    thresholds = load_decision_thresholds()
    settings = replace(load_payment_serving_settings(), triton_http_url=triton_url)
    live = np.asarray(asyncio.run(live_scores(matrix, settings)), dtype=np.float64)
    offline = offline_scores(matrix)
    if live.shape[0] != matrix.shape[0] or offline.shape[0] != matrix.shape[0]:
        raise RuntimeError(f"scored {live.shape[0]} live and {offline.shape[0]} offline for {matrix.shape[0]} rows")

    max_abs_diff = float(np.max(np.abs(live - offline)))
    agreements = [
        _action_for(float(live_score), thresholds) == _action_for(float(offline_score), thresholds)
        for live_score, offline_score in zip(live, offline, strict=True)
    ]
    action_agreement = float(sum(agreements)) / float(len(agreements))
    print(f"rows={matrix.shape[0]} max_abs_diff={max_abs_diff:.12g} action_agreement={action_agreement:.12g}")

    if max_abs_diff > MAX_ABS_DIFF_LIMIT:
        print(f"FAIL max_abs_diff above {MAX_ABS_DIFF_LIMIT:.12g}", file=sys.stderr)
        return 1
    if action_agreement < REQUIRED_ACTION_AGREEMENT:
        print(f"FAIL action_agreement below {REQUIRED_ACTION_AGREEMENT:.12g}", file=sys.stderr)
        return 1
    return 0


async def decide_one(
    feature_values: Mapping[str, Any],
    payee_view: PayeeView,
    thresholds: DecisionThresholds,
    rules_config: RulesConfig,
    settings: PaymentServingSettings,
) -> Verdict:
    """
    WHAT: Answers one payment through decide_payment in models_with_fallback.

    WHY: The scorer is built inside the running loop, because its HTTP client binds to that loop.

    Raises:
        RuntimeError: If the scorer ends with a call still counted in flight.
    """
    scorer = PaymentScorer(settings, True)
    verdict = await decide_payment(
        feature_values, payee_view, SCORING_MODE, scorer, thresholds, rules_config
    )
    if scorer.in_flight != 0:
        raise RuntimeError(f"payment scorer left {scorer.in_flight} calls in flight")
    return verdict


def run_fallback(triton_url: str) -> int:
    """
    WHAT: Answers one validation payment with Triton unreachable and prints the path and fallback reason.

    WHY: With the model stopped, models_with_fallback must answer through the rules path and record
    either model_error or timeout, never a score it did not receive.

    Returns:
        0 when the answer came from the rules path with one of those two reasons, else 1.
    """
    features, _ = load_feature_order()
    row = load_rows(features, 1)
    payee_risk_value = row[PAYEE_RISK][0].as_py()
    raw_score = float("nan") if payee_risk_value is None else float(payee_risk_value)
    feature_values = {
        name: row[name][0].as_py() for name in features if name != PAYEE_RISK
    }
    payee_view = PayeeView(raw_score=raw_score, rules_fired=FALLBACK_RULES_FIRED, reason_code=None)

    thresholds = load_decision_thresholds()
    rules_config = load_serving_rules_config()
    settings = replace(load_payment_serving_settings(), triton_http_url=triton_url)
    verdict = asyncio.run(decide_one(feature_values, payee_view, thresholds, rules_config, settings))
    print(f"path={verdict.path} fallback_reason={verdict.fallback_reason}")

    if verdict.path != "rules" or verdict.fallback_reason not in FALLBACK_REASONS:
        print(f"FAIL expected path=rules with one of {FALLBACK_REASONS}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """
    WHAT: Parses the mode, the Triton address and the row count, prints the clock resolution, and runs one check.

    WHY: The two checks run as separate invocations, because Triton must be stopped in between and this
    script cannot stop containers from inside itself.
    """
    parser = argparse.ArgumentParser(description="Live-equals-offline check for the payment scorer.")
    parser.add_argument("--mode", choices=("parity", "fallback"), required=True)
    parser.add_argument("--triton-url", required=True, help="Triton HTTP address, for example triton:8000")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    arguments = parser.parse_args(argv)
    if arguments.rows < 1:
        parser.error("--rows must be at least 1")

    print(f"clock_resolution={clock_resolution()!r}")
    if arguments.mode == "parity":
        return run_parity(arguments.rows, arguments.triton_url)
    return run_fallback(arguments.triton_url)


if __name__ == "__main__":
    raise SystemExit(main())
