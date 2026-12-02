# File: api/v1/decision_scoring.py
# Purpose: Reads the per-bank decision switch and starts the one payment scorer the API uses for scored
#          decisions.
"""
WHAT:
    This module holds the per-bank `decision_scoring_mode` switch the API reads, and the start-up step
    that builds the payment scorer when at least one bank asks for the model. With every bank on
    "unscored" (the default) the step returns immediately, so the API still needs neither Triton nor
    the calibrator.

WHY:
    A-076 puts the frozen payment model in the live decision path behind a per-bank switch. A process
    that will score payments must prove its inputs before it serves anybody: the shipped calibrator
    (checked by sha256), the Triton address, and one warm connection. If any of those is wrong the API
    refuses to start instead of answering decisions with a path it cannot honour. When nothing is
    switched on, none of that work happens and today's answer is unchanged.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import fastapi
from redis.exceptions import RedisError

from api.v1.models import POLICY, DecisionRequest
from core.config import config
from core.decision_spans import MODEL_SCORING, PAYEE_RISK_READ, stage
from core.logging import get_logger
from decisions.payee_visibility import REASON_BANK_UNKNOWN, REASON_OTHER_BANK
from decisions.payment_calibration import PaymentCalibrator, load_payment_calibrator
from decisions.payment_scorer import (
    DecisionThresholds,
    PayeeView,
    PaymentScorer,
    Verdict,
    decide_payment,
    load_decision_scoring_modes,
    load_decision_thresholds,
    load_payment_serving_settings,
    rules_verdict,
)
from decisions.rules_config import RulesConfig, load_serving_rules_config
from features.account_keys import extract_run_id
from features.feature_log import FeatureLogRow, canonical_feature_names
from features.payee_risk_store import read_payee_risk

logger = get_logger(__name__)

#: The fallback reasons the API itself records when it cannot ask the model path (A-076 (g), and the feature
#: step's own error status). The scorer's own reasons (timeout, overload, model_error, encoding_error) are
#: defined next to it in decisions/payment_scorer.py.
PAYEE_RISK_ERROR = "payee_risk_error"
FEATURE_ERROR = "feature_error"
#: A row with no ingestion watermark holds no computed features, so the model has nothing to read (A-076 (h)).
#: It keeps its own value, counted apart from the error rows that also answer through the rules.
FEATURE_NO_WATERMARK = "no_watermark"

#: The per-bank switch, read once when the module loads (the same pattern as POLICY in api/v1/models.py).
#: config/bank_api.yaml is baked into the image and a decision must never pay for a config file read on
#: its latency budget; changing a bank's mode therefore takes an API restart, like every other setting.
DECISION_SCORING_MODES: dict[str, str] = load_decision_scoring_modes()

#: The A-074 cut-offs on the raw score, read once when the module loads; the model path compares one score
#: against them on every decision, so they must never be re-read per request.
DECISION_THRESHOLDS: DecisionThresholds = load_decision_thresholds()

#: The frozen tuned rules the rules path counts, read once when the module loads: loading them parses two YAML
#: files and proves every threshold is tuned, which is start-up work, not per-decision work.
DECISION_RULES_CONFIG: RulesConfig = load_serving_rules_config()


class PayeeStoreUnavailableError(RuntimeError):
    """
    WHAT: Raised when a scored decision has no Redis client to read the payee's day-close view from.

    WHY: A-075 (b) keeps the payee's score in Redis and A-076 (g) turns a Redis error on that one GET into the
    rules fallback. A process with no client at all is the same situation: the payee cannot be seen, so the
    decision must answer from the rules and record why, rather than fail the bank's request.
    """


async def start_payment_scoring(app: fastapi.FastAPI) -> None:
    """
    WHAT: Starts the payment scorer for this process when at least one bank runs models_with_fallback.

    WHY: The scorer owns the process's one Triton HTTP client, so it must be built inside the running
    event loop and stored once on app.state. Building it also proves the model's inputs at start-up:
    the calibrator file matches the shipped sha256, TRITON_HTTP_URL is set, and the first (slow) call is
    paid here rather than on a customer's decision (A-076 (d)).

    Args:
        app: The FastAPI application; the scorer and calibrator are stored on app.state for the routes.

    Key steps:
        1. Collect the banks that run models_with_fallback; with none, log and return without touching
           Triton, the calibrator or the model files.
        2. Refuse to start when TRITON_HTTP_URL is not set, naming every affected bank.
        3. Load the shipped calibrator and refuse to start when it is missing or its sha256 differs,
           naming every affected bank and the reason.
        4. Build one PaymentScorer with the latency limits enforced (the live API path) and make one
           warm-up call without the deadline.
        5. Store the scorer and calibrator on app.state; the lifespan closes the client on shutdown.

    Raises:
        RuntimeError: If a bank runs models_with_fallback and TRITON_HTTP_URL is not set.
        FileNotFoundError: If the calibrator file the config names does not exist.
        ValueError: If the calibrator's sha256 does not match the config, or the calibrator file is not a
            valid calibrator.
        tritonclient.utils.InferenceServerException: If the warm-up call is answered with an error.
        aiohttp.ClientConnectionError: If Triton cannot be reached for the warm-up call.
    """
    model_banks = sorted(bank for bank, mode in DECISION_SCORING_MODES.items() if mode == "models_with_fallback")
    if not model_banks:
        logger.info("No bank runs models_with_fallback; the payment scorer is not started")
        return

    triton_http_url = config.triton_http_url
    if triton_http_url is None:
        for bank in model_banks:
            logger.error("TRITON_HTTP_URL is not set; the API cannot score payments for this bank", bank=bank)
        raise RuntimeError(
            "TRITON_HTTP_URL must be set when a bank runs models_with_fallback: " + ", ".join(model_banks)
        )

    settings = load_payment_serving_settings()
    calibrator: PaymentCalibrator
    try:
        calibrator = load_payment_calibrator(Path(settings.calibrator_path), settings.calibrator_sha256)
    except (FileNotFoundError, ValueError) as error:
        # The model and its calibrator are one shipped artifact (A-076 (f)); without it the API could only
        # report a calibrated score it never computed, so start-up must stop here.
        for bank in model_banks:
            logger.error("Payment calibrator unavailable; the API will not start", bank=bank, reason=str(error))
        raise

    scorer = PaymentScorer(
        replace(settings, triton_http_url=triton_http_url),
        enforce_latency_limits=True,
    )
    # A-076 (d): the first Triton HTTP call measured 97.854 ms on a new connection, so the API pays it once
    # here. A warm-up that fails is left to abort start-up: a model path that cannot reach Triton must not
    # pretend to serve decisions.
    await scorer.warm_up()

    app.state.payment_scorer = scorer
    app.state.payment_calibrator = calibrator
    logger.info("Payment scorer started", banks=model_banks, triton_http_url=triton_http_url)


def payee_view_for_request(bank_id: str, request: DecisionRequest, redis_client: Any) -> PayeeView:
    """
    WHAT: Reads what this bank can see of the payment's receiving account at the decision minute.

    WHY: A-074 (d) and A-075 (b): the rules and the model both describe the payee, so the view comes from the
    day-close store, one Redis GET per decision (A-076 (g)). A payee at another bank, an unknown payee bank or a
    payment with no receiver_vpa is not visible and is reported with its named reason, never guessed as zero risk.

    Args:
        bank_id: The sending bank, whose store the payee must belong to.
        request: The validated decision request (payment id, receiver bank and VPA, event time).
        redis_client: The Redis client holding the day-close keys; None raises PayeeStoreUnavailableError.

    Returns:
        The payee view: raw score (NaN when there is no prior account-day), fired-rule count, and the reason the
        payee is not visible (None when it is).

    Raises:
        PayeeStoreUnavailableError: If redis_client is None.
        redis.exceptions.RedisError: If the GET itself fails (the caller turns that into the rules fallback).
    """
    if request.receiver_bank_id not in POLICY.bank_modes:
        return PayeeView(raw_score=math.nan, rules_fired=None, reason_code=REASON_BANK_UNKNOWN)
    if request.receiver_bank_id != bank_id:
        return PayeeView(raw_score=math.nan, rules_fired=None, reason_code=REASON_OTHER_BANK)
    if request.receiver_vpa is None:
        # Same bank but no payee account named: the payee account is absent, which is the unknown-payee case.
        return PayeeView(raw_score=math.nan, rules_fired=None, reason_code=REASON_BANK_UNKNOWN)
    if redis_client is None:
        raise PayeeStoreUnavailableError("a scored decision needs a Redis client to read the payee's day-close view")
    raw_score, rules_fired, reason_code = read_payee_risk(
        redis_client,
        extract_run_id(request.payment_id),
        bank_id,
        request.receiver_vpa,
        request.event_time,
    )
    return PayeeView(raw_score=raw_score, rules_fired=rules_fired, reason_code=reason_code)


def feature_values_by_name(feature_row: FeatureLogRow) -> dict[str, Any]:
    """
    WHAT: Turns a stored feature row's values back into a name-to-value mapping for the model.

    WHY: FeatureLogRow keeps feature_values as a list in canonical order, because that is what feature_log stores, so
    the model's named columns have to be rebuilt by pairing the list with canonical_feature_names(). A list of the
    wrong length would silently pair values with the wrong features, so it is refused instead.

    Args:
        feature_row: The row compute_decision_features built for this payment.

    Returns:
        One value per canonical feature name, exactly as the row holds them.

    Raises:
        ValueError: If the row holds more or fewer values than there are canonical feature names.
    """
    names = canonical_feature_names()
    values = feature_row.feature_values
    if isinstance(values, dict):
        return dict(values)
    if len(values) != len(names):
        raise ValueError(
            f"feature row {feature_row.payment_id!r} holds {len(values)} values for {len(names)} canonical features"
        )
    return dict(zip(names, values, strict=True))


async def decide_for_transaction(
    *,
    bank_id: str,
    request: DecisionRequest,
    feature_row: FeatureLogRow | None,
    redis_client: Any,
    scorer: PaymentScorer | None,
) -> Verdict:
    """
    WHAT: Answers one payment under its bank's switch, before the decision transaction (A-076 (e)).

    WHY: Both transports (the HTTP route and the in-process client) must reach the same answer from the same
    read-only steps: the payee view, then the feature row's status, then decide_payment. Keeping that order in
    one function means a stored decision can never disagree with the answer the bank received.

    Args:
        bank_id: The sending bank.
        request: The validated decision request.
        feature_row: The feature row the transports built before the transaction, or None when feature logging is
            off; the model path needs it and refuses to answer without it.
        redis_client: The Redis client for the payee view.
        scorer: The payment scorer the model path calls; None when this process started without one.

    Returns:
        The verdict: "unscored" for an unscored bank, otherwise the model or rules answer with its reasons.

    Key steps:
        1. "unscored" answers immediately; nothing is read and nothing is called.
        2. Read the payee view; a Redis error or a missing client answers through the rules with
           payee_risk_error (A-076 (g)).
        3. Feature-row status takes priority: error -> feature_error, no_watermark -> no_watermark.
           A row that is both no_watermark and incomplete gets no_watermark (rule 3 wins).
        4. If first_payment_to_payee, payee_registry_match or payee_type is null in the feature row -> rules
           path with fallback_reason "incomplete_request" (A-076).
        5. A request missing only channel (feeds no feature) is still model-scored.
        6. decide_payment applies the bank's mode with the A-074 thresholds and the frozen rules.

    Raises:
        ValueError: If a models_with_fallback bank has no feature row or no scorer.
    """
    scoring_mode = DECISION_SCORING_MODES[bank_id]
    if scoring_mode == "unscored":
        return Verdict(action="unscored", path="unscored", raw_score=None, fallback_reason=None, reason_codes=[])

    try:
        with stage(PAYEE_RISK_READ):
            payee_view = payee_view_for_request(bank_id, request, redis_client)
    except (RedisError, PayeeStoreUnavailableError):
        # The payee cannot be seen, so no rule can be counted: the rules path answers allow with
        # fallback_no_payee_view and the reason recorded here, exactly as A-074 (d) requires.
        unseen_payee = PayeeView(raw_score=math.nan, rules_fired=None, reason_code=None)
        return rules_verdict(unseen_payee, DECISION_RULES_CONFIG, fallback_reason=PAYEE_RISK_ERROR)

    if scoring_mode == "models_with_fallback":
        if feature_row is None:
            raise ValueError(f"bank {bank_id!r} runs models_with_fallback but no feature row was built")
        # Priority 1: status error -> feature_error
        if feature_row.status == "error":
            return rules_verdict(payee_view, DECISION_RULES_CONFIG, fallback_reason=FEATURE_ERROR)
        # Priority 2: status no_watermark -> no_watermark (wins over incomplete_request)
        if feature_row.status == "no_watermark":
            return rules_verdict(payee_view, DECISION_RULES_CONFIG, fallback_reason=FEATURE_NO_WATERMARK)
        # Priority 3: a null trigger FEATURE -> incomplete_request (A-076). The cause does not matter: a field the
        # request did not carry, or a registry that could not answer.
        values = feature_values_by_name(feature_row)
        null_trigger_features = [
            name
            for name in ("first_payment_to_payee", "payee_registry_match", "payee_type")
            if values[name] is None
        ]
        if null_trigger_features:
            return rules_verdict(payee_view, DECISION_RULES_CONFIG, fallback_reason="incomplete_request")

    feature_values = feature_values_by_name(feature_row) if feature_row is not None else {}
    # Only a model bank has a scoring stage; a rules_only answer is not model scoring.
    scoring_stage = stage(MODEL_SCORING) if scoring_mode == "models_with_fallback" else nullcontext()
    with scoring_stage:
        return await decide_payment(
            feature_values,
            payee_view,
            scoring_mode,
            scorer,
            DECISION_THRESHOLDS,
            DECISION_RULES_CONFIG,
        )
