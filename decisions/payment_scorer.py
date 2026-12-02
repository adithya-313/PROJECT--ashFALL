# File: decisions/payment_scorer.py
# Purpose: Scores one payment with the frozen payment model served by Triton, under a timeout,
#          an in-flight cap and the A-074 rules fallback.
"""
WHAT:
    Answers the question "should this payment be allowed, warned or held?" in three ways.
    - unscored: answer "unscored" and call nothing (the behaviour every bank has today).
    - rules_only: answer from the count of A-074 rules that fired on the payee's last account-day.
    - models_with_fallback: ask the frozen payment model `mule_payment_xgb`, served by Triton, for
      the payment's raw score, and turn it into hold / warn / allow with the A-074 thresholds. If the
      model cannot answer (too many calls in flight, too slow, a Triton or network error, or a
      category the model was never trained on), answer through the rules path instead and record why.

WHY:
    Level 19 puts the payment model in the live decision path. A decision path must always answer
    inside its latency budget and must never invent a score it did not receive, so every way the model
    can fail is turned into a named fallback reason plus a rules answer, and the raw score is None
    whenever the model did not produce one. The per-bank switch exists because the model and the rules
    are enabled bank by bank: every bank starts on "unscored", which is exactly today's behaviour.

TERM: raw score: the model's own probability of the positive class, before any calibration.
TERM: payee view: what the bank can see of the receiving account at the payment's decision minute,
      read from the day-close store: the payee's raw account-model score (NaN when there is no prior
      account-day), how many A-074 rules fired on that account-day, and why the payee was not visible.
TERM: in-flight: one request this process has sent to Triton and not yet received an answer for.

How to read this file
    The three loaders read the numbers from config (never from code). PaymentScorer owns the one
    Triton HTTP client, the in-flight counter and the timeout. decide_payment is the single entry
    point that turns a mode, a payee view and a score (or a named failure) into a Verdict.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import tritonclient.http.aio as triton_http_aio
import yaml
from aiohttp import ClientConnectionError

from decisions.payment_encoding import build_matrix, load_payment_feature_order
from decisions.rules_config import RulesConfig
from decisions.rules_fallback import FALLBACK_NO_PAYEE_VIEW, RULES_FALLBACK_ACTIVE, rules_action

__all__ = [
    "ALLOWED_SCORING_MODES",
    "DecisionAction",
    "DecisionPath",
    "DecisionThresholds",
    "FALLBACK_ENCODING_ERROR",
    "FALLBACK_MODEL_ERROR",
    "FALLBACK_OVERLOAD",
    "FALLBACK_TIMEOUT",
    "PayeeView",
    "PaymentScorer",
    "PaymentServingSettings",
    "ScorerOverloadedError",
    "Verdict",
    "decide_payment",
    "load_decision_scoring_modes",
    "load_decision_thresholds",
    "load_payment_serving_settings",
    "rules_verdict",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURE_ORDER_PATH = REPO_ROOT / "config" / "mule_payment_feature_order.yaml"
DEFAULT_THRESHOLDS_PATH = REPO_ROOT / "config" / "decision_thresholds.yaml"
DEFAULT_SERVING_LIMITS_PATH = REPO_ROOT / "config" / "serving_limits.yaml"
DEFAULT_BANK_API_CONFIG_PATH = REPO_ROOT / "config" / "bank_api.yaml"

#: The served payment model. The name must match its folder in serving/model_repository.
MODEL_NAME = "mule_payment_xgb"
#: The ONNX input and output names declared in that model's config.pbtxt.
INPUT_NAME = "input"
OUTPUT_NAME = "probabilities"
INPUT_DTYPE = "FP32"
#: The payee feature the model reads from the payee view, never from the caller's feature values.
PAYEE_RISK = "payee_risk"
#: decision_thresholds.yaml must be on the raw score: calibrated thresholds would be a different rule.
RAW_SCORE_SCALE = "raw"

ALLOWED_SCORING_MODES: tuple[str, ...] = ("unscored", "rules_only", "models_with_fallback")

#: The four answers a decision can carry, and the three paths that can answer one. They are Literal types so the
#: response model can accept a Verdict's action and path without a cast, and so a typo cannot reach a stored row.
DecisionAction = Literal["unscored", "allow", "warn", "hold"]
DecisionPath = Literal["unscored", "model", "rules"]

#: The fallback reasons a Verdict can record when the model did not answer.
FALLBACK_OVERLOAD = "overload"
FALLBACK_TIMEOUT = "timeout"
FALLBACK_MODEL_ERROR = "model_error"
FALLBACK_ENCODING_ERROR = "encoding_error"


@dataclass(frozen=True)
class DecisionThresholds:
    """
    WHAT: The two A-074 cut-offs on the raw payment score.

    Fields:
        hold: A payment scoring at or above this is held.
        warn: A payment scoring at or above this (and below hold) is warned; below both it is allowed.
    """

    hold: float
    warn: float


@dataclass(frozen=True)
class PaymentServingSettings:
    """
    WHAT: The serving numbers the payment scorer obeys, all read from config/serving_limits.yaml.

    Fields:
        triton_http_url: The Triton HTTP endpoint, host and port (for example "localhost:8003").
        decision_timeout_ms: Longest one model call may take before it is abandoned.
        overload_max_in_flight: Most calls this process may have open at Triton at once.
        calibrator_path: The shipped payment calibrator file (A-060), normally
            models/mule_payment/payment_isotonic.json.
        calibrator_sha256: The sha256 that file must have; any other file belongs to another model.
    """

    triton_http_url: str
    decision_timeout_ms: float
    overload_max_in_flight: int
    calibrator_path: str
    calibrator_sha256: str


@dataclass(frozen=True)
class PayeeView:
    """
    WHAT: What the bank can see of the receiving account at this payment's decision minute.

    Fields:
        raw_score: The payee's raw account-model score from its last account-day, or NaN when no
            account-day exists strictly before the decision minute. Never zero when unknown.
        rules_fired: How many A-074 rules fired on that account-day, or None when no account-day
            exists (so no rules could run).
        reason_code: Why the payee is not visible (unknown bank, other bank, no prior account-day),
            or None when the payee is visible.
    """

    raw_score: float
    rules_fired: int | None
    reason_code: str | None


@dataclass(frozen=True)
class Verdict:
    """
    WHAT: One payment's answer.

    Fields:
        action: "unscored", "allow", "warn" or "hold".
        path: Which path answered: "unscored", "model" or "rules".
        raw_score: The model's raw score, or None when the model did not answer.
        fallback_reason: Why the model path fell back ("overload", "timeout", "model_error",
            "encoding_error"), or None when it did not fall back.
        reason_codes: The named reasons for this answer (for example the rules-fallback constants).
    """

    action: DecisionAction
    path: DecisionPath
    raw_score: float | None
    fallback_reason: str | None
    reason_codes: list[str]


class ScorerOverloadedError(RuntimeError):
    """
    WHAT: Raised instead of calling Triton when this process already has overload_max_in_flight
    requests open.

    WHY: A request that waits in a queue makes the whole path slower than the latency budget allows;
    refusing the call at the door keeps every other decision inside its budget.
    """


def _load_yaml_mapping(config_path: Path) -> dict[str, Any]:
    """
    WHAT: Reads a YAML file that must hold a mapping.

    Raises:
        ValueError: If the file does not parse to a mapping.
    """
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{config_path} is not a mapping")
    return payload


def _entry_value(block: Mapping[str, Any], key: str, config_path: Path) -> Any:
    """
    WHAT: Returns the "value" of one labelled config entry such as `hold: {value: 0.13, ...}`.

    Raises:
        ValueError: If the entry is missing or holds no "value".
    """
    entry = block.get(key)
    if not isinstance(entry, dict) or "value" not in entry:
        raise ValueError(f"{config_path} holds no {key!r} entry with a 'value'")
    return entry["value"]


def _finite_number(value: Any, name: str, config_path: Path) -> float:
    """
    WHAT: Turns a config value into a finite float, refusing anything else by name.

    Raises:
        ValueError: If the value is not a number (booleans included) or is not finite.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{config_path} {name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{config_path} {name} must be finite, got {value!r}")
    return number


def _is_sha256_hex(value: str) -> bool:
    """
    WHAT: Says whether a string looks like a lowercase sha256 hex digest.

    WHY: The calibrator is only trustworthy when it is compared against the exact digest the model card
    records, so a malformed digest in config must stop start-up instead of matching nothing quietly.
    """
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def load_decision_thresholds(config_path: Path = DEFAULT_THRESHOLDS_PATH) -> DecisionThresholds:
    """
    WHAT: Reads the A-074 hold and warn cut-offs from config/decision_thresholds.yaml.

    WHY: The two cut-offs are policy numbers on the raw v2 score (A-074). Reading them from config
    keeps them out of code, and refusing any scale other than "raw" stops calibrated thresholds from
    being applied to a raw score.

    Args:
        config_path: Path of the thresholds file.

    Returns:
        The hold and warn cut-offs.

    Raises:
        ValueError: If the file is not a mapping, its score_scale is not "raw", a cut-off is missing or
            not a finite number, or warn is not below hold.
    """
    payload = _load_yaml_mapping(config_path)
    score_scale = payload.get("score_scale")
    if score_scale != RAW_SCORE_SCALE:
        raise ValueError(f"{config_path} score_scale must be {RAW_SCORE_SCALE!r}, got {score_scale!r}")
    hold = _finite_number(_entry_value(payload, "hold", config_path), "hold.value", config_path)
    warn = _finite_number(_entry_value(payload, "warn", config_path), "warn.value", config_path)
    if not hold > warn:
        raise ValueError(f"{config_path} hold ({hold}) must be above warn ({warn})")
    return DecisionThresholds(hold=hold, warn=warn)


def load_payment_serving_settings(
    config_path: Path = DEFAULT_SERVING_LIMITS_PATH,
) -> PaymentServingSettings:
    """
    WHAT: Reads the payment scorer's Triton address, timeout, in-flight cap and calibrator identity from
    config/serving_limits.yaml.

    WHY: The timeout and the in-flight cap are derived from measured latency, the address comes from the
    docker-compose port mapping, and the calibrator's path and sha256 are the shipped model artifact
    (A-076 (f)); code must read all of them rather than grow its own copies.

    Args:
        config_path: Path of the serving limits file.

    Returns:
        The serving settings, including the calibrator file and the sha256 it must have.

    Raises:
        ValueError: If the file is not a mapping, a key is missing, the address or the calibrator path
            is empty, the calibrator sha256 is not 64 lowercase hex digits, the timeout is not
            positive, or the cap is not a positive integer.
    """
    payload = _load_yaml_mapping(config_path)
    url = _entry_value(payload, "payment_scorer_triton_http_url", config_path)
    if not isinstance(url, str) or not url.strip():
        raise ValueError(f"{config_path} payment_scorer_triton_http_url must be a non-empty string, got {url!r}")
    timeout_ms = _finite_number(
        _entry_value(payload, "decision_timeout_ms", config_path), "decision_timeout_ms", config_path
    )
    if not timeout_ms > 0:
        raise ValueError(f"{config_path} decision_timeout_ms must be positive, got {timeout_ms}")
    overload = _entry_value(payload, "overload_max_in_flight", config_path)
    if isinstance(overload, bool) or not isinstance(overload, int) or overload < 1:
        raise ValueError(
            f"{config_path} overload_max_in_flight must be a positive integer, got {overload!r}"
        )
    calibrator_path = _entry_value(payload, "payment_calibrator_path", config_path)
    if not isinstance(calibrator_path, str) or not calibrator_path.strip():
        raise ValueError(
            f"{config_path} payment_calibrator_path must be a non-empty string, got {calibrator_path!r}"
        )
    calibrator_sha256 = _entry_value(payload, "payment_calibrator_sha256", config_path)
    if not isinstance(calibrator_sha256, str) or not _is_sha256_hex(calibrator_sha256):
        raise ValueError(
            f"{config_path} payment_calibrator_sha256 must be 64 lowercase hex digits, got {calibrator_sha256!r}"
        )
    return PaymentServingSettings(
        triton_http_url=url,
        decision_timeout_ms=timeout_ms,
        overload_max_in_flight=overload,
        calibrator_path=calibrator_path,
        calibrator_sha256=calibrator_sha256,
    )


def load_decision_scoring_modes(
    config_path: Path = DEFAULT_BANK_API_CONFIG_PATH,
) -> dict[str, str]:
    """
    WHAT: Reads the per-bank decision_scoring_mode switch from config/bank_api.yaml.

    WHY: The payment model and the rules are switched on bank by bank. Every bank must be listed with
    one of the three allowed modes, so no bank is left on an implicit default and a typo cannot turn
    scoring on silently.

    Args:
        config_path: Path of the bank API config file.

    Returns:
        One mode per configured bank.

    Raises:
        ValueError: If the file is not a mapping, has no bank list, has no decision_scoring_mode
            mapping, does not list exactly the configured banks, or names a mode outside
            ALLOWED_SCORING_MODES.
    """
    payload = _load_yaml_mapping(config_path)
    block = payload.get("bank_api")
    if not isinstance(block, dict):
        raise ValueError(f"{config_path} holds no 'bank_api' block")
    banks = block.get("banks")
    if not isinstance(banks, list) or not banks or not all(isinstance(bank, str) and bank for bank in banks):
        raise ValueError(f"{config_path} bank_api.banks must be a non-empty list of bank ids")
    raw_modes = _entry_value(block, "decision_scoring_mode", config_path)
    if not isinstance(raw_modes, dict):
        raise ValueError(f"{config_path} decision_scoring_mode must be a mapping of bank id to mode")
    if set(raw_modes) != set(banks):
        raise ValueError(
            f"{config_path} decision_scoring_mode must list exactly the configured banks: "
            f"expected {sorted(banks)}, got {sorted(raw_modes)}"
        )
    modes: dict[str, str] = {}
    for bank_id, mode in raw_modes.items():
        if mode not in ALLOWED_SCORING_MODES:
            raise ValueError(
                f"{config_path} decision_scoring_mode[{bank_id!r}] must be one of "
                f"{ALLOWED_SCORING_MODES}, got {mode!r}"
            )
        modes[bank_id] = mode
    return modes


class PaymentScorer:
    """
    WHAT: Scores payment rows with the frozen `mule_payment_xgb` model served by Triton over HTTP.

    WHY: A-074 (f) fixes one Triton HTTP client per process, reused across calls, with binary tensor
    data, the model's frozen feature order and its own serving limits. The feature order is loaded and
    its sha256 proved once here, so no call can score a matrix built in a different column order.

    Limits:
        The scorer answers for one process only; the in-flight counter is not shared between workers.
        It must be constructed inside a running event loop, because the aiohttp connector inside the
        Triton client binds to the loop that creates it.
    """

    def __init__(self, settings: PaymentServingSettings, enforce_latency_limits: bool) -> None:
        """
        WHAT: Loads the frozen feature order, checks its sha256, and creates the one Triton HTTP client.

        Args:
            settings: The Triton address, timeout and in-flight cap from config/serving_limits.yaml.
            enforce_latency_limits: True on the live API path (timeout + in-flight cap); False on the
                in-process/replay path (no deadline, no cap). Model errors still surface either way.

        Raises:
            ValueError: If the frozen feature order is malformed or its sha256 does not match its
                feature list.
        """
        order = load_payment_feature_order(DEFAULT_FEATURE_ORDER_PATH)
        features = order["features"]
        encodings = order["categorical_encodings"]
        if not isinstance(features, list) or not isinstance(encodings, dict):
            raise ValueError(f"{DEFAULT_FEATURE_ORDER_PATH} holds malformed feature order data")
        self.feature_names: tuple[str, ...] = tuple(features)
        self.categorical_encodings: dict[str, list[str]] = {
            name: list(values) for name, values in encodings.items()
        }
        self._timeout_seconds = settings.decision_timeout_ms / 1000.0
        self._overload_max_in_flight = settings.overload_max_in_flight
        self._enforce_latency_limits = enforce_latency_limits
        self._in_flight = 0
        self._client = triton_http_aio.InferenceServerClient(url=settings.triton_http_url)

    @property
    def in_flight(self) -> int:
        """WHAT: How many calls this scorer currently has open at Triton; zero when it is idle."""
        return self._in_flight

    @property
    def enforces_latency_limits(self) -> bool:
        """
        WHAT: Whether this scorer applies the live deadline and in-flight cap.

        WHY: A-076 (b) splits the two paths, and the in-process client must be able to refuse a scorer built
        for live serving: a deadline there would make an offline answer depend on timing.
        """
        return self._enforce_latency_limits

    async def score(self, matrix: np.ndarray) -> list[float]:
        """
        WHAT: Sends one batch of payment rows to Triton and returns the raw probability column.

        WHY: The call is capped at overload_max_in_flight open requests and at decision_timeout_ms, so
        one slow or overloaded model cannot stretch a decision past its latency budget. The counter is
        lowered in a finally block, so it returns to zero even when the call fails or times out.

        Args:
            matrix: One row of the frozen features per payment, float32.

        Returns:
            One raw probability (column 1 of the model's `probabilities` output) per row, in order.

        Raises:
            ScorerOverloadedError: If overload_max_in_flight calls are already open; Triton is not
                called at all in that case.
            asyncio.TimeoutError: If the call takes longer than decision_timeout_ms.
            tritonclient.utils.InferenceServerException: If Triton answers with an error.
            aiohttp.ClientConnectionError: If the server cannot be reached or the connection drops.
            ValueError: If Triton returns a different number of scores than rows sent.
        """
        if self._enforce_latency_limits and self._in_flight >= self._overload_max_in_flight:
            raise ScorerOverloadedError(
                f"payment scorer already has {self._in_flight} of {self._overload_max_in_flight} "
                "requests in flight"
            )
        self._in_flight += 1
        try:
            if self._enforce_latency_limits:
                return await asyncio.wait_for(self._infer(matrix), timeout=self._timeout_seconds)
            return await self._infer(matrix)
        finally:
            self._in_flight -= 1

    async def warm_up(self) -> list[float]:
        """
        WHAT: Sends one model call with a synthetic row, so the first real decision finds a warm connection.

        WHY: A-076 (d) measured the first Triton HTTP call on a new connection at 97.854 ms, far above the
        14.638 ms deadline, so the API pays that one-time cost at start-up instead of on a customer's
        decision. The call is made without the deadline on purpose: it is the connection being warmed, and a
        deadline failure here would leave the process without a warm client.

        Returns:
            The model's one raw probability for the synthetic row; the value itself is never used.

        Raises:
            The same Triton and network errors as score(), uncaught: a client that cannot answer at
            start-up is a misconfiguration the API must not hide.
        """
        return await self._infer(self._warm_up_matrix())

    def _warm_up_matrix(self) -> np.ndarray:
        """
        WHAT: Builds one valid row in the frozen feature order for the warm-up call.

        WHY: Only the call matters, never its answer, so every numeric feature is 0.0 and every categorical
        feature takes its first frozen encoding. That keeps the row encodable without borrowing a real
        payment's data, and it is never stored or returned as a decision.

        Returns:
            A float32 matrix with one row and one column per frozen feature.
        """
        values: dict[str, Any] = {}
        for name in self.feature_names:
            encodings = self.categorical_encodings.get(name)
            values[name] = encodings[0] if encodings else 0.0
        table = pa.table({name: pa.array([value]) for name, value in values.items()})
        return build_matrix(table, self.feature_names, self.categorical_encodings)

    async def close(self) -> None:
        """
        WHAT: Closes the one Triton HTTP client this scorer created.

        WHY: The client keeps pooled connections open; a worker that is stopping must release them instead
        of leaving the sockets to the event loop's cleanup (lifespan shutdown).
        """
        await self._client.close()

    async def _infer(self, matrix: np.ndarray) -> list[float]:
        """
        WHAT: Builds the binary FP32 `input` tensor, calls the model and reads `probabilities`.

        WHY: The aio client sends binary tensor data, which is what the served ONNX model expects; the
        raw score is column 1 and is never calibrated here.

        Raises:
            ValueError: If Triton returns a different number of rows than were sent.
        """
        infer_input = triton_http_aio.InferInput(INPUT_NAME, matrix.shape, INPUT_DTYPE)
        infer_input.set_data_from_numpy(matrix, binary_data=True)
        outputs = [triton_http_aio.InferRequestedOutput(OUTPUT_NAME, binary_data=True)]
        result = await self._client.infer(MODEL_NAME, [infer_input], outputs=outputs)
        probabilities = result.as_numpy(OUTPUT_NAME)
        scores = [float(row[1]) for row in probabilities]
        if len(scores) != matrix.shape[0]:
            raise ValueError(
                f"Triton returned {len(scores)} scores for {matrix.shape[0]} rows from model {MODEL_NAME!r}"
            )
        return scores


def _payment_row_table(
    feature_values: Mapping[str, Any],
    payee_view: PayeeView,
    feature_names: Sequence[str],
) -> pa.Table:
    """
    WHAT: Builds the one-row table the encoder reads, with payee_risk taken from the payee view.

    WHY: The payee risk is the only feature the payment's own record cannot hold: it comes from the
    day-close store, and an unknown payee is NaN (never zero), so the model sees a missing value and
    not a risk-free one.

    Args:
        feature_values: The payment's own feature values, by model feature name.
        payee_view: The payee's view, whose raw score becomes the payee_risk value.
        feature_names: The frozen feature order.

    Returns:
        A one-row pyarrow table with one column per frozen feature.

    Raises:
        ValueError: If feature_values carries payee_risk itself, or a model feature is missing.
    """
    if PAYEE_RISK in feature_values:
        raise ValueError("feature_values must not carry payee_risk; the raw payee score comes from the payee view")
    row = dict(feature_values)
    row[PAYEE_RISK] = payee_view.raw_score
    missing = [name for name in feature_names if name not in row]
    if missing:
        raise ValueError(f"payment features absent from feature_values: {sorted(missing)}")
    return pa.table({name: pa.array([row[name]]) for name in feature_names})


def _action_for(raw_score: float, thresholds: DecisionThresholds) -> DecisionAction:
    """
    WHAT: Maps one raw payment score to "hold", "warn" or "allow".

    WHY: evaluation/payment_test_score.py holds a payment at a score greater than or equal to the
    threshold (`held_mask = scores >= threshold`, line 222), so a score exactly on a cut-off is held.
    The warn cut-off uses the same "at or above" comparison so both cut-offs mean the same thing.

    Args:
        raw_score: The model's raw probability for this payment.
        thresholds: The A-074 hold and warn cut-offs.

    Returns:
        "hold" at or above hold, else "warn" at or above warn, else "allow".
    """
    if raw_score >= thresholds.hold:
        return "hold"
    if raw_score >= thresholds.warn:
        return "warn"
    return "allow"


def rules_verdict(
    payee_view: PayeeView,
    rules_config: RulesConfig,
    fallback_reason: str | None,
) -> Verdict:
    """
    WHAT: Answers one payment from the payee view's fired-rule count.

    WHY: A-074 answers hold at two or more fired rules, warn at exactly one and allow at none. When the
    payee has no visible account-day the answer is allow with fallback_no_payee_view, because a payee
    that cannot be inspected must never be blocked on a guessed score.

    Args:
        payee_view: The payee's view; rules_fired is None when no account-day was visible.
        rules_config: The loaded serving rules configuration. The fired count is cross-checked against
            it, so a count that could not have come from these rules is refused rather than mapped.
        fallback_reason: The model-path failure that led here, or None when the rules path was asked
            for directly.

    Returns:
        The rules-path Verdict; its raw_score is None because the model produced no score.

    Raises:
        ValueError: If rules_fired is negative or larger than the number of configured rules.
    """
    if payee_view.rules_fired is None:
        return Verdict(
            action="allow",
            path="rules",
            raw_score=None,
            fallback_reason=fallback_reason,
            reason_codes=[FALLBACK_NO_PAYEE_VIEW],
        )
    fired = payee_view.rules_fired
    if fired < 0:
        raise ValueError(f"payee view records a negative fired-rule count: {fired}")
    if fired > len(rules_config.rules):
        raise ValueError(
            f"payee view records {fired} fired rules but the serving rules configuration holds only "
            f"{len(rules_config.rules)} rules"
        )
    return Verdict(
        action=rules_action(fired),
        path="rules",
        raw_score=None,
        fallback_reason=fallback_reason,
        reason_codes=[RULES_FALLBACK_ACTIVE],
    )


async def decide_payment(
    feature_values: Mapping[str, Any],
    payee_view: PayeeView,
    scoring_mode: str,
    scorer: PaymentScorer | None,
    thresholds: DecisionThresholds,
    rules_config: RulesConfig,
) -> Verdict:
    """
    WHAT: Answers one payment under the bank's configured scoring mode.

    WHY: One entry point keeps the three modes and the four fallback reasons in one readable place, so
    a decision can never answer "allow" with no reason when the model failed.

    Args:
        feature_values: The payment's own feature values, by frozen model feature name.
        payee_view: The payee's view at the decision minute.
        scoring_mode: "unscored", "rules_only" or "models_with_fallback".
        scorer: The payment scorer the model path calls; None is allowed only when no mode asks for the
            model, because the rules and unscored paths never call Triton.
        thresholds: The A-074 cut-offs on the raw score.
        rules_config: The loaded serving rules configuration used by the rules path.

    Returns:
        The Verdict for this payment.

    Key steps:
        1. "unscored" answers immediately and calls nothing.
        2. "rules_only" answers from the payee view's fired-rule count.
        3. "models_with_fallback" encodes the payment, asks the model, and maps the raw score to an
           action; if encoding, overload, timeout or Triton fails, it answers through the rules path
           with that failure recorded as the fallback reason.

    Raises:
        ValueError: If scoring_mode is not one of ALLOWED_SCORING_MODES, payee_view is not a PayeeView,
            rules_config is not a RulesConfig, models_with_fallback is asked for with no scorer, a
            required payment feature is missing, or the scorer returns a number of scores other than one.
    """
    if not isinstance(payee_view, PayeeView):
        raise ValueError(f"payee_view must be a PayeeView, got {type(payee_view).__name__}")
    if not isinstance(rules_config, RulesConfig):
        raise ValueError(f"rules_config must be a RulesConfig, got {type(rules_config).__name__}")
    if scoring_mode not in ALLOWED_SCORING_MODES:
        raise ValueError(f"scoring_mode must be one of {ALLOWED_SCORING_MODES}, got {scoring_mode!r}")

    if scoring_mode == "unscored":
        return Verdict(action="unscored", path="unscored", raw_score=None, fallback_reason=None, reason_codes=[])
    if scoring_mode == "rules_only":
        return rules_verdict(payee_view, rules_config, fallback_reason=None)
    if scorer is None:
        raise ValueError("models_with_fallback needs a payment scorer; the rules and unscored paths do not")

    table = _payment_row_table(feature_values, payee_view, scorer.feature_names)
    try:
        matrix = build_matrix(table, scorer.feature_names, scorer.categorical_encodings)
    except ValueError:
        # build_matrix raises ValueError for exactly one reason: a category the model never saw.
        return rules_verdict(payee_view, rules_config, fallback_reason=FALLBACK_ENCODING_ERROR)

    try:
        scores = await scorer.score(matrix)
    except ScorerOverloadedError:
        return rules_verdict(payee_view, rules_config, fallback_reason=FALLBACK_OVERLOAD)
    except asyncio.TimeoutError:
        return rules_verdict(payee_view, rules_config, fallback_reason=FALLBACK_TIMEOUT)
    except (triton_http_aio.InferenceServerException, ClientConnectionError):
        return rules_verdict(payee_view, rules_config, fallback_reason=FALLBACK_MODEL_ERROR)

    if len(scores) != 1:
        raise ValueError(f"payment scorer returned {len(scores)} scores for one payment")
    raw_score = scores[0]
    return Verdict(
        action=_action_for(raw_score, thresholds),
        path="model",
        raw_score=raw_score,
        fallback_reason=None,
        reason_codes=[],
    )
