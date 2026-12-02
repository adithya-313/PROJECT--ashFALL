"""
WHAT: Unit tests for decisions/payment_scorer.py.

WHY: Every answer this module gives is one a bank may act on (allow, warn or hold), and every way the
model can fail has to become a named fallback instead of a guess. These tests pin the two A-074 cut-offs
on the raw score, the three scoring modes, the four fallback reasons, and the in-flight counter, and they
prove that Triton is not called when it must not be.

No test needs a Triton server: the stand-in scorers and clients below return or raise exactly what the
test asks for, so the production decision function is what is being tested.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import yaml
from aiohttp import ClientConnectionError
from tritonclient.utils import InferenceServerException

from decisions.payee_visibility import REASON_NO_PRIOR_DAY
from decisions.payment_encoding import load_payment_feature_order
from decisions.payment_scorer import (
    DEFAULT_FEATURE_ORDER_PATH,
    FALLBACK_ENCODING_ERROR,
    FALLBACK_MODEL_ERROR,
    FALLBACK_OVERLOAD,
    FALLBACK_TIMEOUT,
    DecisionThresholds,
    PayeeView,
    PaymentScorer,
    Verdict,
    decide_payment,
    load_decision_scoring_modes,
    load_decision_thresholds,
    load_payment_serving_settings,
)
from decisions.rules_config import load_serving_rules_config
from decisions.rules_fallback import FALLBACK_NO_PAYEE_VIEW, RULES_FALLBACK_ACTIVE

_FEATURE_ORDER = load_payment_feature_order(DEFAULT_FEATURE_ORDER_PATH)
_FEATURE_NAMES: tuple[str, ...] = tuple(_FEATURE_ORDER["features"])
_CATEGORICAL_ENCODINGS: dict[str, list[str]] = {
    name: list(values) for name, values in _FEATURE_ORDER["categorical_encodings"].items()
}
_THRESHOLDS: DecisionThresholds = load_decision_thresholds()
_RULES_CONFIG = load_serving_rules_config()
_SETTINGS = load_payment_serving_settings()

_PAYEE_TYPE = "payee_type"
_ACCOUNT_TYPE = "account_type"


def _feature_values(payee_type: str = "person") -> dict[str, Any]:
    """Returns one complete payment feature row: every frozen feature except payee_risk, which is the payee view's."""
    values: dict[str, Any] = {}
    for name in _FEATURE_NAMES:
        if name == "payee_risk":
            continue
        if name == _PAYEE_TYPE:
            values[name] = payee_type
        elif name == _ACCOUNT_TYPE:
            values[name] = "savings"
        else:
            values[name] = 0.0
    return values


def _visible_view(rules_fired: int) -> PayeeView:
    """Returns a payee the bank can see, with the given number of fired A-074 rules."""
    return PayeeView(raw_score=0.5, rules_fired=rules_fired, reason_code=None)


def _unknown_view() -> PayeeView:
    """Returns a payee with no prior account-day: no score, no rules, and the visibility reason recorded."""
    return PayeeView(raw_score=math.nan, rules_fired=None, reason_code=REASON_NO_PRIOR_DAY)


class _RecordingScorer:
    """
    WHAT: A stand-in scorer that returns exactly the scores it was given and keeps what it was asked.

    WHY: A test that needs an exact float score (a cut-off edge) cannot get one through Triton, whose
    output is float32; this scorer returns the test's own Python float unchanged and records how often
    it was called and the matrix it received.
    """

    def __init__(self, scores: list[float]) -> None:
        """WHAT: Stores the scores to return and starts with no calls recorded."""
        self.feature_names = _FEATURE_NAMES
        self.categorical_encodings = _CATEGORICAL_ENCODINGS
        self._scores = scores
        self.calls = 0
        self.matrices: list[np.ndarray] = []

    async def score(self, matrix: np.ndarray) -> list[float]:
        """WHAT: Records the matrix and returns the stored scores."""
        self.calls += 1
        self.matrices.append(matrix)
        return self._scores


class _Probabilities:
    """WHAT: A stand-in for a Triton infer result that holds one [P(0), P(1)] row per score."""

    def __init__(self, scores: list[float]) -> None:
        """WHAT: Stores the raw probabilities to serve from as_numpy."""
        self._scores = scores

    def as_numpy(self, name: str) -> np.ndarray:
        """WHAT: Returns the two probability columns, refusing any other output name."""
        if name != "probabilities":
            raise AssertionError(f"the test client only serves 'probabilities', not {name!r}")
        return np.asarray([[1.0 - score, score] for score in self._scores], dtype=np.float32)


class _RaisingClient:
    """WHAT: A stand-in Triton client that raises one chosen error on every call and counts the calls."""

    def __init__(self, error: BaseException) -> None:
        """WHAT: Stores the error to raise."""
        self._error = error
        self.calls = 0

    async def infer(self, model_name: str, inputs: list[Any], outputs: list[Any]) -> _Probabilities:
        """WHAT: Counts the call and raises the stored error."""
        self.calls += 1
        raise self._error


class _FixedClient:
    """WHAT: A stand-in Triton client that answers every call with one fixed raw probability."""

    def __init__(self, score: float) -> None:
        """WHAT: Stores the raw probability to answer with."""
        self._score = score
        self.calls = 0

    async def infer(self, model_name: str, inputs: list[Any], outputs: list[Any]) -> _Probabilities:
        """WHAT: Counts the call and answers with the stored probability."""
        self.calls += 1
        return _Probabilities([self._score])


class _SlowClient:
    """WHAT: A stand-in Triton client whose call never answers in time."""

    async def infer(self, model_name: str, inputs: list[Any], outputs: list[Any]) -> _Probabilities:
        """WHAT: Waits far longer than any decision timeout, so the call is abandoned."""
        await asyncio.sleep(60)
        raise AssertionError("a call that was abandoned must not reach this line")


class _SlowButAnsweringClient:
    """WHAT: A stand-in Triton client that answers, but only after longer than the configured deadline."""

    async def infer(self, model_name: str, inputs: list[Any], outputs: list[Any]) -> _Probabilities:
        """WHAT: Waits three times the decision deadline, then answers with the raw probability 0.5."""
        await asyncio.sleep((_SETTINGS.decision_timeout_ms / 1000.0) * 3)
        return _Probabilities([0.5])


class _FirstCallGatedClient:
    """WHAT: A stand-in Triton client that holds only its first call open until the test releases it."""

    def __init__(self) -> None:
        """WHAT: Creates the two events that mark "the first call started" and "the first call may finish"."""
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def infer(self, model_name: str, inputs: list[Any], outputs: list[Any]) -> _Probabilities:
        """WHAT: Counts the call, holds the first one open, and answers every call with 0.5."""
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            await self.release.wait()
        return _Probabilities([0.5])


class _GatedClient:
    """WHAT: A stand-in Triton client that holds its call open until the test releases it."""

    def __init__(self) -> None:
        """WHAT: Creates the two events that mark "the call started" and "the call may finish"."""
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def infer(self, model_name: str, inputs: list[Any], outputs: list[Any]) -> _Probabilities:
        """WHAT: Counts the call, marks it started, and waits for the test to release it."""
        self.calls += 1
        self.started.set()
        await self.release.wait()
        return _Probabilities([0.5])


def test_thresholds_are_the_a074_cutoffs_on_the_raw_scale() -> None:
    """
    WHAT: The two cut-offs are A-074's raw-score numbers.

    WHY: A-074 fixes them by value; a changed number in config is a policy change and must fail here.
    """
    assert _THRESHOLDS.hold == 0.1304200652241741
    assert _THRESHOLDS.warn == 0.027447503581643107


def test_serving_settings_come_from_config() -> None:
    """
    WHAT: The Triton address, timeout and in-flight cap are read from config/serving_limits.yaml.

    WHY: These three numbers steer every model call; they must never be copied into code.
    """
    settings = load_payment_serving_settings()
    assert settings.triton_http_url == "localhost:8003"
    assert settings.decision_timeout_ms > 0
    assert settings.overload_max_in_flight >= 1


def test_every_bank_starts_unscored() -> None:
    """
    WHAT: All three configured banks are on "unscored".

    WHY: "unscored" is exactly today's answer, so the switch must not change any bank's behaviour by default.
    """
    assert load_decision_scoring_modes() == {
        "bank_0": "unscored",
        "bank_1": "unscored",
        "bank_2": "unscored",
    }


def test_an_unknown_scoring_mode_in_config_is_refused(tmp_path: Path) -> None:
    """
    WHAT: A per-bank mode outside the three allowed values raises while loading.

    WHY: A typo must stop the decision path at load, not silently fall through to a mode nobody chose.
    """
    config_path = tmp_path / "bank_api.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "bank_api": {
                    "banks": ["bank_0"],
                    "decision_scoring_mode": {"value": {"bank_0": "scoring_everything"}},
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="decision_scoring_mode\\['bank_0'\\] must be one of"):
        load_decision_scoring_modes(config_path)


@pytest.mark.anyio
async def test_unscored_mode_calls_nothing() -> None:
    """
    WHAT: "unscored" answers "unscored" and never calls the scorer or the encoder.

    WHY: This is every bank's behaviour today; turning the switch on must not change it by accident.
    """
    scorer = _RecordingScorer([0.99])
    verdict = await decide_payment(
        _feature_values(), _visible_view(rules_fired=0), "unscored", scorer, _THRESHOLDS, _RULES_CONFIG
    )
    assert verdict == Verdict(
        action="unscored", path="unscored", raw_score=None, fallback_reason=None, reason_codes=[]
    )
    assert scorer.calls == 0
    assert scorer.matrices == []


@pytest.mark.anyio
async def test_a_score_exactly_on_the_hold_cutoff_is_held() -> None:
    """
    WHAT: A raw score equal to the hold cut-off is held.

    WHY: evaluation/payment_test_score.py holds at `scores >= threshold`, so the edge belongs to hold.
    """
    scorer = _RecordingScorer([_THRESHOLDS.hold])
    verdict = await decide_payment(
        _feature_values(), _visible_view(rules_fired=0), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
    )
    assert verdict.path == "model"
    assert verdict.action == "hold"
    assert verdict.raw_score == _THRESHOLDS.hold


@pytest.mark.anyio
async def test_a_score_just_below_the_hold_cutoff_is_warned() -> None:
    """
    WHAT: The next float below hold, which is still above warn, is warned rather than held.

    WHY: Proves the hold edge is a boundary and not a wide band.
    """
    just_below = math.nextafter(_THRESHOLDS.hold, 0.0)
    scorer = _RecordingScorer([just_below])
    verdict = await decide_payment(
        _feature_values(), _visible_view(rules_fired=0), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
    )
    assert verdict.action == "warn"
    assert verdict.raw_score == just_below


@pytest.mark.anyio
async def test_a_score_exactly_on_the_warn_cutoff_is_warned() -> None:
    """
    WHAT: A raw score equal to the warn cut-off is warned.

    WHY: The warn cut-off uses the same "at or above" comparison as hold, so its edge belongs to warn.
    """
    scorer = _RecordingScorer([_THRESHOLDS.warn])
    verdict = await decide_payment(
        _feature_values(), _visible_view(rules_fired=0), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
    )
    assert verdict.action == "warn"


@pytest.mark.anyio
async def test_a_score_just_below_the_warn_cutoff_is_allowed() -> None:
    """
    WHAT: The next float below warn is allowed.

    WHY: Proves the warn edge is a boundary, so a payment below both cut-offs is never warned.
    """
    scorer = _RecordingScorer([math.nextafter(_THRESHOLDS.warn, 0.0)])
    verdict = await decide_payment(
        _feature_values(), _visible_view(rules_fired=0), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
    )
    assert verdict.action == "allow"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("fired_count", "expected_action"),
    [(2, "hold"), (1, "warn"), (0, "allow")],
)
async def test_rules_only_maps_the_fired_rule_count(fired_count: int, expected_action: str) -> None:
    """
    WHAT: Two or more fired rules hold, one warns, none allows, and the model is never called.

    WHY: This is A-074's rules answer, which is also what every model fallback falls back to.
    """
    scorer = _RecordingScorer([0.99])
    verdict = await decide_payment(
        _feature_values(),
        _visible_view(rules_fired=fired_count),
        "rules_only",
        scorer,
        _THRESHOLDS,
        _RULES_CONFIG,
    )
    assert verdict.action == expected_action
    assert verdict.path == "rules"
    assert verdict.raw_score is None
    assert verdict.fallback_reason is None
    assert verdict.reason_codes == [RULES_FALLBACK_ACTIVE]
    assert scorer.calls == 0


@pytest.mark.anyio
async def test_rules_only_without_a_payee_view_allows_with_the_visibility_reason() -> None:
    """
    WHAT: An invisible payee is allowed with fallback_no_payee_view.

    WHY: A payee the bank cannot inspect must never be blocked on a guessed score.
    """
    scorer = _RecordingScorer([0.99])
    verdict = await decide_payment(
        _feature_values(), _unknown_view(), "rules_only", scorer, _THRESHOLDS, _RULES_CONFIG
    )
    assert verdict.action == "allow"
    assert verdict.path == "rules"
    assert verdict.fallback_reason is None
    assert verdict.reason_codes == [FALLBACK_NO_PAYEE_VIEW]
    assert scorer.calls == 0


@pytest.mark.anyio
async def test_an_unknown_category_falls_back_to_the_rules_as_an_encoding_error() -> None:
    """
    WHAT: A payee_type the model never saw becomes a rules answer with reason "encoding_error".

    WHY: The encoder refuses the category; the decision must still answer, and must say why the model did not.
    """
    scorer = _RecordingScorer([0.99])
    verdict = await decide_payment(
        _feature_values(payee_type="not_in_the_frozen_encoding"),
        _visible_view(rules_fired=1),
        "models_with_fallback",
        scorer,
        _THRESHOLDS,
        _RULES_CONFIG,
    )
    assert verdict.path == "rules"
    assert verdict.fallback_reason == FALLBACK_ENCODING_ERROR
    assert verdict.action == "warn"
    assert verdict.raw_score is None
    assert scorer.calls == 0


@pytest.mark.anyio
async def test_an_unknown_payee_reaches_the_encoder_as_nan_not_zero() -> None:
    """
    WHAT: A payee with no prior account-day puts NaN in the payee_risk column.

    WHY: A zero would tell the model the payee is risk-free; NaN tells it the value was never observed.
    """
    scorer = _RecordingScorer([0.01])
    verdict = await decide_payment(
        _feature_values(), _unknown_view(), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
    )
    assert verdict.path == "model"
    matrix = scorer.matrices[0]
    payee_risk_index = _FEATURE_NAMES.index("payee_risk")
    assert math.isnan(float(matrix[0, payee_risk_index]))


@pytest.mark.anyio
@pytest.mark.parametrize(
    "error",
    [
        InferenceServerException("model mule_payment_xgb is unavailable"),
        ClientConnectionError("connection refused"),
    ],
)
async def test_a_triton_or_network_error_falls_back_to_the_rules_as_a_model_error(
    error: BaseException,
) -> None:
    """
    WHAT: A Triton error and a dropped connection both become a rules answer with reason "model_error".

    WHY: The decision path must survive a dead or failing model server inside the same latency budget.
    """
    scorer = PaymentScorer(_SETTINGS, True)
    client = _RaisingClient(error)
    scorer._client = cast(Any, client)
    verdict = await decide_payment(
        _feature_values(), _visible_view(rules_fired=2), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
    )
    assert verdict.path == "rules"
    assert verdict.fallback_reason == FALLBACK_MODEL_ERROR
    assert verdict.action == "hold"
    assert verdict.raw_score is None
    assert client.calls == 1
    assert scorer.in_flight == 0


@pytest.mark.anyio
async def test_a_slow_call_falls_back_to_the_rules_as_a_timeout() -> None:
    """
    WHAT: A call longer than decision_timeout_ms becomes a rules answer with reason "timeout".

    WHY: A decision must answer inside its budget even when the model server is alive but slow.
    """
    scorer = PaymentScorer(_SETTINGS, True)
    scorer._client = cast(Any, _SlowClient())
    verdict = await decide_payment(
        _feature_values(), _visible_view(rules_fired=0), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
    )
    assert verdict.path == "rules"
    assert verdict.fallback_reason == FALLBACK_TIMEOUT
    assert verdict.action == "allow"
    assert scorer.in_flight == 0


@pytest.mark.anyio
async def test_without_latency_limits_a_slow_call_still_answers_from_the_model() -> None:
    """
    WHAT: With enforce_latency_limits=False, a call slower than decision_timeout_ms still answers from the model.

    WHY: A-076 (b): offline replay and fast runs must not let the host clock choose between the model and the
    rules, because that choice would make replay non-deterministic. So the deadline applies to the live API only.
    """
    scorer = PaymentScorer(_SETTINGS, False)
    scorer._client = cast(Any, _SlowButAnsweringClient())
    verdict = await decide_payment(
        _feature_values(), _visible_view(rules_fired=0), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
    )
    assert verdict.path == "model"
    assert verdict.fallback_reason is None
    assert verdict.raw_score is not None
    assert abs(verdict.raw_score - 0.5) < 1e-6
    assert scorer.in_flight == 0


@pytest.mark.anyio
async def test_without_latency_limits_a_triton_error_still_falls_back_to_the_rules() -> None:
    """
    WHAT: With enforce_latency_limits=False, a Triton error still answers from the rules with "model_error".

    WHY: Turning the deadline off must not turn error handling off. A-076 (b) says model errors still fall back
    to the rules and are counted on every path, so this stays the same with and without the latency limits.
    """
    scorer = PaymentScorer(_SETTINGS, False)
    client = _RaisingClient(InferenceServerException("model mule_payment_xgb is unavailable"))
    scorer._client = cast(Any, client)
    verdict = await decide_payment(
        _feature_values(), _visible_view(rules_fired=2), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
    )
    assert verdict.path == "rules"
    assert verdict.fallback_reason == FALLBACK_MODEL_ERROR
    assert verdict.action == "hold"
    assert verdict.raw_score is None
    assert client.calls == 1
    assert scorer.in_flight == 0


@pytest.mark.anyio
async def test_without_latency_limits_the_in_flight_cap_does_not_refuse_a_call() -> None:
    """
    WHAT: With enforce_latency_limits=False and a cap of one, a second decision runs while the first is open.

    WHY: A-076 (b) removes the overload cap off the live path too. The cap protects a live latency budget, and a
    replay that refused calls because of how many happened to be open would not be reproducible.
    """
    capped_settings = replace(_SETTINGS, overload_max_in_flight=1)
    scorer = PaymentScorer(capped_settings, False)
    client = _FirstCallGatedClient()
    scorer._client = cast(Any, client)

    first = asyncio.create_task(
        decide_payment(
            _feature_values(), _visible_view(rules_fired=1), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
        )
    )
    await client.started.wait()
    try:
        second_verdict = await decide_payment(
            _feature_values(), _visible_view(rules_fired=1), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
        )
    finally:
        client.release.set()
        first_verdict = await first
    assert second_verdict.path == "model"
    assert second_verdict.fallback_reason is None
    assert client.calls == 2
    assert first_verdict.path == "model"
    assert scorer.in_flight == 0


@pytest.mark.anyio
async def test_overload_at_the_cap_never_calls_triton() -> None:
    """
    WHAT: With one call already open and a cap of one, the next decision answers from the rules and Triton
    sees no second call.

    WHY: Refusing at the door is what keeps the open call inside its budget; queueing would not. The
    deadline is raised far above the configured one so that the clock cannot end the open call before the
    second decision looks at the counter; this test is about the cap, not the deadline.
    """
    capped_settings = replace(
        _SETTINGS,
        overload_max_in_flight=1,
        decision_timeout_ms=_SETTINGS.decision_timeout_ms * 1000,
    )
    scorer = PaymentScorer(capped_settings, True)
    client = _GatedClient()
    scorer._client = cast(Any, client)

    first = asyncio.create_task(
        decide_payment(
            _feature_values(), _visible_view(rules_fired=1), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
        )
    )
    await client.started.wait()
    try:
        verdict = await decide_payment(
            _feature_values(), _visible_view(rules_fired=1), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
        )
    finally:
        client.release.set()
        first_verdict = await first
    assert verdict.path == "rules"
    assert verdict.fallback_reason == FALLBACK_OVERLOAD
    assert verdict.action == "warn"
    assert client.calls == 1
    assert first_verdict.path == "model"
    assert scorer.in_flight == 0


@pytest.mark.anyio
async def test_a_model_answer_is_the_raw_probability_and_the_counter_returns_to_zero() -> None:
    """
    WHAT: A normal call answers from the model with the raw probability, and the in-flight counter ends at zero.

    WHY: The raw column is the score the A-074 cut-offs were derived on, and a counter left above zero would
    slowly make the scorer refuse every call.
    """
    scorer = PaymentScorer(_SETTINGS, True)
    scorer._client = cast(Any, _FixedClient(0.75))
    verdict = await decide_payment(
        _feature_values(), _visible_view(rules_fired=0), "models_with_fallback", scorer, _THRESHOLDS, _RULES_CONFIG
    )
    assert verdict.path == "model"
    assert verdict.raw_score is not None
    assert abs(verdict.raw_score - 0.75) < 1e-6
    assert verdict.action == "hold"
    assert verdict.fallback_reason is None
    assert scorer.in_flight == 0


@pytest.mark.anyio
async def test_an_unknown_scoring_mode_is_refused() -> None:
    """
    WHAT: A mode outside the three allowed values raises ValueError.

    WHY: The mode decides whether a bank's payments can be held; an unknown one must stop, not default.
    """
    scorer = _RecordingScorer([0.99])
    with pytest.raises(ValueError, match="scoring_mode must be one of"):
        await decide_payment(
            _feature_values(), _visible_view(rules_fired=0), "scoring_everything", scorer, _THRESHOLDS, _RULES_CONFIG
        )
