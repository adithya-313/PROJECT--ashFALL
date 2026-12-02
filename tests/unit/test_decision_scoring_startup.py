# File: tests/unit/test_decision_scoring_startup.py
# Purpose: Proves the API starts the payment scorer only when a bank asks for the model, and refuses to
#          start when that path is misconfigured. No Docker and no Triton.
"""
WHAT: Tests for api/v1/decision_scoring.py: the start-up step that builds the payment scorer.

WHY: Every bank starts on "unscored", so the default start-up must touch neither the calibrator nor
Triton. Once a bank runs models_with_fallback, a missing calibrator, a calibrator with the wrong sha256
and a missing TRITON_HTTP_URL must each stop the API instead of letting it serve decisions it cannot
score (A-076 (d), (f)).
"""

from dataclasses import replace
from pathlib import Path
from typing import Any

import fastapi
import pytest

from api.v1 import decision_scoring
from api.v1.decision_scoring import start_payment_scoring
from core.config import config
from decisions.payment_scorer import load_payment_serving_settings

pytestmark = pytest.mark.anyio

_SETTINGS = load_payment_serving_settings()


def _models_modes() -> dict[str, str]:
    """Returns the switch with bank_0 on the model path and every other configured bank left unscored."""
    return {
        bank_id: ("models_with_fallback" if bank_id == "bank_0" else "unscored")
        for bank_id in _configured_banks()
    }


def _configured_banks() -> list[str]:
    """Returns the bank ids config/bank_api.yaml lists, so a test's switch matches the configured banks."""
    return sorted(decision_scoring.DECISION_SCORING_MODES)


async def test_every_bank_unscored_starts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    WHAT: With every bank on "unscored" (today's config) start-up builds no scorer and loads no calibrator.

    WHY: The default must stay exactly today's behaviour: readable from config, no Triton address needed
    and no model file read.
    """
    assert set(decision_scoring.DECISION_SCORING_MODES.values()) == {"unscored"}

    def _must_not_be_called(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("start-up must not touch the model path while every bank is unscored")

    monkeypatch.setattr(decision_scoring, "PaymentScorer", _must_not_be_called)
    monkeypatch.setattr(decision_scoring, "load_payment_calibrator", _must_not_be_called)

    app = fastapi.FastAPI()
    await start_payment_scoring(app)

    assert not hasattr(app.state, "payment_scorer")
    assert not hasattr(app.state, "payment_calibrator")


async def test_models_bank_builds_one_scorer_and_makes_one_warm_up_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    WHAT: With bank_0 on models_with_fallback, start-up builds one scorer with the latency limits on, asks
    for one warm-up call, and stores the scorer and the calibrator on app.state.

    WHY: A-076 (d): the first Triton call is slow, so it is paid once at start-up; the scorer is built once
    per process so every decision reuses the same client and in-flight counter.
    """
    created: list[dict[str, Any]] = []
    calibrator_sentinel = object()

    class FakeScorer:
        """Records how start-up built and warmed the scorer, without a Triton client."""

        def __init__(self, settings: Any, enforce_latency_limits: bool) -> None:
            created.append({"settings": settings, "enforce_latency_limits": enforce_latency_limits})
            self.warm_up_calls = 0

        async def warm_up(self) -> list[float]:
            self.warm_up_calls += 1
            return [0.0]

    monkeypatch.setattr(decision_scoring, "DECISION_SCORING_MODES", _models_modes())
    monkeypatch.setattr(config, "triton_http_url", "triton:8000")
    monkeypatch.setattr(decision_scoring, "PaymentScorer", FakeScorer)
    monkeypatch.setattr(
        decision_scoring,
        "load_payment_calibrator",
        lambda path, expected_sha256: calibrator_sentinel,
    )

    app = fastapi.FastAPI()
    await start_payment_scoring(app)

    assert len(created) == 1
    assert created[0]["enforce_latency_limits"] is True
    assert created[0]["settings"].triton_http_url == "triton:8000"
    assert app.state.payment_scorer.warm_up_calls == 1
    assert app.state.payment_calibrator is calibrator_sentinel


async def test_models_bank_with_a_missing_calibrator_refuses_to_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    WHAT: A models bank whose configured calibrator file does not exist stops start-up with FileNotFoundError.

    WHY: Without the shipped calibrator the API can only report a calibrated score it never computed.
    """
    monkeypatch.setattr(decision_scoring, "DECISION_SCORING_MODES", _models_modes())
    monkeypatch.setattr(config, "triton_http_url", "triton:8000")
    missing_path = tmp_path / "payment_isotonic.json"
    monkeypatch.setattr(
        decision_scoring,
        "load_payment_serving_settings",
        lambda: replace(_SETTINGS, calibrator_path=str(missing_path)),
    )

    with pytest.raises(FileNotFoundError, match="payment calibrator not found"):
        await start_payment_scoring(fastapi.FastAPI())


async def test_models_bank_with_the_wrong_calibrator_sha256_refuses_to_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    WHAT: A models bank whose calibrator file has a different sha256 stops start-up with ValueError.

    WHY: A file with another sha256 belongs to another model, so serving it would report a probability the
    frozen model never produced.
    """
    monkeypatch.setattr(decision_scoring, "DECISION_SCORING_MODES", _models_modes())
    monkeypatch.setattr(config, "triton_http_url", "triton:8000")
    other_file = tmp_path / "payment_isotonic.json"
    other_file.write_text('{"application": "another model"}\n', encoding="utf-8")
    monkeypatch.setattr(
        decision_scoring,
        "load_payment_serving_settings",
        lambda: replace(_SETTINGS, calibrator_path=str(other_file)),
    )

    with pytest.raises(ValueError, match="sha256"):
        await start_payment_scoring(fastapi.FastAPI())


async def test_models_bank_without_a_triton_address_refuses_to_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    WHAT: A models bank with no TRITON_HTTP_URL stops start-up with RuntimeError.

    WHY: The model path cannot reach Triton without an address, and guessing one would hide a deployment
    mistake.
    """
    monkeypatch.setattr(decision_scoring, "DECISION_SCORING_MODES", _models_modes())
    monkeypatch.setattr(config, "triton_http_url", None)

    with pytest.raises(RuntimeError, match="TRITON_HTTP_URL"):
        await start_payment_scoring(fastapi.FastAPI())
