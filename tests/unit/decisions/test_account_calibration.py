# File: tests/unit/decisions/test_account_calibration.py
# Purpose: Unit tests for decisions/account_calibration.py against the real tracked account calibrator file.
"""
What these tests check
    1. The real committed calibrator file loads when its sha256 comes from the account model card.
    2. A wrong sha256 raises ValueError.
    3. A NaN raw score raises ValueError.
    4. The calibrated values at raw 0.0 and 1.0 equal isotonic_apply on the same calibrator. The curve values
       are not hard-coded; the shared function is the reference.

How to run
    py -3.12 -m pytest tests/unit/decisions/test_account_calibration.py -q -p no:cacheprovider
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from decisions.account_calibration import calibrate_account_score, load_account_calibrator
from decisions.payment_calibration import isotonic_apply

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
MODEL_CARD_PATH: Path = PROJECT_ROOT / "reports" / "level_18" / "model_cards" / "mule_account_xgb.json"
CALIBRATOR_PATH: Path = PROJECT_ROOT / "models" / "mule_account" / "account_isotonic.json"


def _model_card_sha256() -> str:
    """Reads the expected calibrator sha256 from the account model card instead of retyping the hash."""
    card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    sha: str = card["data"]["calibration"]["calibrator"]["sha256"]
    return sha


def test_real_calibrator_file_loads_with_the_model_card_sha256() -> None:
    """The tracked file's bytes match the model card hash, so the real calibrator loads."""
    calibrator = load_account_calibrator(CALIBRATOR_PATH, _model_card_sha256())
    assert calibrator.x_thresholds
    assert len(calibrator.x_thresholds) == len(calibrator.y_thresholds)


def test_wrong_sha256_raises() -> None:
    """A file hash that differs from the model card is refused, never served."""
    with pytest.raises(ValueError, match="has sha256"):
        load_account_calibrator(CALIBRATOR_PATH, "0" * 64)


def test_nan_raw_score_raises() -> None:
    """R8 says a missing score is not a case; NaN must never be turned into a probability here."""
    calibrator = load_account_calibrator(CALIBRATOR_PATH, _model_card_sha256())
    with pytest.raises(ValueError, match="finite"):
        calibrate_account_score(calibrator, math.nan)


def test_endpoints_match_isotonic_apply() -> None:
    """At raw 0.0 and 1.0 the result is exactly the shared isotonic_apply output, with no hard-coded values."""
    calibrator = load_account_calibrator(CALIBRATOR_PATH, _model_card_sha256())
    for raw in (0.0, 1.0):
        assert calibrate_account_score(calibrator, raw) == float(isotonic_apply(calibrator, [raw])[0])
