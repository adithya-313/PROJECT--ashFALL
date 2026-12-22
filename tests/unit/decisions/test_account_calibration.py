# File: tests/unit/decisions/test_account_calibration.py
# Purpose: Unit tests for decisions/account_calibration.py against a tiny calibrator file, plus one DVC-gated
#          check of the real tracked account calibrator file.
"""
What these tests check
    1. The real committed calibrator file loads when its sha256 comes from the account model card (needs_dvc).
    2. A wrong sha256 raises ValueError.
    3. A NaN raw score raises ValueError.
    4. The calibrated values at raw 0.0 and 1.0 equal isotonic_apply on the same calibrator, and the tiny curve
       gives its hand-computed values.

How to run
    py -3.12 -m pytest tests/unit/decisions/test_account_calibration.py -q -p no:cacheprovider
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from decisions.account_calibration import calibrate_account_score, load_account_calibrator
from decisions.payment_calibration import APPLICATION_RULE, isotonic_apply

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
MODEL_CARD_PATH: Path = PROJECT_ROOT / "reports" / "level_18" / "model_cards" / "mule_account_xgb.json"
CALIBRATOR_PATH: Path = PROJECT_ROOT / "models" / "mule_account" / "account_isotonic.json"


def _model_card_sha256() -> str:
    """Reads the expected calibrator sha256 from the account model card instead of retyping the hash."""
    card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    sha: str = card["data"]["calibration"]["calibrator"]["sha256"]
    return sha


@pytest.fixture()
def tiny_calibrator_file(tmp_path: Path) -> tuple[Path, str]:
    """Writes a valid three-point calibrator JSON and returns (path, its sha256), with no DVC file needed."""
    payload = {
        "x_thresholds": [0.0, 0.5, 1.0],
        "y_thresholds": [0.01, 0.2, 0.9],
        "y_min": 0.0,
        "y_max": 1.0,
        "application": APPLICATION_RULE,
    }
    path = tmp_path / "tiny_account_calibrator.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.needs_dvc
def test_real_calibrator_file_loads_with_the_model_card_sha256() -> None:
    """The tracked file's bytes match the model card hash, so the real calibrator loads."""
    calibrator = load_account_calibrator(CALIBRATOR_PATH, _model_card_sha256())
    assert calibrator.x_thresholds
    assert len(calibrator.x_thresholds) == len(calibrator.y_thresholds)


def test_wrong_sha256_raises(tiny_calibrator_file: tuple[Path, str]) -> None:
    """A file hash that differs from the model card is refused, never served."""
    path, _ = tiny_calibrator_file
    with pytest.raises(ValueError, match="has sha256"):
        load_account_calibrator(path, "0" * 64)


def test_nan_raw_score_raises(tiny_calibrator_file: tuple[Path, str]) -> None:
    """R8 says a missing score is not a case; NaN must never be turned into a probability here."""
    path, sha256 = tiny_calibrator_file
    calibrator = load_account_calibrator(path, sha256)
    with pytest.raises(ValueError, match="finite"):
        calibrate_account_score(calibrator, math.nan)


def test_endpoints_match_isotonic_apply(tiny_calibrator_file: tuple[Path, str]) -> None:
    """At raw 0.0 and 1.0 the result is exactly the shared isotonic_apply output, with no hard-coded values."""
    path, sha256 = tiny_calibrator_file
    calibrator = load_account_calibrator(path, sha256)
    for raw in (0.0, 1.0):
        assert calibrate_account_score(calibrator, raw) == float(isotonic_apply(calibrator, [raw])[0])
    assert calibrate_account_score(calibrator, 0.0) == pytest.approx(0.01)
    assert calibrate_account_score(calibrator, 1.0) == pytest.approx(0.9)
    assert calibrate_account_score(calibrator, 0.25) == pytest.approx(0.105)
