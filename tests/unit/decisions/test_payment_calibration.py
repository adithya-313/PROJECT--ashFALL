"""
WHAT: Unit tests for decisions/payment_calibration.py.

WHY: A-076 (f) returns score_raw and score_calibrated, and the calibrated number must be the shipped calibrator's
output for that exact file: a different file or a missing one has to stop the decision path instead of letting the
raw score stand in for a calibrated one. These tests pin the sha256 check, the missing-file error, the
non-decreasing application, the clip to [y_min, y_max], and that calibrate() is the moved Level 18 function rather
than a second implementation of it.

No calibrator artifact is needed: each test writes the JSON the calibration phase writes, and computes its sha256
from those bytes, so the tests measure the loader's contract instead of one committed file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from decisions.payment_calibration import (
    APPLICATION_RULE,
    Calibrator,
    PaymentCalibrator,
    isotonic_apply,
    load_calibrator,
    load_payment_calibrator,
)

X_THRESHOLDS = (0.0, 0.1, 0.4, 0.7, 1.0)
Y_THRESHOLDS = (0.0, 0.05, 0.2, 0.6, 1.0)


def _write_calibrator(path: Path) -> None:
    """Writes the same JSON payload the calibration phase writes, so its sha256 is the file's own."""
    calibrator = Calibrator(x_thresholds=X_THRESHOLDS, y_thresholds=Y_THRESHOLDS)
    path.write_text(json.dumps(calibrator.payload(), indent=2) + "\n", encoding="utf-8", newline="\n")


def _sha256(path: Path) -> str:
    """Returns the sha256 hex digest of the file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_load_payment_calibrator_rejects_a_sha256_mismatch(tmp_path: Path) -> None:
    """A calibrator file whose sha256 is not the model's is a different artifact and must not be served."""
    path = tmp_path / "payment_isotonic.json"
    _write_calibrator(path)
    with pytest.raises(ValueError, match="has sha256"):
        load_payment_calibrator(path, "0" * 64)


def test_load_payment_calibrator_rejects_a_missing_file(tmp_path: Path) -> None:
    """A missing calibrator must never degrade into passing the raw score through as calibrated."""
    with pytest.raises(FileNotFoundError, match="payment calibrator not found"):
        load_payment_calibrator(tmp_path / "payment_isotonic.json", _sha256(Path(__file__)))


def test_load_payment_calibrator_applies_the_committed_file(tmp_path: Path) -> None:
    """The matching sha256 loads the thresholds the file holds."""
    path = tmp_path / "payment_isotonic.json"
    _write_calibrator(path)
    loaded = load_payment_calibrator(path, _sha256(path))
    assert loaded.calibrator == load_calibrator(path)
    assert loaded.calibrator.x_thresholds == X_THRESHOLDS
    assert loaded.calibrator.y_thresholds == Y_THRESHOLDS


def test_calibrate_is_monotone_non_decreasing_over_a_sorted_grid(tmp_path: Path) -> None:
    """Isotonic calibration may not reorder scores: a higher raw score never gets a lower calibrated value."""
    path = tmp_path / "payment_isotonic.json"
    _write_calibrator(path)
    loaded = load_payment_calibrator(path, _sha256(path))
    grid = [index / 500 for index in range(501)]
    calibrated = [loaded.calibrate(raw) for raw in grid]
    assert all(left <= right for left, right in zip(calibrated, calibrated[1:]))
    assert calibrated[0] <= 0.05
    assert calibrated[-1] >= 0.6


def test_calibrate_clips_to_the_calibrator_bounds() -> None:
    """Values outside the fitted range are clipped to [y_min, y_max], not extrapolated past them."""
    loaded = PaymentCalibrator(
        Calibrator(x_thresholds=X_THRESHOLDS, y_thresholds=Y_THRESHOLDS, y_min=0.05, y_max=0.95)
    )
    assert loaded.calibrate(0.0) == pytest.approx(0.05)
    assert loaded.calibrate(1.0) == pytest.approx(0.95)
    assert loaded.calibrate(0.55) == pytest.approx(0.4)


def test_calibrate_matches_the_moved_function_for_five_fixed_scores(tmp_path: Path) -> None:
    """calibrate() is the moved Level 18 function, so both paths return the same float for the same score."""
    path = tmp_path / "payment_isotonic.json"
    _write_calibrator(path)
    loaded = load_payment_calibrator(path, _sha256(path))
    for raw in (0.0, 0.05, 0.25, 0.7, 0.93):
        assert loaded.calibrate(raw) == float(isotonic_apply(loaded.calibrator, [raw])[0])


def test_the_payload_states_the_fixed_application_rule() -> None:
    """The loader reads only files stating the A-060 ruling 7 application rule."""
    payload = Calibrator(x_thresholds=X_THRESHOLDS, y_thresholds=Y_THRESHOLDS).payload()
    assert payload["application"] == APPLICATION_RULE
