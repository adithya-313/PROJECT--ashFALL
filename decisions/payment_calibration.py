# File: decisions/payment_calibration.py
# Purpose: Load the shipped v2 payment calibrator on the decision side and apply it to a raw score.
"""
WHAT:
    Reads the v2 payment isotonic calibrator (the file A-060 ships with the frozen payment model) and turns one raw
    payment score into its calibrated probability. The arithmetic is the function Level 18 already used
    (`isotonic_apply`): linear interpolation between the calibrator's thresholds, then a clip to [y_min, y_max].

WHY:
    A-076 (f) says the API returns `score_raw` and `score_calibrated`, and that the calibrator ships with the model
    under DVC rather than being regenerated at serving time. A missing or altered calibrator therefore has to stop
    the decision path instead of silently serving the raw score as if it were calibrated, which is why the loader
    takes the expected sha256 and raises on a mismatch.

TERM: isotonic calibrator: a non-decreasing step function, stored as breakpoints, that maps a raw probability to
      its observed rate on the fit split.
TERM: raw score: the model's own probability of the positive class, before any calibration.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: The one application rule A-060 ruling 7 fixes; a calibrator file stating anything else is not this file's.
APPLICATION_RULE = "linear interpolation between the thresholds, clipped to [y_min, y_max]"


@dataclass(frozen=True)
class Calibrator:
    """One fitted isotonic calibrator: its breakpoints and the clipping bounds."""

    x_thresholds: tuple[float, ...]
    y_thresholds: tuple[float, ...]
    y_min: float = 0.0
    y_max: float = 1.0

    def payload(self) -> dict[str, Any]:
        """Returns the committed JSON payload for this calibrator."""
        return {
            "x_thresholds": list(self.x_thresholds),
            "y_thresholds": list(self.y_thresholds),
            "y_min": self.y_min,
            "y_max": self.y_max,
            "application": APPLICATION_RULE,
        }


def load_calibrator(path: Path) -> Calibrator:
    """
    WHAT: Loads a calibrator file after proving it holds only the A-060 ruling 7 fields.

    WHY: A reviewer must be able to apply exactly the committed thresholds; an extra statistic or a changed
    application rule would mean the file is not the one the calibration phase writes.

    Raises:
        ValueError: If the JSON is not a mapping with exactly the fixed keys, the bounds or the
            application rule differ, or the thresholds are malformed or decreasing.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} does not hold a JSON mapping")
    expected_keys = {"x_thresholds", "y_thresholds", "y_min", "y_max", "application"}
    if set(payload) != expected_keys:
        raise ValueError(f"{path} holds keys {sorted(payload)}; expected {sorted(expected_keys)}")
    if payload["y_min"] != 0.0 or payload["y_max"] != 1.0:
        raise ValueError(f"{path} does not hold the fixed [0, 1] bounds")
    if payload["application"] != APPLICATION_RULE:
        raise ValueError(f"{path} does not hold the fixed application rule")
    x_thresholds = payload["x_thresholds"]
    y_thresholds = payload["y_thresholds"]
    if not isinstance(x_thresholds, list) or not isinstance(y_thresholds, list):
        raise ValueError(f"{path} holds no threshold lists")
    if not x_thresholds or len(x_thresholds) != len(y_thresholds):
        raise ValueError(f"{path} holds {len(x_thresholds)} x and {len(y_thresholds)} y thresholds")
    x_values = tuple(float(value) for value in x_thresholds)
    y_values = tuple(float(value) for value in y_thresholds)
    if any(left > right for left, right in zip(x_values, x_values[1:])):
        raise ValueError(f"{path} holds decreasing x thresholds")
    if any(left > right for left, right in zip(y_values, y_values[1:])):
        raise ValueError(f"{path} holds decreasing y thresholds")
    return Calibrator(x_thresholds=x_values, y_thresholds=y_values)


def isotonic_apply(calibrator: Calibrator, probabilities: Sequence[float] | np.ndarray) -> np.ndarray:
    """
    WHAT: Applies a calibrator with linear interpolation between its thresholds and a final clip.

    WHY: A-060 ruling 7 fixes this application rule, so the number written in the calibrator file and the number
    this run reports come from the same arithmetic.

    Raises:
        ValueError: If the values are empty, not one-dimensional or hold a non-finite value.
    """
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("isotonic_apply needs a non-empty one-dimensional score list")
    if not bool(np.all(np.isfinite(values))):
        raise ValueError("isotonic_apply received a non-finite score")
    calibrated = np.interp(
        values,
        np.asarray(calibrator.x_thresholds, dtype=np.float64),
        np.asarray(calibrator.y_thresholds, dtype=np.float64),
    )
    return np.clip(calibrated, calibrator.y_min, calibrator.y_max)


class PaymentCalibrator:
    """The v2 payment calibrator as the decision path uses it: one raw score in, one calibrated float out."""

    def __init__(self, calibrator: Calibrator) -> None:
        """
        WHAT: Wraps one fitted calibrator so a single score can be calibrated.

        WHY: The decision path calibrates one payment at a time, while `isotonic_apply` works on arrays; keeping the
        array call (rather than a second interpolation) is what makes the decision side and Level 18 provably apply
        the same arithmetic.
        """
        self._calibrator = calibrator

    @property
    def calibrator(self) -> Calibrator:
        """The loaded calibrator, so a caller can report its bounds without re-reading the file."""
        return self._calibrator

    def calibrate(self, raw_score: float) -> float:
        """
        WHAT: Turns one raw payment score into its calibrated probability.

        WHY: A-076 (f) returns `score_calibrated` next to `score_raw`; both come from the same stored decision, so
        the calibrated value must be the shipped calibrator's output and nothing else.

        Raises:
            ValueError: If the raw score is not a finite number (isotonic_apply's own boundary check).
        """
        return float(isotonic_apply(self._calibrator, [raw_score])[0])


def load_payment_calibrator(path: Path, expected_sha256: str) -> PaymentCalibrator:
    """
    WHAT: Loads the payment calibrator from disk and proves it is the exact file the model ships with.

    WHY: The model and its calibrator are one artifact under DVC (A-076 (f)). A file that is missing or has a
    different sha256 belongs to some other model, so serving from it would report a calibrated probability the
    frozen model never produced; both cases raise rather than falling back to the raw score.

    Args:
        path: The calibrator JSON file, normally models/mule_payment/payment_isotonic.json.
        expected_sha256: The sha256 the model card records for that file.

    Returns:
        A PaymentCalibrator whose calibrate(raw_score) applies the shipped calibrator.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file's sha256 is not expected_sha256, or the file is not a valid calibrator.
    """
    calibrator_path = Path(path)
    if not calibrator_path.is_file():
        raise FileNotFoundError(f"payment calibrator not found: {calibrator_path}")
    actual_sha256 = hashlib.sha256(calibrator_path.read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"payment calibrator {calibrator_path} has sha256 {actual_sha256}, expected {expected_sha256}"
        )
    return PaymentCalibrator(load_calibrator(calibrator_path))
