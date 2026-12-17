# File: decisions/account_calibration.py
# Purpose: Load the account model's isotonic calibrator and turn one raw account score into a calibrated
#          probability for the action chooser.
"""
WHAT:
    Reads the account isotonic calibrator that belongs to the mule_account_xgb model card, checks that the
    file bytes have the sha256 the model card records, and applies it to one raw payee-risk score with the
    shared Level 18 arithmetic (`isotonic_apply`).

WHY:
    The payee-risk score stored in Redis is a raw model score (the model card reports ECE 0.127). Architect
    ruling R8 says an account case must use the calibrated probability, and must never use the raw score or
    a made-up zero. A missing or altered calibrator file therefore raises instead of falling back.

TERM: calibrator: a non-decreasing step function, stored as breakpoints, that maps a raw probability to its
      observed rate on the fit split.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from decisions.payment_calibration import Calibrator, isotonic_apply, load_calibrator

__all__ = [
    "calibrate_account_score",
    "load_account_calibrator",
]


def load_account_calibrator(path: Path, expected_sha256: str) -> Calibrator:
    """
    WHAT: Loads the account calibrator file after proving its sha256 matches the model card.

    WHY: The calibrator is one artifact of the frozen account model. A file with another hash belongs to a
    different fit, so serving it would report a calibrated probability the model never produced.

    Args:
        path: The calibrator JSON file, normally models/mule_account/account_isotonic.json.
        expected_sha256: The sha256 the account model card records for that file.

    Returns:
        The Calibrator loaded from the file.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file's sha256 is not expected_sha256, or the file is not a valid calibrator.
    """
    calibrator_path = Path(path)
    if not calibrator_path.is_file():
        raise FileNotFoundError(f"account calibrator not found: {calibrator_path}")
    actual_sha256 = hashlib.sha256(calibrator_path.read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(f"account calibrator {calibrator_path} has sha256 {actual_sha256}, expected {expected_sha256}")
    return load_calibrator(calibrator_path)


def calibrate_account_score(calibrator: Calibrator, raw: float) -> float:
    """
    WHAT: Turns one raw account score into its calibrated probability.

    WHY: Ruling R8 requires the account case's mule probability to come from the isotonic calibrator. The
    shared `isotonic_apply` keeps this path identical to Level 18. A raw score that is not a finite
    probability must raise rather than be clipped or replaced by zero.

    Args:
        calibrator: The loaded account calibrator.
        raw: The raw payee-risk score; must be finite and in [0, 1].

    Returns:
        The calibrated probability as a float.

    Raises:
        ValueError: If raw is not a finite number in [0, 1].
    """
    if not math.isfinite(raw) or raw < 0.0 or raw > 1.0:
        raise ValueError(f"raw account score must be finite and in [0, 1], got {raw!r}")
    return float(isotonic_apply(calibrator, [raw])[0])
