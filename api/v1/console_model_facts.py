# File: api/v1/console_model_facts.py
# Purpose: What the Model page says about the use of the two models: where their cuts lie, and which score each part
#          of the engine reads (Console round 4).
"""
The engine has two models, and their scores are easily mixed up:
    payment model   one score per payment. "Is this payment part of a fraud?"
    account model   one score per account. "Does this account belong to a money mule?"
The numbers here come from the files the engine itself uses. The sentences describe the code, and each names the
function it describes, so that a change there is noticed here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from api.v1.console_models import OperatingPoint, ScoreReader
from core.config import config
from core.config_validator import load_yaml

__all__ = ["operating_points", "score_readers"]

THRESHOLDS_PATH = Path(__file__).resolve().parents[2] / "config" / "decision_thresholds.yaml"


def operating_points(comparison: dict[str, Any]) -> list[OperatingPoint]:
    """
    The cuts of both models on their raw scores. `comparison` is the saved comparison file, which holds the cut the
    account model was compared with.
    """
    thresholds = load_yaml(THRESHOLDS_PATH)
    points = [
        OperatingPoint(
            model="payment", name=name, cut=thresholds[name]["value"], share=thresholds[name]["policy_share"],
            meaning=f"A payment with this raw score or more is {done}. The cut was set so that this share of the "
            "payments in the validation worlds lies above it.",
        )
        for name, done in (("hold", "held"), ("warn", "warned, unless it is held"))
    ]
    points.append(OperatingPoint(
        model="account", name="review", cut=comparison["data"]["decision_cut"]["value"], share=None,
        meaning="The cut that fills a bank's daily review capacity. It is used for the comparison with the rules. "
        "Liens and cases have no fixed cut: they weigh the calibrated score against what an action would cost.",
    ))
    return points


def score_readers() -> list[ScoreReader]:
    """Which score each part of the engine reads, with the switches as they are now."""
    live = config.live_account_risk_enabled
    newest = (
        "The newest account score from before the complaint, live or from a closed day"
        if live
        else "The account score of the last closed day before the complaint, because live scores are switched off"
    )
    return [
        ScoreReader(
            part="Payment decision", model="payment",
            reads="The payment's own score. One of the facts behind it is the receiver's account score of the last "
            "closed day, never a live one, because the model was trained on closed days",
            where="decisions/payment_scorer.py (decide_payment)",
        ),
        ScoreReader(
            part="Payment decision by the rules", model=None,
            reads="No score. It counts how many written rules the receiver's account broke on the last closed day",
            where="decisions/payment_scorer.py (rules_verdict)",
        ),
        ScoreReader(
            part="Liens and cases after a complaint", model="account",
            reads=f"{newest}. It is calibrated to a probability",
            where="decisions/action_cases.py (build_account_case)",
        ),
    ]
