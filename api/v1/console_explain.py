# File: api/v1/console_explain.py
# Purpose: Explain one model decision after the fact using XGBoost TreeSHAP on the logged features.
#
# What this file is for, in plain English:
#   The decision path never explains anything. When an operator asks for an explanation of one model decision,
#   this code reads the features that were logged for that decision, runs the frozen booster that produced the
#   score, and reports each feature's contribution. Before reporting, it checks that adding the contributions
#   back up to the stored score, so a stale or tampered feature row is never explained silently.
#
# How to read the pieces:
#   - init_explanations() runs once when this module is first imported (the console routes import it). It hashes
#     the booster and the ONNX file and compares them with the Level 18 model card. A mismatch turns explanations
#     off for the whole process.
#   - get_explanation_status() returns the current status for the model page.
#   - explain_with_connection() does the per-request work: rebuild the logged row and matrix exactly as the
#     what-if does, check the booster's feature count, run pred_contribs, and verify the self-check.

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from api.v1.console_models import ExplainContribution, ExplainResponse
from api.v1.console_what_if import load_logged_reconstruction
from api.v1.errors import ApiError
from decisions.payment_encoding import build_matrix
from decisions.payment_scorer import _payment_row_table

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOSTER_PATH = REPO_ROOT / "runs" / "full" / "payment_model_v2" / "C1" / "frozen_model.json"
ONNX_PATH = REPO_ROOT / "serving" / "model_repository" / "mule_payment_xgb" / "1" / "model.onnx"
MODEL_CARD_PATH = REPO_ROOT / "reports" / "level_18" / "model_cards" / "mule_payment_xgb.json"


@dataclass
class ExplanationStatus:
    enabled: bool
    reason: str | None
    booster_sha256: str | None
    onnx_sha256: str | None
    card_booster_sha256: str | None
    card_onnx_sha256: str | None


_STATUS = ExplanationStatus(
    enabled=False,
    reason="not initialized",
    booster_sha256=None,
    onnx_sha256=None,
    card_booster_sha256=None,
    card_onnx_sha256=None,
)


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def init_explanations() -> ExplanationStatus:
    """Run the startup check and store the result."""
    global _STATUS
    card_booster = None
    card_onnx = None
    try:
        card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
        data = card.get("data", {})
        card_booster = data.get("frozen_model", {}).get("sha256")
        card_onnx = data.get("onnx", {}).get("sha256")
    except (OSError, json.JSONDecodeError, AttributeError, TypeError):
        card_booster = None
        card_onnx = None

    booster_hash = None
    onnx_hash = None
    if not BOOSTER_PATH.is_file() or not ONNX_PATH.is_file():
        _STATUS = ExplanationStatus(
            enabled=False,
            reason="model file not available",
            booster_sha256=booster_hash,
            onnx_sha256=onnx_hash,
            card_booster_sha256=card_booster,
            card_onnx_sha256=card_onnx,
        )
        return _STATUS

    booster_hash = _sha256_file(BOOSTER_PATH)
    onnx_hash = _sha256_file(ONNX_PATH)

    if card_booster is not None and booster_hash != card_booster:
        _STATUS = ExplanationStatus(
            enabled=False,
            reason="model file does not match the Level 18 model card",
            booster_sha256=booster_hash,
            onnx_sha256=onnx_hash,
            card_booster_sha256=card_booster,
            card_onnx_sha256=card_onnx,
        )
        return _STATUS
    if card_onnx is not None and onnx_hash != card_onnx:
        _STATUS = ExplanationStatus(
            enabled=False,
            reason="model file does not match the Level 18 model card",
            booster_sha256=booster_hash,
            onnx_sha256=onnx_hash,
            card_booster_sha256=card_booster,
            card_onnx_sha256=card_onnx,
        )
        return _STATUS

    _STATUS = ExplanationStatus(
        enabled=True,
        reason=None,
        booster_sha256=booster_hash,
        onnx_sha256=onnx_hash,
        card_booster_sha256=card_booster,
        card_onnx_sha256=card_onnx,
    )
    return _STATUS


def get_explanation_status() -> dict[str, Any]:
    """Return the current explanation status as a plain dict for the model page."""
    status = _STATUS
    return {
        "enabled": status.enabled,
        "reason": status.reason,
        "booster_sha256": status.booster_sha256,
        "onnx_sha256": status.onnx_sha256,
        "card_booster_sha256": status.card_booster_sha256,
        "card_onnx_sha256": status.card_onnx_sha256,
    }


def _sigmoid(value: float) -> float:
    if value >= 0:
        exp_neg = math.exp(-value)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(value)
    return exp_pos / (1.0 + exp_pos)


async def explain_with_connection(
    connection: Any,
    bank_id: str,
    payment_id: str,
    request: Any,
) -> ExplainResponse:
    """Explain one model decision using an already bank-scoped connection."""
    status = _STATUS
    if not status.enabled:
        return ExplainResponse(available=False, reason=status.reason)

    # Rebuild the logged row exactly as the what-if does (shared path).
    try:
        logged = await load_logged_reconstruction(bank_id, payment_id, request)
    except ApiError as exc:
        if exc.status == 404:
            raise exc
        return ExplainResponse(available=False, reason=exc.message)

    logged_path = getattr(logged.logged_result, "decision_path", None)
    if logged_path == "rules":
        raise ApiError(409, "rules_decision", "rules decisions carry their stored reason codes")
    if logged_path is None or logged_path == "unscored" or logged.logged_result.decision == "unscored":
        raise ApiError(409, "unscored_decision", "unscored decisions cannot be explained")

    scorer = getattr(getattr(request, "app", None), "state", None)
    scorer = getattr(scorer, "payment_scorer", None) if scorer is not None else None
    if scorer is None:
        return ExplainResponse(available=False, reason="model scorer not available")

    feature_names = list(getattr(scorer, "feature_names", []))
    if len(feature_names) != _booster_feature_count():
        return ExplainResponse(
            available=False,
            reason="booster feature count does not match the loaded scorer",
        )

    # Build the matrix exactly as the what-if/model path does.
    try:
        table = _payment_row_table(logged.logged_values, logged.payee_view, feature_names)
        matrix = build_matrix(table, feature_names, scorer.categorical_encodings)
    except (ValueError, KeyError) as exc:
        return ExplainResponse(available=False, reason=str(exc))

    # Run XGBoost TreeSHAP (lazy import).
    try:
        import xgboost as xgb
    except ImportError:
        return ExplainResponse(available=False, reason="xgboost not available")

    booster = xgb.Booster()
    booster.load_model(str(BOOSTER_PATH))
    dmatrix = xgb.DMatrix(matrix)
    contributions_matrix = booster.predict(dmatrix, pred_contribs=True)
    row = contributions_matrix[0]
    bias = float(row[-1])
    contribution_values = [float(v) for v in row[:-1]]
    recomputed_margin = bias + sum(contribution_values)
    recomputed = _sigmoid(recomputed_margin)
    stored = logged.stored_score_raw
    if stored is None:
        return ExplainResponse(available=False, reason="no stored score to verify against")
    if abs(recomputed - float(stored)) > 1e-5:
        return ExplainResponse(
            available=False,
            reason="the logged features do not reproduce the stored score",
            recomputed=recomputed,
            stored=float(stored),
        )

    # Build contribution list with feature values.
    payee_raw = getattr(logged.payee_view, "raw_score", None)
    value_by_feature = dict(logged.logged_values)
    if "payee_risk" in feature_names and "payee_risk" not in value_by_feature:
        value_by_feature["payee_risk"] = payee_raw

    contributions: list[ExplainContribution] = []
    for name, contribution in zip(feature_names, contribution_values):
        contributions.append(
            ExplainContribution(
                feature=name,
                value=value_by_feature.get(name),
                contribution=contribution,
            )
        )
    contributions.sort(key=lambda item: abs(item.contribution), reverse=True)

    abs_diff = abs(recomputed - float(stored))
    return ExplainResponse(
        available=True,
        label="contribution to the score (XGBoost TreeSHAP on the logged features)",
        explanation_note="explanation computed from the logged features",
        bias=bias,
        contributions=contributions,
        recomputed=recomputed,
        stored=float(stored),
        abs_diff=abs_diff,
    )


def _booster_feature_count() -> int:
    try:
        import xgboost as xgb
    except ImportError:
        return -1
    booster = xgb.Booster()
    booster.load_model(str(BOOSTER_PATH))
    try:
        return int(booster.num_features())
    except Exception:
        names = getattr(booster, "feature_names", None)
        return len(names) if names else -1


# Initialize on import.
init_explanations()
