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
#   - init_explanations() runs when the console routes are mounted (api.main.include_console_routes). It hashes
#     the booster and the ONNX file and compares them with the Level 18 model card. A mismatch turns explanations
#     off for the whole process. The normal API never mounts the console, so it never hashes model files.
#   - get_explanation_status() returns the current status for the model page.
#   - explain_with_connection() does the per-request work: rebuild the logged row and matrix exactly as the
#     what-if does, check the booster's feature count, run pred_contribs, and verify the self-check.
#
# TreeSHAP, in plain English:
#   XGBoost's predict(..., pred_contribs=True) returns, for one row, one number per feature plus a final
#   "bias" column. Each of those numbers is that feature's contribution to the model's *margin* (the value
#   before the final sigmoid), measured in log-odds units. The bias is the model's base value. Adding every
#   contribution to the bias gives back the margin the booster computed for that row. Passing that margin
#   through a sigmoid turns it into a probability, which is exactly the stored score. So the self-check
#   recomputes sigmoid(bias + sum(contributions)) and compares it to the stored score: if they differ by more
#   than 1e-5, the logged features no longer reproduce the decision and we refuse to explain.
#
# Why 1e-5 and not tighter:
#   The earlier parity between the booster and the stored score was 3e-7. Floating point and the rebuild path
#   add a little noise, so 1e-5 is the tolerance that still catches a genuinely wrong or tampered row while
#   not failing on harmless rounding. A row that only matches to 1e-4 or worse is treated as not reproducing.
#
# Why a failure turns explanations OFF instead of guessing:
#   There is no safe default for an unverified model. If the booster file changed on disk, the model card is
#   missing, or xgboost cannot be imported, we cannot know which model produced the stored score, so every
#   explanation would be unverifiable. Turning off with a stated reason is the only honest answer; there is
#   deliberately no fallback that explains anyway.

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import orjson

from api.v1.console_models import ExplainContribution, ExplainResponse
from api.v1.console_what_if import load_logged_reconstruction
from api.v1.errors import ApiError
from decisions.payment_encoding import build_matrix
from decisions.payment_scorer import _payment_row_table
from features.feature_set import load_feature_set_m1

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOSTER_PATH = REPO_ROOT / "runs" / "full" / "payment_model_v2" / "C1" / "frozen_model.json"
ONNX_PATH = REPO_ROOT / "serving" / "model_repository" / "mule_payment_xgb" / "1" / "model.onnx"
MODEL_CARD_PATH = REPO_ROOT / "reports" / "level_18" / "model_cards" / "mule_payment_xgb.json"

#: The booster that passed the startup hash check, loaded once and kept in memory. Requests use this object;
#: they never read the booster from disk again, so what was hashed is exactly what is used.
_BOOSTER: Any = None


@lru_cache(maxsize=1)
def _feature_meanings() -> dict[str, tuple[str, str]]:
    """Reads feature name -> (group, definition) once; parsing the file for each of the 54 facts would be slow."""
    return {feature.name: (feature.group, feature.definition) for feature in load_feature_set_m1().features}


def feature_meaning(name: str) -> tuple[str | None, str | None]:
    """
    WHAT: Returns the family and the exact definition of one model feature, from data/schemas/feature_set_m1.yaml.

    WHY: The Investigate screen says in words what each fact measures. The words come from the file the feature code
    itself is checked against, never from a second copy in the browser.

    Args:
        name: The feature name as the model knows it.

    Returns:
        (group, definition), or (None, None) for a model input that is not one of the logged features (payee_risk).
    """
    return _feature_meanings().get(name, (None, None))


@dataclass
class ExplanationStatus:
    enabled: bool
    reason: str | None
    booster_sha256: str | None
    onnx_sha256: str | None
    card_booster_sha256: str | None
    card_onnx_sha256: str | None
    booster: Any = None


_STATUS = ExplanationStatus(
    enabled=False,
    reason="not initialized",
    booster_sha256=None,
    onnx_sha256=None,
    card_booster_sha256=None,
    card_onnx_sha256=None,
    booster=None,
)


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def init_explanations() -> ExplanationStatus:
    """Run the startup check and store the result.

    Reads the Level 18 model card and hashes the booster and ONNX files. Explanations are ON only when
    both card hashes are present AND both files exist AND both computed hashes equal both card hashes.
    Otherwise explanations are OFF with a stated reason, and there is no fallback that explains anyway.
    """
    global _STATUS, _BOOSTER

    # Read the model card. A missing or unreadable card, or one without both hashes, leaves both
    # card hashes as None and turns explanations off: we cannot verify a model we cannot name.
    card_booster = None
    card_onnx = None
    try:
        card = orjson.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
        data = card.get("data", {})
        card_booster = data.get("frozen_model", {}).get("sha256")
        card_onnx = data.get("onnx", {}).get("sha256")
    except (OSError, ValueError, AttributeError, TypeError):
        card_booster = None
        card_onnx = None

    if card_booster is None or card_onnx is None:
        booster_hash = _sha256_file(BOOSTER_PATH) if BOOSTER_PATH.is_file() else None
        onnx_hash = _sha256_file(ONNX_PATH) if ONNX_PATH.is_file() else None
        _BOOSTER = None
        _STATUS = ExplanationStatus(
            enabled=False,
            reason="Level 18 model card not available or missing the model hashes",
            booster_sha256=booster_hash,
            onnx_sha256=onnx_hash,
            card_booster_sha256=card_booster,
            card_onnx_sha256=card_onnx,
            booster=None,
        )
        return _STATUS

    if not BOOSTER_PATH.is_file() or not ONNX_PATH.is_file():
        _BOOSTER = None
        _STATUS = ExplanationStatus(
            enabled=False,
            reason="model file not available",
            booster_sha256=None,
            onnx_sha256=None,
            card_booster_sha256=card_booster,
            card_onnx_sha256=card_onnx,
            booster=None,
        )
        return _STATUS

    booster_hash = _sha256_file(BOOSTER_PATH)
    onnx_hash = _sha256_file(ONNX_PATH)

    if booster_hash != card_booster or onnx_hash != card_onnx:
        _BOOSTER = None
        _STATUS = ExplanationStatus(
            enabled=False,
            reason="model file does not match the Level 18 model card",
            booster_sha256=booster_hash,
            onnx_sha256=onnx_hash,
            card_booster_sha256=card_booster,
            card_onnx_sha256=card_onnx,
            booster=None,
        )
        return _STATUS

    # Both hashes match: load the booster ONCE and keep it in memory. xgboost is imported here, lazily,
    # so an image without xgboost turns explanations off instead of failing at request time.
    try:
        import xgboost as xgb
    except ImportError:
        _BOOSTER = None
        _STATUS = ExplanationStatus(
            enabled=False,
            reason="xgboost not available in this image",
            booster_sha256=booster_hash,
            onnx_sha256=onnx_hash,
            card_booster_sha256=card_booster,
            card_onnx_sha256=card_onnx,
            booster=None,
        )
        return _STATUS

    booster = xgb.Booster()
    booster.load_model(str(BOOSTER_PATH))
    _BOOSTER = booster

    _STATUS = ExplanationStatus(
        enabled=True,
        reason=None,
        booster_sha256=booster_hash,
        onnx_sha256=onnx_hash,
        card_booster_sha256=card_booster,
        card_onnx_sha256=card_onnx,
        booster=booster,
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
    """Explain one model decision using an already bank-scoped connection.

    Uses the booster loaded at startup (in memory); it never reads the booster from disk per request, so
    what was hashed at startup is exactly what explains the decision.
    """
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

    # Run XGBoost TreeSHAP on the in-memory booster. xgboost is needed for DMatrix; it was importable at
    # startup (otherwise explanations would be off), but guard anyway.
    try:
        import xgboost as xgb
    except ImportError:
        return ExplainResponse(available=False, reason="xgboost not available")

    booster = _BOOSTER
    if booster is None:
        return ExplainResponse(available=False, reason="model booster not available")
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
        group, definition = feature_meaning(name)
        contributions.append(
            ExplainContribution(
                feature=name,
                value=value_by_feature.get(name),
                contribution=contribution,
                group=group,
                definition=definition,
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
    booster = _BOOSTER
    if booster is None:
        return -1
    return int(booster.num_features())


