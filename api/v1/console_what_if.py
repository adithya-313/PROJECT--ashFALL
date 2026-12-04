# File: api/v1/console_what_if.py
# Purpose: The read-only "what if" replay of one logged decision (/v1/console/{bank}/decisions/{payment}/what-if).
#
# What this file is for, in plain English:
#   The console can replay a single stored decision with a few feature values changed (or with the model switched
#   off) and show what the decision path would have answered. It never writes: it reads the stored request and
#   the stored feature row, runs the same scoring functions the live path uses on a COPY of those values, and
#   returns both the logged answer and the replayed answer. Nothing is stored, and the feature_log row is left
#   byte-identical.
#
# Key rules:
#   - The bank comes from the URL and is checked against config/bank_api.yaml first.
#   - The stored request is rebuilt into a DecisionRequest with the existing model; the payee view is read from
#     Redis exactly as the live path reads it (A-076 (g)); if Redis is down the replay is refused with 503.
#   - A payment with no logged feature row answers 409: there is nothing to replay.
#   - Editable features are every name in canonical_feature_names() except payee_risk; a change must keep the
#     stored value's type (bool stays bool, number stays number, null is never allowed).
#   - model_unavailable=true answers through rules_verdict with fallback_reason FALLBACK_MODEL_ERROR, exactly as
#     the live engine does when the model server fails.
#   - An in-process, per-bank sliding window limits how often one bank can replay (console_what_if_per_minute).

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import orjson
from fastapi import HTTPException, Request
from redis.exceptions import RedisError

from api.v1.bank_scope import bank_scoped_transaction
from api.v1.bank_service import _stored_scoring_fields
from api.v1.console_models import WhatIfChange, WhatIfRequest, WhatIfResponse, WhatIfResult
from api.v1.console_service import require_known_bank
from api.v1.decision_scoring import (
    DECISION_RULES_CONFIG,
    DECISION_SCORING_MODES,
    DECISION_THRESHOLDS,
    FEATURE_ERROR,
    FEATURE_NO_WATERMARK,
    PayeeStoreUnavailableError,
    feature_values_by_name,
    payee_view_for_request,
)
from api.v1.errors import ApiError
from api.v1.models import DecisionRequest
from core.config import config
from decisions.payment_scorer import FALLBACK_MODEL_ERROR, Verdict, decide_payment, rules_verdict
from features.feature_log import canonical_feature_names, read_feature_log_row

#: In-process sliding windows of replay timestamps, one list per bank. A module-level dict so tests can clear it.
_rate_limit_windows: dict[str, list[float]] = {}


def _rate_limit_now() -> float:
    """WHAT: The clock the sliding window uses. Patch this in tests to move time without changing the limit."""
    return time.monotonic()


def check_rate_limit(bank_id: str) -> None:
    """WHAT: Refuses a bank that has already used its per-minute replay allowance.

    WHY: A local demo console; a click-happy user must not flood the model server. The window is a simple
    in-memory sliding window of the last 60 seconds per bank.

    Args:
        bank_id: The bank asking for a replay.

    Raises:
        HTTPException: 429 with a Retry-After header when the allowance is exhausted.
    """
    now = _rate_limit_now()
    window = _rate_limit_windows.setdefault(bank_id, [])
    window[:] = [stamp for stamp in window if now - stamp < 60.0]
    if len(window) >= config.console_what_if_per_minute:
        retry_after = max(1, int(60.0 - (now - window[0])) + 1)
        raise HTTPException(
            status_code=429,
            detail="console_what_if_rate_limited",
            headers={"Retry-After": str(retry_after)},
        )
    window.append(now)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_changes(stored_values: dict[str, Any], changes: dict[str, Any]) -> None:
    """WHAT: Validates the requested feature changes against the stored values.

    WHY: A change must keep the stored value's type (bool stays bool, number stays number, null is never
    allowed), and only known canonical features except payee_risk may be changed. Unknown names, payee_risk
    and wrong types are refused with 422 naming the feature.

    Args:
        stored_values: The feature values as stored, by feature name.
        changes: The requested changes, by feature name.

    Raises:
        ApiError: 422 naming the offending feature.
    """
    allowed = set(canonical_feature_names()) - {"payee_risk"}
    for name, new_value in changes.items():
        if name not in canonical_feature_names():
            raise ApiError(422, "invalid_change", f"Unknown feature: {name}")
        if name == "payee_risk":
            raise ApiError(422, "invalid_change", f"Feature not editable: {name}")
        if name not in allowed:
            raise ApiError(422, "invalid_change", f"Feature not editable: {name}")
        if new_value is None:
            raise ApiError(422, "invalid_change", f"Feature {name} must not be null")
        stored = stored_values.get(name)
        if isinstance(stored, bool):
            if not isinstance(new_value, bool):
                raise ApiError(422, "invalid_change", f"Feature {name} must stay bool")
        elif _is_number(stored):
            if not _is_number(new_value):
                raise ApiError(422, "invalid_change", f"Feature {name} must stay a number")
        else:
            # Stored value is None or a non-number: a change must still be a concrete value of the same kind.
            if stored is None:
                raise ApiError(422, "invalid_change", f"Feature {name} has no stored value to change")
            if type(new_value) is not type(stored):
                raise ApiError(422, "invalid_change", f"Feature {name} must keep its type")


@dataclass
class LoggedReconstruction:
    """The pieces of a logged decision that both what-if and explain rebuild from storage."""

    stored_request: Any
    feature_row: Any
    logged_values: dict[str, Any]
    logged_result: WhatIfResult
    payee_view: Any
    stored_score_raw: Any


async def load_logged_reconstruction(
    bank_id: str,
    payment_id: str,
    request: Request,
) -> LoggedReconstruction:
    """WHAT: Rebuilds the logged row, feature values and payee view exactly as the what-if does.

    WHY: The explanation must reuse the same reconstruction as the what-if (one path, not two). This helper
    reads the stored decision and feature row inside one bank-scoped transaction, then reads the payee view
    from Redis exactly as the live path does.

    Args:
        bank_id: The bank asking.
        payment_id: The payment to reconstruct.
        request: The FastAPI request, used to reach app.state.

    Returns:
        The stored request, feature row, logged values, logged result, payee view and stored score.

    Raises:
        ApiError: 404 decision_not_found, 409 no logged feature row, 503 payee risk store.
    """
    require_known_bank(bank_id)

    pool: Any = request.app.state.db_pool
    redis_client: Any = getattr(request.app.state, "redis_client", None)

    stored_request = None
    feature_row = None
    logged_values: dict[str, Any] | None = None
    logged_result = None

    async with pool.acquire() as connection:
        async with bank_scoped_transaction(connection, bank_id) as scoped:
            row = await scoped.fetchrow(
                """
                SELECT request, decision, decision_path, score_raw, score_calibrated, fallback_reason, reason_codes
                FROM bank_decision_requests
                WHERE bank_id = $1 AND payment_id = $2
                LIMIT 1
                """,
                bank_id,
                payment_id,
            )
            if row is None:
                raise ApiError(404, "decision_not_found", "Decision not found")
            stored_request = DecisionRequest.model_validate(orjson.loads(row["request"]))
            feature_row = await read_feature_log_row(scoped, bank_id, payment_id)
            if feature_row is None:
                raise ApiError(409, "no_logged_feature_row", "no logged feature row; what-if unavailable")
            logged_values = feature_values_by_name(feature_row)
            reason_codes_raw = row["reason_codes"]
            if isinstance(reason_codes_raw, (str, bytes)):
                reason_codes = orjson.loads(reason_codes_raw)
            else:
                reason_codes = reason_codes_raw
            logged_result = WhatIfResult(
                decision=row["decision"],
                decision_path=row["decision_path"],
                score_raw=row["score_raw"],
                score_calibrated=row["score_calibrated"],
                fallback_reason=row["fallback_reason"],
                reason_codes=reason_codes,
            )

    if logged_values is None or stored_request is None or feature_row is None or logged_result is None:
        raise RuntimeError("logged reconstruction was not loaded")

    try:
        payee_view = payee_view_for_request(bank_id, stored_request, redis_client)
    except (RedisError, PayeeStoreUnavailableError):
        raise ApiError(503, "payee_risk_store_unavailable", "payee risk store unavailable")

    return LoggedReconstruction(
        stored_request=stored_request,
        feature_row=feature_row,
        logged_values=logged_values,
        logged_result=logged_result,
        payee_view=payee_view,
        stored_score_raw=logged_result.score_raw,
    )


async def execute_what_if(
    bank_id: str,
    payment_id: str,
    body: WhatIfRequest,
    request: Request,
) -> WhatIfResponse:
    """WHAT: Runs the read-only what-if replay and returns both answers.

    WHY: Keeps the router thin. All database reads happen inside one bank-scoped transaction (read-only by
    construction: only SELECTs), and the replay runs afterwards, outside the transaction, on a copy of the
    stored values.

    Args:
        bank_id: The bank asking.
        payment_id: The payment to replay.
        body: The requested changes and the model_unavailable switch.
        request: The FastAPI request, used to reach app.state.

    Returns:
        The logged answer, the replayed answer, the changes applied and the model_unavailable flag.

    Raises:
        ApiError: 404 decision_not_found, 409 no logged feature row, 422 invalid_change, 503 payee risk store.
        HTTPException: 429 when the per-bank replay allowance is exhausted.
    """
    require_known_bank(bank_id)
    check_rate_limit(bank_id)

    scorer: Any = getattr(request.app.state, "payment_scorer", None)
    calibrator: Any = getattr(request.app.state, "payment_calibrator", None)

    reconstruction = await load_logged_reconstruction(bank_id, payment_id, request)
    feature_row = reconstruction.feature_row
    logged_values = reconstruction.logged_values
    logged_result = reconstruction.logged_result
    payee_view = reconstruction.payee_view

    # Validate changes against the stored values, outside the transaction.
    _validate_changes(logged_values, body.changes)

    # Apply changes to a COPY of the stored values.
    replayed_values = dict(logged_values)
    changes_applied: dict[str, WhatIfChange] = {}
    for name, new_value in body.changes.items():
        changes_applied[name] = WhatIfChange.model_validate({"from": logged_values[name], "to": new_value})
        replayed_values[name] = new_value

    scoring_mode = DECISION_SCORING_MODES[bank_id]
    if body.model_unavailable and scoring_mode != "models_with_fallback":
        raise ApiError(
            422,
            "model_unavailable_not_applicable",
            "model_unavailable only applies to a bank that scores with the model",
        )

    if body.model_unavailable:
        verdict: Verdict = rules_verdict(
            payee_view, DECISION_RULES_CONFIG, fallback_reason=FALLBACK_MODEL_ERROR
        )
    elif scoring_mode == "unscored":
        verdict = Verdict(
            action="unscored", path="unscored", raw_score=None, fallback_reason=None, reason_codes=[]
        )
    elif scoring_mode == "rules_only":
        verdict = await decide_payment(
            replayed_values,
            payee_view,
            "rules_only",
            None,
            DECISION_THRESHOLDS,
            DECISION_RULES_CONFIG,
        )
    else:
        # models_with_fallback: mirror the live path's feature-row routing, but without opening stages.
        if feature_row.status == "error":
            verdict = rules_verdict(payee_view, DECISION_RULES_CONFIG, fallback_reason=FEATURE_ERROR)
        elif feature_row.status == "no_watermark":
            verdict = rules_verdict(payee_view, DECISION_RULES_CONFIG, fallback_reason=FEATURE_NO_WATERMARK)
        else:
            null_triggers = [
                name
                for name in ("first_payment_to_payee", "payee_registry_match", "payee_type")
                if replayed_values.get(name) is None
            ]
            if null_triggers:
                verdict = rules_verdict(
                    payee_view, DECISION_RULES_CONFIG, fallback_reason="incomplete_request"
                )
            else:
                verdict = await decide_payment(
                    replayed_values,
                    payee_view,
                    "models_with_fallback",
                    scorer,
                    DECISION_THRESHOLDS,
                    DECISION_RULES_CONFIG,
                )

    _decision_path, score_raw, score_calibrated, fallback_reason, reason_codes = _stored_scoring_fields(
        bank_id, verdict, calibrator if verdict.path == "model" else None
    )

    replayed_result = WhatIfResult(
        decision=verdict.action,
        decision_path=_decision_path,
        score_raw=score_raw,
        score_calibrated=score_calibrated,
        fallback_reason=fallback_reason,
        reason_codes=reason_codes,
    )

    if logged_result is None:
        raise RuntimeError("logged result was not loaded")
    return WhatIfResponse(
        what_if=True,
        logged=logged_result,
        replayed=replayed_result,
        changes_applied=changes_applied,
        model_unavailable=body.model_unavailable,
    )
