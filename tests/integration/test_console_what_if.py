# File: tests/integration/test_console_what_if.py
# Purpose: Proves the read-only what-if replay endpoint and its parity with the live engine.

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any

import asyncpg
import fakeredis
import httpx
import numpy as np
import orjson
import pytest
from fastapi import FastAPI
from fastapi.responses import ORJSONResponse

from api.main import include_console_routes, lifespan
from api.v1 import bank_service
from api.v1.bank_scope import bank_scoped_transaction
from api.v1.console_what_if import _rate_limit_windows
from api.v1.decision_scoring import (
    DECISION_SCORING_MODES,
    decide_for_transaction,
    feature_values_by_name,
)
from api.v1.errors import ApiError, handle_api_error, handle_bank_auth_error
from api.v1.models import DecisionRequest
from api.v1.request_auth import BankAuthError
from core.config import config
from core.event_clock import IST, ManualClock
from decisions.payment_scorer import FALLBACK_MODEL_ERROR
from features.feature_log import (
    canonical_feature_names,
    insert_feature_log_row,
)
from features.registry_screening import FakeRegistryScreener
from tests.integration.test_console_endpoints import create_pool_on_schema
from tests.integration.test_decision_scoring import (
    FakeCalibrator,
    FakePaymentScorer,
    _set_watermarks,
)

pytestmark = pytest.mark.anyio

RUN_ID = "66db9aa439b092ee"
START_TIME = datetime(2026, 10, 28, 12, 0, 0, tzinfo=IST)
EVENT_TIME_STR = "2026-10-28T12:00:00+05:30"
PAYEE_ACCOUNT = "acc_recv_2"
PAYEE_SNAPSHOT_TIME = datetime(2026, 10, 27, 12, 0, 0, tzinfo=IST)
PAYEE_RAW_SCORE = 0.02

console_app = FastAPI(title="PROJECT-ashFALL", default_response_class=ORJSONResponse, lifespan=lifespan)
include_console_routes(console_app)
console_app.add_exception_handler(ApiError, handle_api_error)  # type: ignore[arg-type]
console_app.add_exception_handler(BankAuthError, handle_bank_auth_error)  # type: ignore[arg-type]


def _seed_payee_risk(redis_client: Any, rules_fired: int, raw_score: float = PAYEE_RAW_SCORE) -> None:
    from features.payee_risk_store import write_payee_risk

    write_payee_risk(
        redis_client,
        RUN_ID,
        "bank_0",
        PAYEE_ACCOUNT,
        PAYEE_SNAPSHOT_TIME,
        raw_score,
        rules_fired,
    )


def _decision_payload(payment_id: str) -> dict[str, Any]:
    return {
        "payment_id": payment_id,
        "sender_account_id": "acc_002",
        "receiver_bank_id": "bank_0",
        "receiver_vpa": PAYEE_ACCOUNT,
        "amount_paise": 150000,
        "event_time": EVENT_TIME_STR,
        "channel": "upi_app",
        "payee_type": "person",
    }


async def _compute_row(
    redis_client: Any, clock: Any, request: DecisionRequest, status: str = "ok", null_feature: str | None = None
) -> Any:
    row = await bank_service.compute_decision_features(
        "bank_0",
        request,
        redis_client=redis_client,
        decision_clock=clock,
        feature_logging_enabled=True,
        screener=FakeRegistryScreener(),
    )
    assert row is not None
    if status != "ok":
        row = replace(
            row,
            status=status,
            arrival_cutoff=None,
            watermark_lag_ms=None,
            feature_values={name: None for name in canonical_feature_names()},
            error_type="RuntimeError" if status == "error" else None,
            error_message="boom" if status == "error" else None,
        )
    if null_feature is not None:
        values = feature_values_by_name(row)
        values[null_feature] = None
        row = replace(row, feature_values=values)
    return row


async def _insert_feature_row(connection: asyncpg.Connection, row: Any) -> None:
    await insert_feature_log_row(connection, row)


async def _insert_decision_row(
    connection: asyncpg.Connection,
    bank_id: str,
    payment_id: str,
    request: DecisionRequest,
    verdict: Any,
    calibrator: Any,
) -> None:
    path, raw, cal, fallback, reasons = bank_service._stored_scoring_fields(
        bank_id, verdict, calibrator if verdict.path == "model" else None
    )
    request_json = orjson.dumps(request.model_dump(mode="json")).decode("utf-8")
    mode = bank_service.get_bank_mode(bank_id)
    reason_codes_json = None if reasons is None else orjson.dumps(reasons).decode("utf-8")
    await connection.execute(
        """
        INSERT INTO bank_decision_requests (
            bank_id, payment_id, request, decision, mode,
            decision_path, score_raw, score_calibrated, fallback_reason, reason_codes
        )
        VALUES ($1, $2, $3::jsonb, $4, $5, $6, $7, $8, $9, $10::jsonb)
        """,
        bank_id,
        payment_id,
        request_json,
        verdict.action,
        mode,
        path,
        raw,
        cal,
        fallback,
        reason_codes_json,
    )


async def _fetch_feature_row(connection: asyncpg.Connection, bank_id: str, payment_id: str) -> dict[str, Any]:
    async with bank_scoped_transaction(connection, bank_id) as scoped:
        row = await scoped.fetchrow(
            """
            SELECT bank_id, payment_id, run_id, account_id, decision_time, decided_at,
                   arrival_cutoff, watermark_lag_ms, status, feature_set_version,
                   feature_names_sha256, feature_values, error_type, error_message,
                   missing_request_fields, registry_answers, created_at
            FROM feature_log
            WHERE bank_id = $1 AND payment_id = $2
            ORDER BY decision_time DESC
            LIMIT 1
            """,
            bank_id,
            payment_id,
        )
    assert row is not None
    return dict(row)


async def _counts(connection: asyncpg.Connection) -> dict[str, int]:
    counts: dict[str, int] = {}
    for table in ("bank_decision_requests", "feature_log", "labels", "transactions"):
        counts[table] = await connection.fetchval(f"SELECT COUNT(*) FROM {table}")
    return counts


async def _post_what_if(payment_id: str, changes: dict[str, Any], model_unavailable: bool = False) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=console_app), base_url="http://test") as client:
        return await client.post(
            f"/v1/console/bank_0/decisions/{payment_id}/what-if",
            json={"changes": changes, "model_unavailable": model_unavailable},
        )


@pytest.fixture
async def env(isolated_schema, monkeypatch: pytest.MonkeyPatch):
    connection, schema_name = isolated_schema
    await connection.execute("SELECT create_feature_log_partition($1::date)", START_TIME.date())

    pool = await create_pool_on_schema(schema_name)
    monkeypatch.setattr(
        config, "dpip_participant_key", __import__("pydantic").SecretStr("test_dpip_key_32_bytes_long_000!")
    )
    real_compute_row = bank_service.compute_decision_row

    def compute_row_with_registry(**kwargs: Any) -> Any:
        if kwargs.get("screener") is None:
            kwargs["screener"] = FakeRegistryScreener()
        return real_compute_row(**kwargs)

    monkeypatch.setattr(bank_service, "compute_decision_row", compute_row_with_registry)

    for bank_id in ("bank_0", "bank_1"):
        monkeypatch.setitem(DECISION_SCORING_MODES, bank_id, "unscored")

    redis_client = fakeredis.FakeRedis()
    clock = ManualClock(START_TIME)
    _set_watermarks(redis_client, "bank_0", START_TIME.astimezone(timezone.utc) + timedelta(hours=1))
    _set_watermarks(redis_client, "bank_1", START_TIME.astimezone(timezone.utc) + timedelta(hours=1))

    saved: dict[str, Any] = {}
    for name in ("db_pool", "redis_client", "payment_scorer", "payment_calibrator"):
        if hasattr(console_app.state, name):
            saved[name] = getattr(console_app.state, name)
    console_app.state.db_pool = pool
    console_app.state.redis_client = redis_client
    console_app.state.payment_scorer = FakePaymentScorer(raw_score=0.5)
    console_app.state.payment_calibrator = FakeCalibrator()

    try:
        yield {
            "connection": connection,
            "pool": pool,
            "clock": clock,
            "redis_client": redis_client,
            "schema_name": schema_name,
        }
    finally:
        for name in ("db_pool", "redis_client", "payment_scorer", "payment_calibrator"):
            if name in saved:
                setattr(console_app.state, name, saved[name])
            elif hasattr(console_app.state, name):
                delattr(console_app.state, name)
        await pool.close()


async def test_no_changes_replay_matches_logged(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(DECISION_SCORING_MODES, "bank_0", "models_with_fallback")
    redis = env["redis_client"]
    clock = env["clock"]
    scorer = FakePaymentScorer(raw_score=0.5)
    calibrator = FakeCalibrator()
    console_app.state.payment_scorer = scorer
    console_app.state.payment_calibrator = calibrator
    _seed_payee_risk(redis, 0)

    payment_id = f"{RUN_ID}-whatif-nochange"
    payload = _decision_payload(payment_id)
    request = DecisionRequest.model_validate(payload)
    row = await _compute_row(redis, clock, request)
    await _insert_feature_row(env["connection"], row)
    verdict = await decide_for_transaction(
        bank_id="bank_0", request=request, feature_row=row, redis_client=redis, scorer=scorer
    )
    await _insert_decision_row(env["connection"], "bank_0", payment_id, request, verdict, calibrator)

    response = await _post_what_if(payment_id, {})
    assert response.status_code == 200
    body = response.json()
    assert body["replayed"]["decision"] == body["logged"]["decision"]
    assert body["replayed"]["decision_path"] == body["logged"]["decision_path"]
    assert body["replayed"]["score_raw"] == body["logged"]["score_raw"]
    assert body["replayed"]["score_calibrated"] == body["logged"]["score_calibrated"]
    assert body["replayed"]["fallback_reason"] == body["logged"]["fallback_reason"]
    assert body["replayed"]["reason_codes"] == body["logged"]["reason_codes"]


async def test_one_change_reaches_scorer_and_feature_row_unchanged(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(DECISION_SCORING_MODES, "bank_0", "models_with_fallback")
    redis = env["redis_client"]
    clock = env["clock"]
    scorer = FakePaymentScorer(raw_score=0.5)
    calibrator = FakeCalibrator()
    console_app.state.payment_scorer = scorer
    console_app.state.payment_calibrator = calibrator
    _seed_payee_risk(redis, 0)

    payment_id = f"{RUN_ID}-whatif-change"
    payload = _decision_payload(payment_id)
    request = DecisionRequest.model_validate(payload)
    feature_name = "current_balance_paise"
    row = await _compute_row(redis, clock, request)
    values = feature_values_by_name(row)
    values[feature_name] = 1000
    row = replace(row, feature_values=values)
    await _insert_feature_row(env["connection"], row)
    verdict = await decide_for_transaction(
        bank_id="bank_0", request=request, feature_row=row, redis_client=redis, scorer=scorer
    )
    await _insert_decision_row(env["connection"], "bank_0", payment_id, request, verdict, calibrator)

    before = await _fetch_feature_row(env["connection"], "bank_0", payment_id)
    spy = type("SpyScorer", (), {})()
    spy.feature_names = scorer.feature_names
    spy.categorical_encodings = scorer.categorical_encodings
    spy.matrix = None
    spy.calls = 0

    async def score(matrix: Any) -> list[float]:
        spy.matrix = np.array(matrix)
        spy.calls += 1
        return [0.7]

    spy.score = score  # type: ignore[assignment]
    console_app.state.payment_scorer = spy

    response = await _post_what_if(payment_id, {feature_name: 2000})
    assert response.status_code == 200
    body = response.json()
    assert body["changes_applied"][feature_name]["from"] == 1000
    assert body["changes_applied"][feature_name]["to"] == 2000

    idx = list(spy.feature_names).index(feature_name)
    assert spy.calls == 1
    assert spy.matrix is not None
    assert spy.matrix[0, idx] == 2000

    after = await _fetch_feature_row(env["connection"], "bank_0", payment_id)
    assert before == after


async def test_model_unavailable(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    redis = env["redis_client"]
    clock = env["clock"]
    scorer = FakePaymentScorer(raw_score=0.5)
    calibrator = FakeCalibrator()

    # models_with_fallback bank -> rules path with model_error.
    monkeypatch.setitem(DECISION_SCORING_MODES, "bank_0", "models_with_fallback")
    console_app.state.payment_scorer = scorer
    console_app.state.payment_calibrator = calibrator
    _seed_payee_risk(redis, 0)
    payment_id = f"{RUN_ID}-whatif-modelunavail"
    payload = _decision_payload(payment_id)
    request = DecisionRequest.model_validate(payload)
    row = await _compute_row(redis, clock, request)
    await _insert_feature_row(env["connection"], row)
    verdict = await decide_for_transaction(
        bank_id="bank_0", request=request, feature_row=row, redis_client=redis, scorer=scorer
    )
    await _insert_decision_row(env["connection"], "bank_0", payment_id, request, verdict, calibrator)

    response = await _post_what_if(payment_id, {}, model_unavailable=True)
    assert response.status_code == 200
    body = response.json()
    assert body["replayed"]["decision_path"] == "rules"
    assert body["replayed"]["fallback_reason"] == FALLBACK_MODEL_ERROR
    assert body["model_unavailable"] is True

    # unscored bank -> 422.
    monkeypatch.setitem(DECISION_SCORING_MODES, "bank_0", "unscored")
    payment_id2 = f"{RUN_ID}-whatif-modelunavail-unscored"
    payload2 = _decision_payload(payment_id2)
    request2 = DecisionRequest.model_validate(payload2)
    row2 = await _compute_row(redis, clock, request2)
    await _insert_feature_row(env["connection"], row2)
    await _insert_decision_row(
        env["connection"], "bank_0", payment_id2, request2,
        __import__("decisions.payment_scorer", fromlist=["Verdict"]).Verdict(
            action="unscored", path="unscored", raw_score=None, fallback_reason=None, reason_codes=[]
        ),
        None,
    )
    response2 = await _post_what_if(payment_id2, {}, model_unavailable=True)
    assert response2.status_code == 422
    assert "model_unavailable only applies to a bank that scores with the model" in response2.json()["error"]["message"]

    # rules_only bank -> 422.
    monkeypatch.setitem(DECISION_SCORING_MODES, "bank_0", "rules_only")
    payment_id3 = f"{RUN_ID}-whatif-modelunavail-rules"
    payload3 = _decision_payload(payment_id3)
    request3 = DecisionRequest.model_validate(payload3)
    row3 = await _compute_row(redis, clock, request3)
    await _insert_feature_row(env["connection"], row3)
    verdict3 = await decide_for_transaction(
        bank_id="bank_0", request=request3, feature_row=row3, redis_client=redis, scorer=None
    )
    await _insert_decision_row(env["connection"], "bank_0", payment_id3, request3, verdict3, None)
    response3 = await _post_what_if(payment_id3, {}, model_unavailable=True)
    assert response3.status_code == 422
    assert "model_unavailable only applies to a bank that scores with the model" in response3.json()["error"]["message"]


async def test_row_counts_unchanged(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(DECISION_SCORING_MODES, "bank_0", "models_with_fallback")
    redis = env["redis_client"]
    clock = env["clock"]
    scorer = FakePaymentScorer(raw_score=0.5)
    calibrator = FakeCalibrator()
    console_app.state.payment_scorer = scorer
    console_app.state.payment_calibrator = calibrator
    _seed_payee_risk(redis, 0)

    payment_id = f"{RUN_ID}-whatif-counts"
    payload = _decision_payload(payment_id)
    request = DecisionRequest.model_validate(payload)
    row = await _compute_row(redis, clock, request)
    values = feature_values_by_name(row)
    values["current_balance_paise"] = 1000
    row = replace(row, feature_values=values)
    await _insert_feature_row(env["connection"], row)
    verdict = await decide_for_transaction(
        bank_id="bank_0", request=request, feature_row=row, redis_client=redis, scorer=scorer
    )
    await _insert_decision_row(env["connection"], "bank_0", payment_id, request, verdict, calibrator)

    before = await _counts(env["connection"])
    assert (await _post_what_if(payment_id, {})).status_code == 200
    assert (await _post_what_if(payment_id, {"current_balance_paise": 999})).status_code == 200
    assert (await _post_what_if(payment_id, {}, model_unavailable=True)).status_code == 200
    after = await _counts(env["connection"])
    assert before == after


async def test_invalid_changes_are_422_naming_feature(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(DECISION_SCORING_MODES, "bank_0", "models_with_fallback")
    redis = env["redis_client"]
    clock = env["clock"]
    scorer = FakePaymentScorer(raw_score=0.5)
    calibrator = FakeCalibrator()
    console_app.state.payment_scorer = scorer
    console_app.state.payment_calibrator = calibrator
    _seed_payee_risk(redis, 0)

    payment_id = f"{RUN_ID}-whatif-invalid"
    payload = _decision_payload(payment_id)
    request = DecisionRequest.model_validate(payload)
    row = await _compute_row(redis, clock, request)
    values = feature_values_by_name(row)
    values["current_balance_paise"] = 1000
    row = replace(row, feature_values=values)
    await _insert_feature_row(env["connection"], row)
    verdict = await decide_for_transaction(
        bank_id="bank_0", request=request, feature_row=row, redis_client=redis, scorer=scorer
    )
    await _insert_decision_row(env["connection"], "bank_0", payment_id, request, verdict, calibrator)

    cases = [
        ({"not_a_feature": 1}, "not_a_feature"),
        ({"payee_risk": 0.1}, "payee_risk"),
        ({"current_balance_paise": True}, "current_balance_paise"),
        ({"current_balance_paise": None}, "current_balance_paise"),
    ]
    for changes, name in cases:
        response = await _post_what_if(payment_id, changes)
        assert response.status_code == 422, changes
        assert name in response.json()["error"]["message"], changes


async def test_cross_bank_no_feature_row_and_redis(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(DECISION_SCORING_MODES, "bank_1", "unscored")
    redis = env["redis_client"]
    clock = env["clock"]

    # bank_1 owns the payment and feature row.
    payment_id = f"{RUN_ID}-whatif-bank1"
    payload = _decision_payload(payment_id)
    payload["receiver_bank_id"] = "bank_1"
    request = DecisionRequest.model_validate(payload)
    # Insert bank_1 decision row manually without feature row.
    request_json = orjson.dumps(request.model_dump(mode="json")).decode("utf-8")
    await env["connection"].execute(
        """
        INSERT INTO bank_decision_requests (bank_id, payment_id, request, decision, mode)
        VALUES ($1, $2, $3::jsonb, 'unscored', 'shadow')
        """,
        "bank_1",
        payment_id,
        request_json,
    )
    # feature row for bank_1
    row = await bank_service.compute_decision_features(
        "bank_1",
        request,
        redis_client=redis,
        decision_clock=clock,
        feature_logging_enabled=True,
        screener=FakeRegistryScreener(),
    )
    assert row is not None
    await insert_feature_log_row(env["connection"], row)

    # bank_0 asking about bank_1's payment -> 404.
    response = await _post_what_if(payment_id, {})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "decision_not_found"

    # no feature row -> 409.
    payment_id2 = f"{RUN_ID}-whatif-nofeature"
    payload2 = _decision_payload(payment_id2)
    request2 = DecisionRequest.model_validate(payload2)
    request_json2 = orjson.dumps(request2.model_dump(mode="json")).decode("utf-8")
    await env["connection"].execute(
        """
        INSERT INTO bank_decision_requests (bank_id, payment_id, request, decision, mode)
        VALUES ($1, $2, $3::jsonb, 'unscored', 'shadow')
        """,
        "bank_0",
        payment_id2,
        request_json2,
    )
    response2 = await _post_what_if(payment_id2, {})
    assert response2.status_code == 409
    assert response2.json()["error"]["code"] == "no_logged_feature_row"

    # Redis unavailable -> 503.
    payment_id3 = f"{RUN_ID}-whatif-redis"
    payload3 = _decision_payload(payment_id3)
    request3 = DecisionRequest.model_validate(payload3)
    row3 = await _compute_row(redis, clock, request3)
    await _insert_feature_row(env["connection"], row3)
    verdict3 = await decide_for_transaction(
        bank_id="bank_0", request=request3, feature_row=row3, redis_client=redis, scorer=None
    )
    await _insert_decision_row(env["connection"], "bank_0", payment_id3, request3, verdict3, None)
    saved_redis = console_app.state.redis_client
    console_app.state.redis_client = None
    try:
        response3 = await _post_what_if(payment_id3, {})
        assert response3.status_code == 503
        assert response3.json()["error"]["code"] == "payee_risk_store_unavailable"
    finally:
        console_app.state.redis_client = saved_redis


async def test_rate_limit_429(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(DECISION_SCORING_MODES, "bank_0", "models_with_fallback")
    redis = env["redis_client"]
    clock = env["clock"]
    scorer = FakePaymentScorer(raw_score=0.5)
    calibrator = FakeCalibrator()
    console_app.state.payment_scorer = scorer
    console_app.state.payment_calibrator = calibrator
    _seed_payee_risk(redis, 0)

    payment_id = f"{RUN_ID}-whatif-ratelimit"
    payload = _decision_payload(payment_id)
    request = DecisionRequest.model_validate(payload)
    row = await _compute_row(redis, clock, request)
    await _insert_feature_row(env["connection"], row)
    verdict = await decide_for_transaction(
        bank_id="bank_0", request=request, feature_row=row, redis_client=redis, scorer=scorer
    )
    await _insert_decision_row(env["connection"], "bank_0", payment_id, request, verdict, calibrator)

    _rate_limit_windows.clear()
    fixed = 1000.0
    monkeypatch.setattr("api.v1.console_what_if._rate_limit_now", lambda: fixed)

    for _ in range(60):
        response = await _post_what_if(payment_id, {})
        assert response.status_code == 200
    response = await _post_what_if(payment_id, {})
    assert response.status_code == 429
    assert "Retry-After" in response.headers


async def test_parity_with_live_engine(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(DECISION_SCORING_MODES, "bank_0", "models_with_fallback")
    redis = env["redis_client"]
    clock = env["clock"]
    scorer = FakePaymentScorer(raw_score=0.5)
    calibrator = FakeCalibrator()
    console_app.state.payment_scorer = scorer
    console_app.state.payment_calibrator = calibrator
    _seed_payee_risk(redis, 0)

    cases = [
        ("status_ok", "ok", None),
        ("status_error", "error", None),
        ("status_no_watermark", "no_watermark", None),
        ("null_first_payment", "ok", "first_payment_to_payee"),
        ("null_payee_registry_match", "ok", "payee_registry_match"),
        ("null_payee_type", "ok", "payee_type"),
    ]
    for label, status, null_feature in cases:
        payment_id = f"{RUN_ID}-whatif-parity-{label}"
        payload = _decision_payload(payment_id)
        request = DecisionRequest.model_validate(payload)
        row = await _compute_row(redis, clock, request, status=status, null_feature=null_feature)
        await _insert_feature_row(env["connection"], row)
        live_verdict = await decide_for_transaction(
            bank_id="bank_0", request=request, feature_row=row, redis_client=redis, scorer=scorer
        )
        await _insert_decision_row(env["connection"], "bank_0", payment_id, request, live_verdict, calibrator)

        exp_path, exp_raw, exp_cal, exp_fallback, exp_reasons = bank_service._stored_scoring_fields(
            "bank_0", live_verdict, calibrator if live_verdict.path == "model" else None
        )

        response = await _post_what_if(payment_id, {})
        assert response.status_code == 200, label
        body = response.json()
        assert body["replayed"]["decision"] == live_verdict.action, label
        assert body["replayed"]["decision_path"] == exp_path, label
        assert body["replayed"]["score_raw"] == exp_raw, label
        assert body["replayed"]["score_calibrated"] == exp_cal, label
        assert body["replayed"]["fallback_reason"] == exp_fallback, label
        assert body["replayed"]["reason_codes"] == exp_reasons, label
        assert body["logged"]["decision"] == live_verdict.action, label
        assert body["logged"]["decision_path"] == exp_path, label
