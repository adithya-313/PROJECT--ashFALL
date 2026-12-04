# File: tests/integration/test_console_explain.py
# Purpose: Proves the explain endpoint's startup check, self-check and error paths.

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import asyncpg
import fakeredis
import fastapi
import httpx
import numpy as np
import orjson
import pytest
import xgboost as xgb
from fastapi.responses import ORJSONResponse

from api.main import app as shared_app
from api.main import include_console_routes, lifespan
from api.v1 import console_explain, console_service
from api.v1.bank_scope import load_known_banks
from api.v1.decision_scoring import DECISION_SCORING_MODES
from api.v1.errors import ApiError, handle_api_error, handle_bank_auth_error
from api.v1.request_auth import BankAuthError
from core.event_clock import IST
from tests.integration.conftest import get_test_database_url
from tests.integration.test_console_endpoints import insert_decision, insert_feature_row

pytestmark = pytest.mark.anyio

console_app = fastapi.FastAPI(title="PROJECT-ashFALL", default_response_class=ORJSONResponse, lifespan=lifespan)
include_console_routes(console_app)
console_app.add_exception_handler(ApiError, handle_api_error)  # type: ignore[arg-type]
console_app.add_exception_handler(BankAuthError, handle_bank_auth_error)  # type: ignore[arg-type]


async def create_pool_on_schema(schema_name: str) -> asyncpg.Pool:
    last_error: BaseException | None = None
    for _ in range(4):
        try:
            return await asyncpg.create_pool(
                dsn=get_test_database_url(),
                min_size=1,
                max_size=3,
                server_settings={"search_path": schema_name},
            )
        except (OSError, asyncio.TimeoutError, asyncpg.PostgresError) as error:
            last_error = error
            await asyncio.sleep(1.0)
    raise AssertionError(f"could not open a pool on schema {schema_name}: {last_error!r}")


@pytest.fixture
async def env(isolated_schema, monkeypatch: pytest.MonkeyPatch):
    connection, schema_name = isolated_schema
    pool = await create_pool_on_schema(schema_name)
    saved = {}
    for name in ("db_pool", "redis_client", "payment_scorer", "payment_calibrator"):
        if hasattr(console_app.state, name):
            saved[name] = getattr(console_app.state, name)

    redis_client = fakeredis.FakeRedis()
    console_app.state.db_pool = pool
    console_app.state.redis_client = redis_client
    # Fake scorer whose feature_names leave one mapped switch out.
    from tests.integration.test_console_what_if import FakePaymentScorer, FakeCalibrator

    console_app.state.payment_scorer = FakePaymentScorer(raw_score=0.5)
    console_app.state.payment_calibrator = FakeCalibrator()

    try:
        yield {"connection": connection, "pool": pool, "redis_client": redis_client}
    finally:
        for name in ("db_pool", "redis_client", "payment_scorer", "payment_calibrator"):
            if name in saved:
                setattr(console_app.state, name, saved[name])
            elif hasattr(console_app.state, name):
                delattr(console_app.state, name)
        await pool.close()


async def get(env, path):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=console_app), base_url="http://test") as client:
        return await client.post(path) if path.endswith("explain") else await client.get(path)


def _make_booster_and_card(tmp_path: Path, tamper: bool = False, missing: bool = False):
    rng = np.random.default_rng(42)
    X = rng.random((40, 4))
    y = (X[:, 0] > 0.5).astype(int)
    dtrain = xgb.DMatrix(X, label=y)
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 2, "seed": 1}, dtrain, num_boost_round=5)
    booster_path = tmp_path / "booster.json"
    booster.save_model(str(booster_path))
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"fake-onnx-bytes")
    if tamper:
        data = bytearray(booster_path.read_bytes())
        data[0] ^= 1
        booster_path.write_bytes(data)
    if missing:
        booster_path.unlink()

    card = {
        "data": {
            "frozen_model": {"sha256": hashlib.sha256((tmp_path / "booster.json").read_bytes() if (tmp_path / "booster.json").exists() else b"").hexdigest() if not missing else "0" * 64},
            "onnx": {"sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest()},
        }
    }
    # For tamper case, card hash must be the ORIGINAL (untampered) hash. Recompute from a saved original copy.
    card_path = tmp_path / "card.json"
    card_path.write_text(json.dumps(card))
    return booster_path, onnx_path, card_path


@pytest.mark.ml
def test_tampered_booster_disables_explanations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(42)
    X = rng.random((40, 4))
    y = (X[:, 0] > 0.5).astype(int)
    dtrain = xgb.DMatrix(X, label=y)
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 2, "seed": 1}, dtrain, num_boost_round=5)
    booster_path = tmp_path / "booster.json"
    booster.save_model(str(booster_path))
    original_hash = hashlib.sha256(booster_path.read_bytes()).hexdigest()
    # tamper
    data = bytearray(booster_path.read_bytes())
    data[0] ^= 1
    booster_path.write_bytes(data)
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"fake-onnx-bytes")
    onnx_hash = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    card_path = tmp_path / "card.json"
    card_path.write_text(json.dumps({"data": {"frozen_model": {"sha256": original_hash}, "onnx": {"sha256": onnx_hash}}}))

    monkeypatch.setattr(console_explain, "BOOSTER_PATH", booster_path)
    monkeypatch.setattr(console_explain, "ONNX_PATH", onnx_path)
    monkeypatch.setattr(console_explain, "MODEL_CARD_PATH", card_path)
    console_explain.init_explanations()
    status = console_explain.get_explanation_status()
    assert status["enabled"] is False
    assert status["reason"] == "model file does not match the Level 18 model card"


@pytest.mark.ml
def test_missing_booster_disables_explanations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"fake-onnx-bytes")
    onnx_hash = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    missing_booster = tmp_path / "no_booster.json"
    card_path = tmp_path / "card.json"
    card_path.write_text(json.dumps({"data": {"frozen_model": {"sha256": "0" * 64}, "onnx": {"sha256": onnx_hash}}}))
    monkeypatch.setattr(console_explain, "BOOSTER_PATH", missing_booster)
    monkeypatch.setattr(console_explain, "ONNX_PATH", onnx_path)
    monkeypatch.setattr(console_explain, "MODEL_CARD_PATH", card_path)
    console_explain.init_explanations()
    status = console_explain.get_explanation_status()
    assert status["enabled"] is False
    assert status["reason"] == "model file not available"


@pytest.mark.ml
async def test_explain_returns_reason_when_disabled(env, tmp_path, monkeypatch):
    # disable explanations
    missing = tmp_path / "nope.json"
    monkeypatch.setattr(console_explain, "BOOSTER_PATH", missing)
    monkeypatch.setattr(console_explain, "MODEL_CARD_PATH", tmp_path / "card.json")
    (tmp_path / "card.json").write_text(json.dumps({"data": {}}))
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"x")
    monkeypatch.setattr(console_explain, "ONNX_PATH", onnx)
    console_explain.init_explanations()
    response = await _post(env, "/v1/console/bank_0/decisions/pmt_1/explain")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is False
    assert body["reason"] == "Level 18 model card not available or missing the model hashes"


async def _post(env, path):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=console_app), base_url="http://test") as client:
        return await client.post(path)


@pytest.mark.ml
async def test_rules_decision_returns_409(env):
    console_explain.init_explanations()
    connection = env["connection"]
    await insert_decision(connection, "bank_0", "66db9aa439b092ee-pmtrules", decision="hold", decision_path="rules", receiver_vpa=None)
    await insert_feature_row(connection, "bank_0", "66db9aa439b092ee-pmtrules", None, [0.0] * 53)
    response = await _post(env, "/v1/console/bank_0/decisions/66db9aa439b092ee-pmtrules/explain")
    assert response.status_code == 409


@pytest.mark.ml
async def test_unscored_decision_returns_409(env):
    console_explain.init_explanations()
    connection = env["connection"]
    await insert_decision(connection, "bank_0", "66db9aa439b092ee-pmtunscored", decision="unscored", decision_path="unscored", receiver_vpa=None)
    await insert_feature_row(connection, "bank_0", "66db9aa439b092ee-pmtunscored", None, [0.0] * 53)
    response = await _post(env, "/v1/console/bank_0/decisions/66db9aa439b092ee-pmtunscored/explain")
    assert response.status_code == 409


@pytest.mark.ml
async def test_cross_bank_returns_404(env):
    console_explain.init_explanations()
    connection = env["connection"]
    await insert_decision(connection, "bank_1", "66db9aa439b092ee-pmtb1", decision="hold", decision_path="model", receiver_vpa=None)
    await insert_feature_row(connection, "bank_1", "66db9aa439b092ee-pmtb1", None, [0.0] * 53)
    response = await _post(env, "/v1/console/bank_0/decisions/66db9aa439b092ee-pmtb1/explain")
    assert response.status_code == 404

@pytest.mark.ml
async def test_altered_feature_returns_unavailable_with_both_numbers(env):
    console_explain.init_explanations()
    # Seed a logged row whose stored score matches the real booster, then alter one feature value.
    import numpy as np
    import xgboost as xgb
    import yaml as _y
    import orjson
    import datetime as _dt

    from decisions.payment_scorer import _payment_row_table
    from decisions.payment_encoding import build_matrix
    from features.payee_risk_store import write_payee_risk
    from features.feature_log import canonical_feature_names

    booster = xgb.Booster()
    booster.load_model("runs/full/payment_model_v2/C1/frozen_model.json")
    feature_names = _y.safe_load(open("config/mule_payment_feature_order.yaml"))["features"]

    class _S:
        def __init__(self):
            self.feature_names = feature_names
            self.categorical_encodings = {}

    saved_scorer = getattr(console_app.state, "payment_scorer", None)
    console_app.state.payment_scorer = _S()

    canonical = list(canonical_feature_names())
    values = [0.0] * len(canonical)
    for idx, name in enumerate(canonical):
        if name in ("account_type", "payee_type"):
            values[idx] = None

    run_id = "66db9aa439b092ee"
    payee_raw = 0.02
    write_payee_risk(env["redis_client"], run_id, "bank_0", "acc_recv_2",
                     _dt.datetime(2026, 10, 27, 12, 0, 0, tzinfo=IST), payee_raw, 0)

    connection = env["connection"]
    now = _dt.datetime.now(_dt.timezone.utc)
    await connection.execute(
        """
        INSERT INTO feature_log (
            bank_id, payment_id, run_id, account_id, decision_time, decided_at,
            arrival_cutoff, watermark_lag_ms, status, feature_set_version,
            feature_names_sha256, feature_values, missing_request_fields, registry_answers, stage_times_ms
        )
        VALUES ($1, $2, $3, $4, $5, $5, $5, 0, 'ok', 'm1', $6, $7::jsonb, '{}', '[]'::jsonb, NULL)
        """,
        "bank_0", "66db9aa439b092ee-pmtalt2", run_id, "acc_002", now, "sha", orjson.dumps(values).decode(),
    )
    # alter one feature value
    altered = [999.0 if v is not None else None for v in values]
    await connection.execute(
        "UPDATE feature_log SET feature_values = $1::jsonb WHERE bank_id=$2 AND payment_id=$3",
        orjson.dumps(altered).decode(), "bank_0", "66db9aa439b092ee-pmtalt2",
    )

    payee_view = __import__("types").SimpleNamespace(raw_score=payee_raw)
    table = _payment_row_table(dict(zip(canonical, values)), payee_view, feature_names)
    matrix = build_matrix(table, feature_names, {})
    pred = float(booster.predict(__import__("xgboost").DMatrix(matrix))[0])

    req = {"payment_id": "66db9aa439b092ee-pmtalt2", "sender_account_id": "acc_002", "receiver_bank_id": "bank_0",
           "receiver_vpa": "acc_recv_2", "amount_paise": 150000, "event_time": "2026-10-28T12:00:00+05:30",
           "channel": "upi_app", "payee_type": "person"}
    await connection.execute(
        """
        INSERT INTO bank_decision_requests (
            bank_id, payment_id, request, decision, mode,
            decision_path, score_raw, score_calibrated, fallback_reason, reason_codes
        )
        VALUES ($1, $2, $3::jsonb, $4, 'shadow', $5, $6, $7, NULL, '[]'::jsonb)
        """,
        "bank_0", "66db9aa439b092ee-pmtalt2", orjson.dumps(req).decode(), "hold", "model", pred, pred,
    )

    response = await _post(env, "/v1/console/bank_0/decisions/66db9aa439b092ee-pmtalt2/explain")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is False
    assert body.get("contributions") is None
    assert body["recomputed"] is not None
    assert body["stored"] is not None
    console_app.state.payment_scorer = saved_scorer


@pytest.mark.needs_dvc
@pytest.mark.ml
async def test_real_booster_explains(env):
    console_explain.init_explanations()
    import numpy as np
    from decisions.payment_scorer import _payment_row_table
    from decisions.payment_encoding import build_matrix
    from features.payee_risk_store import write_payee_risk

    booster_path = Path("runs/full/payment_model_v2/C1/frozen_model.json")
    assert booster_path.is_file(), "real booster missing"
    import xgboost as xgb

    booster = xgb.Booster()
    booster.load_model(str(booster_path))
    import yaml as _y
    feature_names = _y.safe_load(open("config/mule_payment_feature_order.yaml"))["features"]
    assert len(feature_names) == 54

    # Use real scorer feature_names? The endpoint uses request.app.state.payment_scorer.
    # Set a scorer whose feature_names match the booster.
    class _Scorer:
        def __init__(self):
            self.feature_names = feature_names
            self.categorical_encodings = {}

    env["pool"]  # ensure
    scorer = _Scorer()
    saved_scorer = getattr(console_app.state, "payment_scorer", None)
    console_app.state.payment_scorer = scorer

    # payee risk
    run_id = "66db9aa439b092ee"
    payee_raw = 0.02
    write_payee_risk(
        env["redis_client"], run_id, "bank_0", "acc_recv_2", __import__("datetime").datetime(2026, 10, 27, 12, 0, 0, tzinfo=IST), payee_raw, 0
    )

    # feature values: zeros for all canonical features (53) -> feature_values list length 53
    from features.feature_log import canonical_feature_names

    canonical = list(canonical_feature_names())
    values = [0.0] * len(canonical)
    for idx, name in enumerate(canonical):
        if name in ("account_type", "payee_type"):
            values[idx] = None
    # payee_risk handled separately; not in canonical values list

    connection = env["connection"]
    # seed feature_log row with feature_values zeros
    now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
    import orjson as _o

    await connection.execute(
        """
        INSERT INTO feature_log (
            bank_id, payment_id, run_id, account_id, decision_time, decided_at,
            arrival_cutoff, watermark_lag_ms, status, feature_set_version,
            feature_names_sha256, feature_values, missing_request_fields, registry_answers, stage_times_ms
        )
        VALUES ($1, $2, $3, $4, $5, $5, $5, 0, 'ok', 'm1', $6, $7::jsonb, '{}', '[]'::jsonb, NULL)
        """,
        "bank_0",
        "66db9aa439b092ee-pmtreal",
        run_id,
        "acc_002",
        now,
        "sha256-not-checked",
        _o.dumps(values).decode(),
    )

    # build matrix and prediction
    from types import SimpleNamespace

    payee_view = SimpleNamespace(raw_score=payee_raw)
    table = _payment_row_table(dict(zip(canonical, values)), payee_view, feature_names)
    matrix = build_matrix(table, feature_names, {})
    pred = float(booster.predict(xgb.DMatrix(matrix))[0])

    # seed decision row
    import orjson

    req = {
        "payment_id": "66db9aa439b092ee-pmtreal",
        "sender_account_id": "acc_002",
        "receiver_bank_id": "bank_0",
        "receiver_vpa": "acc_recv_2",
        "amount_paise": 150000,
        "event_time": "2026-10-28T12:00:00+05:30",
        "channel": "upi_app",
        "payee_type": "person",
    }
    await connection.execute(
        """
        INSERT INTO bank_decision_requests (
            bank_id, payment_id, request, decision, mode,
            decision_path, score_raw, score_calibrated, fallback_reason, reason_codes
        )
        VALUES ($1, $2, $3::jsonb, $4, 'shadow', $5, $6, $7, NULL, '[]'::jsonb)
        """,
        "bank_0",
        "66db9aa439b092ee-pmtreal",
        orjson.dumps(req).decode(),
        "hold",
        "model",
        pred,
        pred,
    )

    response = await _post(env, "/v1/console/bank_0/decisions/66db9aa439b092ee-pmtreal/explain")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["available"] is True
    assert body["abs_diff"] < 1e-5
    bias = body["bias"]
    total = bias + sum(c["contribution"] for c in body["contributions"])
    # booster margin = logit(pred); check recomputed equals stored
    assert abs(body["recomputed"] - body["stored"]) < 1e-5
    # restore scorer
    console_app.state.payment_scorer = saved_scorer
    print("ABS_DIFF", body["abs_diff"])


@pytest.mark.ml
def test_model_card_missing_or_incomplete_disables_explanations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # (e) model card file missing -> off, with the new reason.
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"fake-onnx-bytes")
    booster_path = tmp_path / "booster.json"
    booster_path.write_bytes(b"{}")
    missing_card = tmp_path / "no_card.json"

    monkeypatch.setattr(console_explain, "BOOSTER_PATH", booster_path)
    monkeypatch.setattr(console_explain, "ONNX_PATH", onnx_path)
    monkeypatch.setattr(console_explain, "MODEL_CARD_PATH", missing_card)
    console_explain.init_explanations()
    status = console_explain.get_explanation_status()
    assert status["enabled"] is False
    assert status["reason"] == "Level 18 model card not available or missing the model hashes"

    # (e) card present but without data.onnx.sha256 -> off, same reason.
    card_path = tmp_path / "card.json"
    card_path.write_text(json.dumps({"data": {"frozen_model": {"sha256": "0" * 64}}}))
    monkeypatch.setattr(console_explain, "MODEL_CARD_PATH", card_path)
    console_explain.init_explanations()
    status = console_explain.get_explanation_status()
    assert status["enabled"] is False
    assert status["reason"] == "Level 18 model card not available or missing the model hashes"


@pytest.mark.needs_dvc
@pytest.mark.ml
async def test_in_memory_booster_survives_disk_change(env):
    console_explain.init_explanations()
    assert console_explain.get_explanation_status()["enabled"] is True

    import datetime as _dt
    import orjson as _o
    from decisions.payment_encoding import build_matrix
    from decisions.payment_scorer import _payment_row_table
    from features.feature_log import canonical_feature_names
    from features.payee_risk_store import write_payee_risk
    from types import SimpleNamespace

    booster_path = Path("runs/full/payment_model_v2/C1/frozen_model.json")
    assert booster_path.is_file()
    import xgboost as xgb
    import yaml as _y

    feature_names = _y.safe_load(open("config/mule_payment_feature_order.yaml"))["features"]
    assert len(feature_names) == 54

    class _Scorer:
        def __init__(self):
            self.feature_names = feature_names
            self.categorical_encodings = {}

    saved_scorer = getattr(console_app.state, "payment_scorer", None)
    console_app.state.payment_scorer = _Scorer()

    canonical = list(canonical_feature_names())
    values = [0.0] * len(canonical)
    for idx, name in enumerate(canonical):
        if name in ("account_type", "payee_type"):
            values[idx] = None

    run_id = "66db9aa439b092ee"
    payee_raw = 0.02
    write_payee_risk(env["redis_client"], run_id, "bank_0", "acc_recv_2",
                     _dt.datetime(2026, 10, 27, 12, 0, 0, tzinfo=IST), payee_raw, 0)

    connection = env["connection"]
    now = _dt.datetime.now(_dt.timezone.utc)
    await connection.execute(
        """
        INSERT INTO feature_log (
            bank_id, payment_id, run_id, account_id, decision_time, decided_at,
            arrival_cutoff, watermark_lag_ms, status, feature_set_version,
            feature_names_sha256, feature_values, missing_request_fields, registry_answers, stage_times_ms
        )
        VALUES ($1, $2, $3, $4, $5, $5, $5, 0, 'ok', 'm1', $6, $7::jsonb, '{}', '[]'::jsonb, NULL)
        """,
        "bank_0", "66db9aa439b092ee-pmtdisk", run_id, "acc_002", now, "sha", _o.dumps(values).decode(),
    )

    payee_view = SimpleNamespace(raw_score=payee_raw)
    table = _payment_row_table(dict(zip(canonical, values)), payee_view, feature_names)
    matrix = build_matrix(table, feature_names, {})
    booster = xgb.Booster()
    booster.load_model(str(booster_path))
    pred = float(booster.predict(xgb.DMatrix(matrix))[0])

    req = {"payment_id": "66db9aa439b092ee-pmtdisk", "sender_account_id": "acc_002", "receiver_bank_id": "bank_0",
           "receiver_vpa": "acc_recv_2", "amount_paise": 150000, "event_time": "2026-10-28T12:00:00+05:30",
           "channel": "upi_app", "payee_type": "person"}
    await connection.execute(
        """
        INSERT INTO bank_decision_requests (
            bank_id, payment_id, request, decision, mode,
            decision_path, score_raw, score_calibrated, fallback_reason, reason_codes
        )
        VALUES ($1, $2, $3::jsonb, $4, 'shadow', $5, $6, $7, NULL, '[]'::jsonb)
        """,
        "bank_0", "66db9aa439b092ee-pmtdisk", _o.dumps(req).decode(), "hold", "model", pred, pred,
    )

    response1 = await _post(env, "/v1/console/bank_0/decisions/66db9aa439b092ee-pmtdisk/explain")
    assert response1.status_code == 200
    body1 = response1.json()
    assert body1["available"] is True
    contribs1 = body1["contributions"]

    # Overwrite the booster file on disk; the in-memory booster must still be used.
    original_bytes = booster_path.read_bytes()
    try:
        booster_path.write_bytes(b"{not a valid booster}")
        response2 = await _post(env, "/v1/console/bank_0/decisions/66db9aa439b092ee-pmtdisk/explain")
        assert response2.status_code == 200
        body2 = response2.json()
        assert body2["available"] is True
        assert body2["contributions"] == contribs1
    finally:
        booster_path.write_bytes(original_bytes)
        console_app.state.payment_scorer = saved_scorer


@pytest.mark.ml
async def test_rate_limit_shared_between_what_if_and_explain(env, monkeypatch: pytest.MonkeyPatch):
    from api.v1 import console_what_if

    console_explain.init_explanations()
    monkeypatch.setattr(console_what_if, "_rate_limit_now", lambda: 1000.0)
    console_what_if._rate_limit_windows.clear()

    async def _post_body(path, body):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=console_app), base_url="http://test") as client:
            return await client.post(path, json=body)

    for _ in range(30):
        await _post_body("/v1/console/bank_0/decisions/x/what-if", {})
    results = []
    for i in range(31):
        r = await _post(env, "/v1/console/bank_0/decisions/x/explain")
        results.append(r.status_code)
    assert results[-1] == 429
    assert all(code != 429 for code in results[:-1])


def test_importing_api_main_with_console_off_does_not_init(monkeypatch: pytest.MonkeyPatch):
    """Importing api.main with the console switched off leaves explanations uninitialised and never hashes the booster."""
    import importlib

    import api.v1.console_explain as console_explain_mod
    from core.config import config

    console_explain_mod._BOOSTER = None
    console_explain_mod._STATUS = console_explain_mod.ExplanationStatus(
        enabled=False,
        reason="not initialized",
        booster_sha256=None,
        onnx_sha256=None,
        card_booster_sha256=None,
        card_onnx_sha256=None,
        booster=None,
    )

    calls: list = []
    original = console_explain_mod._sha256_file

    def fake(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(console_explain_mod, "_sha256_file", fake)
    monkeypatch.setattr(config, "console_api_enabled", False, raising=False)

    import api.main

    importlib.reload(api.main)

    assert console_explain_mod.get_explanation_status()["reason"] == "not initialized"
    assert calls == []

