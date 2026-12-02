# File: tests/integration/test_decision_scoring.py
# Purpose: Proves a decision is scored under its bank's switch, before the transaction, and stored with its reasons
#          (A-074, A-076). Every bank stays "unscored" in config/bank_api.yaml, so this file switches modes per test.

"""
WHAT: Integration tests for /v1/decisions on banks switched to rules_only or models_with_fallback.

WHY: A-076 (e) puts the feature step and the scoring step before the decision transaction and stores the verdict with
the row. These tests prove, without Triton, that:
1. rules_only answers from the payee's fired-rule count and is stored with path "rules";
2. models_with_fallback stores the raw and calibrated scores of a model answer;
3. a model timeout falls back to the rules with "timeout" recorded;
4. a Redis error on the payee GET falls back to the rules with "payee_risk_error" recorded;
5. a duplicate payment id still gets its 409 and leaves exactly one row;
6. the in-process client answers from the model with no deadline (A-076 (b)) and refuses a live-latency scorer;
7. each feature-row status answers from the one path A-076 (h) names, and an incomplete_request row answers
   from the rules.
"""

import asyncio
import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import asyncpg
import fakeredis
import httpx
import numpy as np
import orjson
import pyarrow as pa
import pytest
from pydantic import SecretStr
from redis.exceptions import RedisError

from api.main import app
from api.v1 import bank_service, decision_scoring
from api.v1.bank_keys import issue_api_key
from api.v1.bank_scope import bank_scoped_transaction
from api.v1.bank_service import (
    MODEL_DECISION_REASON,
    InProcessBankClient,
    compute_decision_features,
    get_bank_mode,
)
from api.v1.decision_scoring import decide_for_transaction
from api.v1.models import DecisionRequest
from api.v1.signing import sign_outgoing
from core.config import config
from core.event_clock import IST, ManualClock
from decisions.payment_encoding import build_matrix
from decisions.payment_scorer import DEFAULT_FEATURE_ORDER_PATH, load_payment_feature_order
from decisions.rules_fallback import FALLBACK_NO_PAYEE_VIEW, RULES_FALLBACK_ACTIVE
from features import decision_features
from features.feature_log import canonical_feature_names, read_feature_log_row
from features.ingest_watermark import (
    POLLER_SOURCES,
    record_payment_watermark,
    record_poller_watermark,
)
from features.payee_risk_store import write_payee_risk
from features.registry_screening import FakeRegistryScreener
from tests.integration.conftest import get_test_database_url

pytestmark = pytest.mark.anyio

BANKS = ("bank_0", "bank_1")
RUN_ID = "66db9aa439b092ee"
START_TIME = datetime(2026, 10, 28, 12, 0, 0, tzinfo=IST)
EVENT_TIME_STR = "2026-10-28T12:00:00+05:30"
PAYEE_ACCOUNT = "acc_recv_2"
PAYEE_SNAPSHOT_TIME = datetime(2026, 10, 27, 12, 0, 0, tzinfo=IST)
MODEL_RAW_SCORE = 0.5
CALIBRATION_FACTOR = 2.0
PAYEE_RAW_SCORE = 0.02
#: The shipped frozen v2 export Triton serves. *.onnx is gitignored, so the offline-parity test skips without it.
MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "serving" / "model_repository" / "mule_payment_xgb" / "1" / "model.onnx"
)


class FakePaymentScorer:
    """
    WHAT: A stand-in for PaymentScorer that answers every row with one fixed raw score and never calls Triton.

    WHY: The decision wiring is what these tests check, not Triton. The fake keeps the real frozen feature order and
    categorical encodings, so the encoding step the real scorer shares is exercised unchanged, and it can be told to
    wait longer than the deadline or to raise a timeout.
    """

    def __init__(
        self,
        raw_score: float = MODEL_RAW_SCORE,
        delay_seconds: float = 0.0,
        error: BaseException | None = None,
    ) -> None:
        order = load_payment_feature_order(DEFAULT_FEATURE_ORDER_PATH)
        self.feature_names = tuple(order["features"])
        self.categorical_encodings = {
            name: list(values) for name, values in order["categorical_encodings"].items()
        }
        self._raw_score = raw_score
        self._delay_seconds = delay_seconds
        self._error = error
        self.enforces_latency_limits = False
        self.calls = 0

    async def score(self, matrix: Any) -> list[float]:
        """WHAT: Returns one fake raw score per row, after the configured wait or failure."""
        self.calls += 1
        if self._delay_seconds:
            await asyncio.sleep(self._delay_seconds)
        if self._error is not None:
            raise self._error
        return [self._raw_score for _ in range(matrix.shape[0])]


class FakeCalibrator:
    """WHAT: A stand-in for PaymentCalibrator that doubles the raw score, so a stored calibrated score is visible."""

    def calibrate(self, raw_score: float) -> float:
        """WHAT: Returns the calibrated score for one raw score."""
        return raw_score * CALIBRATION_FACTOR


class FailingPayeeRedis:
    """WHAT: A Redis client whose GET always fails, which is A-076 (g)'s Redis error on the payee lookup."""

    def get(self, key: str) -> None:
        """WHAT: Raises RedisError the way a broken or unreachable Redis server would."""
        raise RedisError(f"payee store unavailable while reading {key}")


def _set_watermarks(client: Any, bank_id: str, ts: datetime) -> None:
    """WHAT: Polls every watermark source and the payment day once, so a feature row can be built."""
    record_payment_watermark(client, 0, ts)
    for source in POLLER_SOURCES:
        record_poller_watermark(client, bank_id, source, ts)


@pytest.fixture
async def env(isolated_schema, monkeypatch: pytest.MonkeyPatch):
    """WHAT: A throwaway schema, an in-memory Redis, an API key per bank and a manual clock, with app state wired."""
    connection, schema_name = isolated_schema
    await connection.execute("SELECT create_feature_log_partition($1::date)", START_TIME.date())

    pool = await asyncpg.create_pool(
        dsn=get_test_database_url(),
        min_size=1,
        max_size=3,
        server_settings={"search_path": schema_name},
    )
    assert pool is not None

    for bank_id in BANKS:
        secret_text = f"test_secret_for_{bank_id}_32_chars_min!"
        monkeypatch.setattr(config, f"bank_signing_secret_{bank_id}", SecretStr(secret_text))

    # A model-path row needs a registry answer: without one payee_registry_match is null and A-076 sends the
    # payment to the rules. This screener answers "no match" to every question.
    monkeypatch.setattr(config, "dpip_participant_key", SecretStr("test_dpip_key_32_bytes_long_000!"))
    real_compute_row = bank_service.compute_decision_row

    def compute_row_with_registry(**kwargs: Any) -> Any:
        if kwargs.get("screener") is None:
            kwargs["screener"] = FakeRegistryScreener()
        return real_compute_row(**kwargs)

    monkeypatch.setattr(bank_service, "compute_decision_row", compute_row_with_registry)

    api_keys: dict[str, str] = {}
    for bank_id in BANKS:
        _, api_keys[bank_id] = await issue_api_key(connection, bank_id)

    clock = ManualClock(START_TIME)
    redis_client = fakeredis.FakeRedis()
    _set_watermarks(redis_client, "bank_0", START_TIME.astimezone(timezone.utc) + timedelta(hours=1))
    _set_watermarks(redis_client, "bank_1", START_TIME.astimezone(timezone.utc) + timedelta(hours=1))

    state_names = (
        "db_pool",
        "transport_clock",
        "redis_client",
        "decision_clock",
        "payment_scorer",
        "payment_calibrator",
    )
    saved_state: dict[str, Any] = {}
    for name in state_names:
        if hasattr(app.state, name):
            saved_state[name] = getattr(app.state, name)

    app.state.db_pool = pool
    app.state.transport_clock = clock
    app.state.redis_client = redis_client
    app.state.decision_clock = clock

    try:
        yield {
            "connection": connection,
            "pool": pool,
            "clock": clock,
            "api_keys": api_keys,
            "redis_client": redis_client,
            "schema_name": schema_name,
        }
    finally:
        for name in state_names:
            if name in saved_state:
                setattr(app.state, name, saved_state[name])
            elif hasattr(app.state, name):
                delattr(app.state, name)
        await pool.close()


def _switch_bank_mode(monkeypatch: pytest.MonkeyPatch, bank_id: str, mode: str) -> None:
    """WHAT: Switches one bank's scoring mode for this test only, in the switch the API reads."""
    monkeypatch.setitem(decision_scoring.DECISION_SCORING_MODES, bank_id, mode)


def _seed_payee_risk(env: dict[str, Any], rules_fired: int, raw_score: float = PAYEE_RAW_SCORE) -> None:
    """WHAT: Writes the payee's last account-day into the day-close store, which is what the day-close step writes."""
    write_payee_risk(
        env["redis_client"],
        RUN_ID,
        "bank_0",
        PAYEE_ACCOUNT,
        PAYEE_SNAPSHOT_TIME,
        raw_score,
        rules_fired,
    )


def _decision_payload(payment_id: str) -> dict[str, Any]:
    """WHAT: A complete decision request for a payment whose payee is PAYEE_ACCOUNT at the sending bank."""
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


def _signed_headers(
    env_dict: dict[str, Any],
    bank_id: str,
    path: str,
    body: bytes,
    idempotency_key: str,
) -> dict[str, str]:
    """WHAT: Signs one POST as the bank and adds its API key and idempotency key, as a real client would."""
    nonce = uuid.uuid4().hex
    headers = sign_outgoing(bank_id, "POST", path, body, env_dict["clock"], nonce)
    headers["X-Ashfall-Key"] = env_dict["api_keys"][bank_id]
    headers["Idempotency-Key"] = idempotency_key
    return headers


async def _post_decision(env: dict[str, Any], payload: dict[str, Any], idempotency_key: str) -> httpx.Response:
    """WHAT: Sends one signed decision request through the HTTP route and returns the response."""
    body_bytes = orjson.dumps(payload)
    headers = _signed_headers(env, "bank_0", "/v1/decisions", body_bytes, idempotency_key)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post("/v1/decisions", content=body_bytes, headers=headers)


async def _read_stored_decision(env: dict[str, Any], payment_id: str) -> dict[str, Any]:
    """WHAT: Reads the stored decision row's scoring fields, decoding reason_codes from its JSON text."""
    async with bank_scoped_transaction(env["connection"], "bank_0") as scoped:
        row = await scoped.fetchrow(
            """
            SELECT decision, mode, decision_path, score_raw, score_calibrated, fallback_reason, reason_codes
            FROM bank_decision_requests WHERE payment_id = $1
            """,
            payment_id,
        )
    assert row is not None
    return {
        "decision": row["decision"],
        "mode": row["mode"],
        "decision_path": row["decision_path"],
        "score_raw": row["score_raw"],
        "score_calibrated": row["score_calibrated"],
        "fallback_reason": row["fallback_reason"],
        "reason_codes": orjson.loads(row["reason_codes"]) if row["reason_codes"] is not None else None,
    }


async def test_rules_only_two_rules_hold(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """WHAT: A bank on rules_only whose payee fired two rules answers hold from the rules, stored with path rules."""
    monkeypatch.setattr(config, "decision_feature_logging_enabled", False)
    _switch_bank_mode(monkeypatch, "bank_0", "rules_only")
    _seed_payee_risk(env, rules_fired=2)

    payment_id = f"{RUN_ID}-score-rules"
    res = await _post_decision(env, _decision_payload(payment_id), "idem_score_rules")

    assert res.status_code == 200
    body = res.json()
    assert body["decision"] == "hold"
    assert body["decision_path"] == "rules"
    assert body["reason_codes"] == [RULES_FALLBACK_ACTIVE]
    assert "score_raw" not in body

    stored = await _read_stored_decision(env, payment_id)
    assert stored == {
        "decision": "hold",
        "mode": get_bank_mode("bank_0"),
        "decision_path": "rules",
        "score_raw": None,
        "score_calibrated": None,
        "fallback_reason": None,
        "reason_codes": [RULES_FALLBACK_ACTIVE],
    }


async def test_models_stores_raw_and_calibrated_scores(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    WHAT: A bank on models_with_fallback with a fake model scoring 0.5 answers hold and stores both scores.

    WHY: The model path must keep the raw score the cut-off applied to and the calibrated score the clients read, and
    the feature row it read must be stored too even though shadow logging is off.
    """
    monkeypatch.setattr(config, "decision_feature_logging_enabled", False)
    _switch_bank_mode(monkeypatch, "bank_0", "models_with_fallback")
    _seed_payee_risk(env, rules_fired=0)
    app.state.payment_scorer = FakePaymentScorer(raw_score=MODEL_RAW_SCORE)
    app.state.payment_calibrator = FakeCalibrator()

    payment_id = f"{RUN_ID}-score-model"
    res = await _post_decision(env, _decision_payload(payment_id), "idem_score_model")

    assert res.status_code == 200
    body = res.json()
    assert body["decision"] == "hold"
    assert body["decision_path"] == "model"
    assert body["score_raw"] == MODEL_RAW_SCORE
    assert body["score_calibrated"] == MODEL_RAW_SCORE * CALIBRATION_FACTOR
    assert body["reason"] == MODEL_DECISION_REASON

    stored = await _read_stored_decision(env, payment_id)
    assert stored["decision"] == "hold"
    assert stored["decision_path"] == "model"
    assert stored["score_raw"] == MODEL_RAW_SCORE
    assert stored["score_calibrated"] == MODEL_RAW_SCORE * CALIBRATION_FACTOR
    assert stored["fallback_reason"] is None
    assert stored["reason_codes"] == []

    async with bank_scoped_transaction(env["connection"], "bank_0") as scoped:
        log_row = await read_feature_log_row(scoped, "bank_0", payment_id)
    assert log_row is not None
    assert log_row.status == "ok"


async def test_models_timeout_falls_back_to_rules(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """WHAT: A model call that times out answers from the rules and stores path rules with fallback_reason timeout."""
    monkeypatch.setattr(config, "decision_feature_logging_enabled", False)
    _switch_bank_mode(monkeypatch, "bank_0", "models_with_fallback")
    _seed_payee_risk(env, rules_fired=1)
    app.state.payment_scorer = FakePaymentScorer(error=asyncio.TimeoutError())
    app.state.payment_calibrator = FakeCalibrator()

    payment_id = f"{RUN_ID}-score-timeout"
    res = await _post_decision(env, _decision_payload(payment_id), "idem_score_timeout")

    assert res.status_code == 200
    body = res.json()
    assert body["decision"] == "warn"
    assert body["decision_path"] == "rules"
    assert body["fallback_reason"] == "timeout"
    assert "score_raw" not in body

    stored = await _read_stored_decision(env, payment_id)
    assert stored["decision"] == "warn"
    assert stored["decision_path"] == "rules"
    assert stored["fallback_reason"] == "timeout"
    assert stored["score_raw"] is None


async def test_payee_risk_redis_error_falls_back_to_rules(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """WHAT: A Redis error on the payee GET answers allow from the rules with payee_risk_error recorded (A-076 (g))."""
    monkeypatch.setattr(config, "decision_feature_logging_enabled", False)
    _switch_bank_mode(monkeypatch, "bank_0", "rules_only")
    app.state.redis_client = FailingPayeeRedis()

    payment_id = f"{RUN_ID}-score-redis"
    res = await _post_decision(env, _decision_payload(payment_id), "idem_score_redis")

    assert res.status_code == 200
    body = res.json()
    assert body["decision"] == "allow"
    assert body["decision_path"] == "rules"
    assert body["fallback_reason"] == "payee_risk_error"
    assert body["reason_codes"] == [FALLBACK_NO_PAYEE_VIEW]

    stored = await _read_stored_decision(env, payment_id)
    assert stored["decision"] == "allow"
    assert stored["fallback_reason"] == "payee_risk_error"
    assert stored["reason_codes"] == [FALLBACK_NO_PAYEE_VIEW]


async def test_duplicate_payment_keeps_one_row(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """WHAT: A second decision for the same payment id is a 409, leaves exactly one row and stores no second verdict."""
    monkeypatch.setattr(config, "decision_feature_logging_enabled", False)
    _switch_bank_mode(monkeypatch, "bank_0", "rules_only")
    _seed_payee_risk(env, rules_fired=2)

    payment_id = f"{RUN_ID}-score-duplicate"
    first = await _post_decision(env, _decision_payload(payment_id), "idem_score_dup_1")
    assert first.status_code == 200
    assert first.json()["decision"] == "hold"

    second = await _post_decision(env, _decision_payload(payment_id), "idem_score_dup_2")
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "payment_already_decided"

    async with bank_scoped_transaction(env["connection"], "bank_0") as scoped:
        count = await scoped.fetchval(
            "SELECT COUNT(*) FROM bank_decision_requests WHERE payment_id = $1", payment_id
        )
    assert count == 1

    stored = await _read_stored_decision(env, payment_id)
    assert stored["decision"] == "hold"
    assert stored["decision_path"] == "rules"


async def test_in_process_client_models_without_deadline(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    WHAT: The in-process client on a models bank, with a scorer slower than decision_timeout_ms, still answers "model".

    WHY: A-076 (b): replay and fast runs honour no deadline, so a slow model call must not fall back on timing.
    """
    monkeypatch.setattr(config, "decision_feature_logging_enabled", False)
    _switch_bank_mode(monkeypatch, "bank_0", "models_with_fallback")
    _seed_payee_risk(env, rules_fired=0)
    scorer = FakePaymentScorer(raw_score=MODEL_RAW_SCORE, delay_seconds=0.05)

    in_process = InProcessBankClient(
        pool=env["pool"],
        bank_id="bank_0",
        clock=env["clock"],
        redis_client=env["redis_client"],
        decision_clock=env["clock"],
        payment_scorer=scorer,
        payment_calibrator=FakeCalibrator(),
    )

    payment_id = f"{RUN_ID}-score-inproc"
    outcome = await in_process.post(
        "/v1/decisions",
        orjson.dumps(_decision_payload(payment_id)),
        idempotency_key="idem_score_inproc",
    )

    assert outcome.status == 200
    assert outcome.body["decision"] == "hold"
    assert outcome.body["decision_path"] == "model"
    assert outcome.body["score_raw"] == MODEL_RAW_SCORE
    assert scorer.calls == 1

    stored = await _read_stored_decision(env, payment_id)
    assert stored["decision_path"] == "model"
    assert stored["fallback_reason"] is None


async def test_in_process_client_refuses_a_time_limited_scorer(env) -> None:
    """
    WHAT: The in-process client refuses a scorer built with the live deadline, and accepts one built without it.

    WHY: A-076 (b): offline replay must answer deterministically, so a scorer whose answer depends on timing must
    never reach the in-process path.
    """
    enforcing = FakePaymentScorer()
    enforcing.enforces_latency_limits = True

    with pytest.raises(ValueError, match="enforce_latency_limits=False"):
        InProcessBankClient(
            pool=env["pool"],
            bank_id="bank_0",
            clock=env["clock"],
            payment_scorer=enforcing,
            payment_calibrator=FakeCalibrator(),
        )

    permissive = FakePaymentScorer()
    client = InProcessBankClient(
        pool=env["pool"],
        bank_id="bank_0",
        clock=env["clock"],
        payment_scorer=permissive,
        payment_calibrator=FakeCalibrator(),
    )
    assert client._payment_scorer is permissive


class NativeOfflineScorer:
    """
    WHAT: The real frozen v2 ONNX model, run on this machine instead of Triton.

    WHY: The incomplete_request routing must leave the payment's absent optional field exactly as the model sees it
    offline. A fake score could not show whether the serving path dropped or imputed that value.
    """

    def __init__(self) -> None:
        import onnxruntime

        order = load_payment_feature_order(DEFAULT_FEATURE_ORDER_PATH)
        self.feature_names = tuple(order["features"])
        self.categorical_encodings = {
            name: list(values) for name, values in order["categorical_encodings"].items()
        }
        self.enforces_latency_limits = False
        self.session: Any = onnxruntime.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
        self.calls = 0

    async def score(self, matrix: Any) -> list[float]:
        """WHAT: Returns the frozen model's raw probability (column 1) for each row, exactly as Triton serves it."""
        self.calls += 1
        probabilities = self.session.run(["probabilities"], {"input": np.asarray(matrix, dtype=np.float32)})[0]
        return [float(row[1]) for row in probabilities]


async def test_feature_status_routes_each_row(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    WHAT: One constructed row per feature status answers from the path A-076 (h) names, with its own reason.

    WHY: no_watermark must not be folded into feature_error (its count is reported apart), incomplete_request must
    still ask the model, and only those two rows may reach the scorer.
    """
    monkeypatch.setattr(config, "decision_feature_logging_enabled", False)
    _switch_bank_mode(monkeypatch, "bank_0", "models_with_fallback")
    _seed_payee_risk(env, rules_fired=0)
    scorer = FakePaymentScorer()

    payment_id = f"{RUN_ID}-score-status"
    payload = _decision_payload(payment_id)
    request = DecisionRequest.model_validate(payload)
    incomplete_payload = {name: value for name, value in payload.items() if name != "payee_type"}

    ok_row = await compute_decision_features(
        "bank_0",
        request,
        redis_client=env["redis_client"],
        decision_clock=env["clock"],
        feature_logging_enabled=True,
    )
    incomplete_row = await compute_decision_features(
        "bank_0",
        DecisionRequest.model_validate(incomplete_payload),
        redis_client=env["redis_client"],
        decision_clock=env["clock"],
        feature_logging_enabled=True,
    )
    assert ok_row is not None and ok_row.status == "ok"
    assert incomplete_row is not None and incomplete_row.status == "incomplete_request"

    all_none = {name: None for name in canonical_feature_names()}
    rows = {
        "ok": ok_row,
        "incomplete_request": incomplete_row,
        "no_watermark": replace(
            ok_row,
            status="no_watermark",
            arrival_cutoff=None,
            watermark_lag_ms=None,
            feature_values=all_none,
        ),
        "error": replace(
            ok_row,
            status="error",
            arrival_cutoff=None,
            watermark_lag_ms=None,
            feature_values=all_none,
            error_type="RuntimeError",
            error_message="the feature step failed",
        ),
    }

    answers: dict[str, tuple[str, str | None]] = {}
    for status, row in rows.items():
        verdict = await decide_for_transaction(
            bank_id="bank_0",
            request=request,
            feature_row=row,
            redis_client=env["redis_client"],
            scorer=scorer,
        )
        answers[status] = (verdict.path, verdict.fallback_reason)

    assert answers == {
        "ok": ("model", None),
        "incomplete_request": ("rules", "incomplete_request"),
        "no_watermark": ("rules", "no_watermark"),
        "error": ("rules", "feature_error"),
    }
    assert scorer.calls == 1


@pytest.mark.needs_dvc
async def test_incomplete_request_answers_from_the_rules(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    WHAT: A request missing payee_type answers from the rules and the frozen model is never called.

    Ruling: the architect's 19f ruling moved incomplete_request from the model path to the rules (A-076).
    """
    monkeypatch.setattr(config, "decision_feature_logging_enabled", False)
    _switch_bank_mode(monkeypatch, "bank_0", "models_with_fallback")
    _seed_payee_risk(env, rules_fired=0)
    scorer = NativeOfflineScorer()

    in_process = InProcessBankClient(
        pool=env["pool"],
        bank_id="bank_0",
        clock=env["clock"],
        redis_client=env["redis_client"],
        decision_clock=env["clock"],
        payment_scorer=scorer,
        payment_calibrator=FakeCalibrator(),
    )

    payment_id = f"{RUN_ID}-score-incomplete"
    payload = _decision_payload(payment_id)
    payload.pop("payee_type")
    outcome = await in_process.post(
        "/v1/decisions",
        orjson.dumps(payload),
        idempotency_key="idem_score_incomplete",
    )

    assert outcome.status == 200
    assert outcome.body["decision_path"] == "rules"
    assert outcome.body["fallback_reason"] == "incomplete_request"
    assert scorer.calls == 0

    stored = await _read_stored_decision(env, payment_id)
    assert stored["decision_path"] == "rules"
    assert stored["fallback_reason"] == "incomplete_request"

    async with bank_scoped_transaction(env["connection"], "bank_0") as scoped:
        log_row = await read_feature_log_row(scoped, "bank_0", payment_id)
    assert log_row is not None
    assert log_row.status == "incomplete_request"
    assert log_row.missing_request_fields == ["payee_type"]

    assert stored["score_raw"] is None


def _model_bank_client(env: dict[str, Any], scorer: Any) -> InProcessBankClient:
    """WHAT: An in-process bank_0 client that runs the real serving path with the given scorer."""
    return InProcessBankClient(
        pool=env["pool"],
        bank_id="bank_0",
        clock=env["clock"],
        redis_client=env["redis_client"],
        decision_clock=env["clock"],
        payment_scorer=scorer,
        payment_calibrator=FakeCalibrator(),
    )


async def test_missing_payee_type_answers_from_the_rules(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """WHAT: A request without payee_type answers from the rules with incomplete_request and never calls the model."""
    monkeypatch.setattr(config, "decision_feature_logging_enabled", False)
    _switch_bank_mode(monkeypatch, "bank_0", "models_with_fallback")
    _seed_payee_risk(env, rules_fired=0)
    scorer = FakePaymentScorer()
    payload = _decision_payload(f"{RUN_ID}-score-no-payee-type")
    payload.pop("payee_type")

    outcome = await _model_bank_client(env, scorer).post(
        "/v1/decisions", orjson.dumps(payload), idempotency_key="idem_no_payee_type"
    )

    assert outcome.status == 200
    assert outcome.body["decision_path"] == "rules"
    assert outcome.body["fallback_reason"] == "incomplete_request"
    assert scorer.calls == 0


async def test_missing_only_channel_stays_on_the_model(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """WHAT: channel feeds no model feature, so a request without it is still answered by the model."""
    monkeypatch.setattr(config, "decision_feature_logging_enabled", False)
    _switch_bank_mode(monkeypatch, "bank_0", "models_with_fallback")
    _seed_payee_risk(env, rules_fired=0)
    scorer = FakePaymentScorer()
    payload = _decision_payload(f"{RUN_ID}-score-no-channel")
    payload.pop("channel")

    outcome = await _model_bank_client(env, scorer).post(
        "/v1/decisions", orjson.dumps(payload), idempotency_key="idem_no_channel"
    )

    assert outcome.status == 200
    assert outcome.body["decision_path"] == "model"
    assert "fallback_reason" not in outcome.body
    assert scorer.calls == 1


async def test_no_watermark_wins_over_incomplete_request(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    WHAT: A row that is both without a watermark and missing payee_type is counted as no_watermark.

    WHY: The reason order is fixed. The feature step leaves missing_request_fields empty on a no_watermark row, so
    the row with both properties is built here by hand and given to the real routing function.
    """
    _switch_bank_mode(monkeypatch, "bank_0", "models_with_fallback")
    _seed_payee_risk(env, rules_fired=0)
    scorer = FakePaymentScorer()
    request = DecisionRequest.model_validate(_decision_payload(f"{RUN_ID}-score-both"))
    ok_row = await compute_decision_features(
        "bank_0",
        request,
        redis_client=env["redis_client"],
        decision_clock=env["clock"],
        feature_logging_enabled=True,
    )
    assert ok_row is not None and ok_row.status == "ok"
    both = replace(
        ok_row,
        status="no_watermark",
        arrival_cutoff=None,
        watermark_lag_ms=None,
        feature_values={name: None for name in canonical_feature_names()},
        missing_request_fields=["payee_type"],
    )

    verdict = await decide_for_transaction(
        bank_id="bank_0",
        request=request,
        feature_row=both,
        redis_client=env["redis_client"],
        scorer=scorer,
    )

    assert (verdict.path, verdict.fallback_reason) == ("rules", "no_watermark")
    assert scorer.calls == 0


class RecordingOfflineScorer(NativeOfflineScorer):
    """WHAT: The frozen offline model that also keeps the matrix the serving path handed to it."""

    async def score(self, matrix: Any) -> list[float]:
        """WHAT: Remembers the matrix, then scores it with the frozen model."""
        self.matrix = np.array(matrix, dtype=np.float32)
        return await super().score(matrix)


@pytest.mark.needs_dvc
async def test_other_bank_payee_scores_like_the_offline_model(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    WHAT: A payment to another bank's account scores exactly as the frozen v2 model scores its logged row offline,
          and payee_same_bank_risk reaches the model as NaN.

    WHY: The sending bank cannot see another bank's payee, so that value is unknown. Filling it with 0 would tell the
    model the payee is risk-free.
    """
    monkeypatch.setattr(config, "decision_feature_logging_enabled", False)
    _switch_bank_mode(monkeypatch, "bank_0", "models_with_fallback")
    scorer = RecordingOfflineScorer()
    payment_id = f"{RUN_ID}-score-other-bank"
    payload = _decision_payload(payment_id)
    payload["receiver_bank_id"] = "bank_1"

    outcome = await _model_bank_client(env, scorer).post(
        "/v1/decisions", orjson.dumps(payload), idempotency_key="idem_other_bank"
    )

    assert outcome.status == 200
    assert outcome.body["decision_path"] == "model"
    assert scorer.calls == 1
    column = scorer.feature_names.index("payee_same_bank_risk")
    assert np.isnan(scorer.matrix[0, column])

    async with bank_scoped_transaction(env["connection"], "bank_0") as scoped:
        log_row = await read_feature_log_row(scoped, "bank_0", payment_id)
    assert log_row is not None and log_row.status == "ok"
    values = dict(zip(canonical_feature_names(), log_row.feature_values, strict=True))
    assert values["payee_same_bank_risk"] is None
    # payee_risk is not in the log row: another bank's payee is never visible, so it is missing too.
    values["payee_risk"] = None
    table = pa.table({name: pa.array([values[name]]) for name in scorer.feature_names})
    matrix = build_matrix(table, scorer.feature_names, scorer.categorical_encodings)
    probabilities = scorer.session.run(["probabilities"], {"input": matrix})[0]
    stored = await _read_stored_decision(env, payment_id)
    assert stored["score_raw"] == float(probabilities[0][1])


async def test_missing_receiver_vpa_answers_from_the_rules(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    WHAT: A request without receiver_vpa answers from the rules with incomplete_request.

    WHY: Without the payee address two trigger features, first_payment_to_payee and payee_registry_match, are null.
    """
    _switch_bank_mode(monkeypatch, "bank_0", "models_with_fallback")
    scorer = FakePaymentScorer()
    payload = _decision_payload(f"{RUN_ID}-score-no-vpa")
    payload.pop("receiver_vpa")

    outcome = await _model_bank_client(env, scorer).post(
        "/v1/decisions", orjson.dumps(payload), idempotency_key="idem_no_vpa"
    )

    assert outcome.status == 200
    assert outcome.body["decision_path"] == "rules"
    assert outcome.body["fallback_reason"] == "incomplete_request"
    assert scorer.calls == 0


async def test_null_registry_answer_goes_to_the_rules(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    WHAT: A complete request whose registry feature is null answers from the rules with incomplete_request.

    WHY: A-076 triggers on the null feature value, not on what the request carried. With no registry screener
    payee_registry_match is null.
    """
    monkeypatch.setattr(bank_service, "compute_decision_row", decision_features.compute_decision_row)
    _switch_bank_mode(monkeypatch, "bank_0", "models_with_fallback")
    _seed_payee_risk(env, rules_fired=0)
    scorer = FakePaymentScorer()
    payment_id = f"{RUN_ID}-score-no-registry"

    outcome = await _model_bank_client(env, scorer).post(
        "/v1/decisions", orjson.dumps(_decision_payload(payment_id)), idempotency_key="idem_no_registry"
    )

    assert outcome.status == 200
    assert outcome.body["decision_path"] == "rules"
    assert outcome.body["fallback_reason"] == "incomplete_request"
    assert scorer.calls == 0
    async with bank_scoped_transaction(env["connection"], "bank_0") as scoped:
        log_row = await read_feature_log_row(scoped, "bank_0", payment_id)
    assert log_row is not None and log_row.status == "ok"
    assert dict(zip(canonical_feature_names(), log_row.feature_values, strict=True))["payee_registry_match"] is None
