# File: tests/integration/test_decision_stage_spans.py
# Purpose: Proves the per-stage decision spans and feature_log.stage_times_ms exist only when the switch is on
#          (A-077). Spans are collected in memory, so no Tempo server is needed.

from types import SimpleNamespace
from typing import Any

import orjson
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

from api.main import app
from api.v1 import bank_service
from core import decision_spans
from core.config import config
from tests.integration import test_decision_scoring as scoring

pytestmark = pytest.mark.anyio

# The database, Redis and API-state fixture and the request helpers are shared with the scoring tests.
env = scoring.env
RUN_ID = scoring.RUN_ID

#: The stages stored with the feature row: the ones that have finished before its INSERT.
STORED_STAGES = {
    decision_spans.REGISTRY_WAIT,
    decision_spans.FEATURE_COMPUTE,
    decision_spans.PAYEE_RISK_READ,
    decision_spans.MODEL_SCORING,
}


def _prepare_model_bank(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, spans_on: bool) -> InMemorySpanExporter:
    """Switches bank_0 to the model with a fake scorer and registry, and returns the exporter that sees its spans."""
    monkeypatch.setattr(config, "decision_stage_spans_enabled", spans_on)
    monkeypatch.setattr(config, "dpip_participant_key", SecretStr("k" * 32))
    scoring._switch_bank_mode(monkeypatch, "bank_0", "models_with_fallback")
    scoring._seed_payee_risk(env, rules_fired=0)
    app.state.payment_scorer = scoring.FakePaymentScorer()
    app.state.payment_calibrator = scoring.FakeCalibrator()
    gateway = SimpleNamespace(client_for=lambda bank_id, run_id: None, registry_timeout_seconds=1.0)
    monkeypatch.setattr(app.state, "registry_gateway", gateway, raising=False)

    async def fake_prefetch(client: Any, questions: Any, timeout_seconds: float) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(bank_service, "prepare_registry_questions", lambda *args, **kwargs: (None, []))
    monkeypatch.setattr(bank_service, "prefetch_registry_answers", fake_prefetch)
    # The registry answers themselves are not under test: with no screener the registry features are unknown.
    monkeypatch.setattr(bank_service, "PrefetchedScreener", lambda answers: None)

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(decision_spans, "_tracer", provider.get_tracer("test"))
    return exporter


async def _stored_stage_times(env: dict[str, Any], payment_id: str) -> Any:
    """The stage_times_ms column of one payment's feature row."""
    rows = await env["connection"].fetch(
        "SELECT status, stage_times_ms FROM feature_log WHERE payment_id = $1", payment_id
    )
    assert len(rows) == 1
    assert rows[0]["status"] != "error"
    value = rows[0]["stage_times_ms"]
    return None if value is None else orjson.loads(value)


async def test_spans_on_each_stage_once_and_times_stored(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every named span appears exactly once, and the stages finished before the INSERT are stored."""
    exporter = _prepare_model_bank(env, monkeypatch, spans_on=True)
    payment_id = f"{RUN_ID}-spans-on"

    response = await scoring._post_decision(env, scoring._decision_payload(payment_id), "idem_spans_on")

    assert response.status_code == 200
    assert response.json()["decision_path"] == "model"
    spans = exporter.get_finished_spans()
    assert sorted(span.name for span in spans) == sorted(decision_spans.STAGE_NAMES)
    assert all("duplicate" not in span.attributes for span in spans)
    stored = await _stored_stage_times(env, payment_id)
    assert set(stored) == STORED_STAGES
    assert all(milliseconds >= 0 for milliseconds in stored.values())


async def test_duplicate_marks_its_spans(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """A 409 marks every span of the refused request duplicate=true."""
    exporter = _prepare_model_bank(env, monkeypatch, spans_on=True)
    payload = scoring._decision_payload(f"{RUN_ID}-spans-dup")
    assert (await scoring._post_decision(env, payload, "idem_spans_dup_1")).status_code == 200
    exporter.clear()

    response = await scoring._post_decision(env, payload, "idem_spans_dup_2")

    assert response.status_code == 409
    spans = exporter.get_finished_spans()
    # The duplicate is refused at the decision INSERT, so it never reaches the feature log write.
    assert sorted(span.name for span in spans) == sorted(
        set(decision_spans.STAGE_NAMES) - {decision_spans.FEATURE_LOG_WRITE}
    )
    assert all(span.attributes["duplicate"] is True for span in spans)


async def test_spans_off_no_spans_and_null_column(env, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the switch off there are no stage spans and stage_times_ms is NULL."""
    exporter = _prepare_model_bank(env, monkeypatch, spans_on=False)
    payment_id = f"{RUN_ID}-spans-off"

    response = await scoring._post_decision(env, scoring._decision_payload(payment_id), "idem_spans_off")

    assert response.status_code == 200
    assert response.json()["decision_path"] == "model"
    assert exporter.get_finished_spans() == ()
    assert await _stored_stage_times(env, payment_id) is None
