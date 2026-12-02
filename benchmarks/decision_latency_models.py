# File: benchmarks/decision_latency_models.py
# Purpose: The "--scoring models" mode of benchmarks/decision_latency.py: one decision for a bank on
#          models_with_fallback, done in the same order as the POST /v1/decisions route, with stage spans on.
#
# What is real: the feature step, the payee read, the Triton model (with the live deadline), the calibrator and
# record_decision. What is not timed: HTTP, request signing, the idempotency claim and the transaction commit.

import collections
from types import SimpleNamespace
from typing import Any

import fastapi
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from api.v1 import decision_scoring
from api.v1.bank_service import compute_decision_features, record_decision
from api.v1.models import DecisionRequest
from benchmarks.latency_stats import compute_percentiles
from core import decision_spans
from core.config import config
from features.payee_risk_store import write_payee_risk


class ModelDecisionPath:
    """Makes model-bank decisions and keeps what happened: spans, coverage and which path answered."""

    def __init__(self, state: Any, exporter: InMemorySpanExporter) -> None:
        self._state = state
        self._exporter = exporter
        self.feature_statuses: collections.Counter[str] = collections.Counter()
        self.paths: collections.Counter[str] = collections.Counter()
        self.coverage: list[float] = []
        # Warm-up decisions are not counted; the benchmark switches this on for the timed ones.
        self.counting = False

    @classmethod
    async def start(cls, bank_id: str) -> "ModelDecisionPath":
        """
        Switches bank_id to models_with_fallback and stage spans on (this process only), then starts the real
        scorer exactly as the API does at start-up. Raises when TRITON_HTTP_URL or the calibrator is missing.
        """
        decision_scoring.DECISION_SCORING_MODES[bank_id] = "models_with_fallback"
        config.decision_stage_spans_enabled = True
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        decision_spans._tracer = provider.get_tracer("decision_latency")
        app = fastapi.FastAPI()
        await decision_scoring.start_payment_scoring(app)
        state = SimpleNamespace(scorer=app.state.payment_scorer, calibrator=app.state.payment_calibrator)
        return cls(state, exporter)

    def seed_payee(self, redis_client: Any, run_id: str, bank_id: str, payee: str, snapshot_time: Any) -> None:
        """Writes one earlier account-day for the payee, so the payee read finds a key as it would in service."""
        write_payee_risk(redis_client, run_id, bank_id, payee, snapshot_time, 0.01, 0)

    async def decide(
        self,
        connection: Any,
        request: DecisionRequest,
        *,
        bank_id: str,
        redis_client: Any,
        decision_clock: Any,
        screener: Any,
        dpip_key: str | None,
        registry: Any,
    ) -> None:
        """One decision in route order: features, verdict, then record_decision. Spans end when this returns."""
        with decision_spans.decision_trace():
            with decision_spans.stage(decision_spans.FEATURE_COMPUTE):
                row = await compute_decision_features(
                    bank_id,
                    request,
                    redis_client=redis_client,
                    decision_clock=decision_clock,
                    screener=screener,
                    dpip_key=dpip_key,
                    registry=registry,
                    feature_logging_enabled=True,
                )
            verdict = await decision_scoring.decide_for_transaction(
                bank_id=bank_id,
                request=request,
                feature_row=row,
                redis_client=redis_client,
                scorer=self._state.scorer,
            )
            with decision_spans.stage(decision_spans.ACTION):
                await record_decision(
                    connection,
                    bank_id,
                    request,
                    feature_row=row,
                    verdict=verdict,
                    calibrator=self._state.calibrator,
                )
        if self.counting:
            self.feature_statuses[row.status] += 1
            self.paths[f"{verdict.path}:{verdict.fallback_reason}"] += 1

    def clear_spans(self) -> None:
        """Drops collected spans, so the next coverage figure belongs to one decision only."""
        self._exporter.clear()

    def record_coverage(self, total_ms: float) -> None:
        """Adds one timed decision's coverage: its outer stage spans added up, divided by its measured time."""
        covered_ns = sum(
            span.end_time - span.start_time
            for span in self._exporter.get_finished_spans()
            if span.name in decision_spans.OUTER_STAGE_NAMES
        )
        self.coverage.append(covered_ns / 1_000_000.0 / total_ms)
        self._exporter.clear()

    def summary(self) -> dict[str, Any]:
        """The counts and coverage for the JSON report."""
        return {
            "feature_statuses": dict(self.feature_statuses),
            "paths": dict(self.paths),
            "model_scored": sum(count for key, count in self.paths.items() if key.startswith("model:")),
            "span_coverage": {
                **compute_percentiles(self.coverage),
                "min": min(self.coverage),
                "max": max(self.coverage),
                "share_within_90_to_100": sum(0.9 <= value <= 1.0 for value in self.coverage) / len(self.coverage),
            },
        }

    async def close(self) -> None:
        """Closes the Triton client."""
        await self._state.scorer.close()
