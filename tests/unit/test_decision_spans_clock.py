# File: tests/unit/test_decision_spans_clock.py
# Purpose: Proves a decision span's length comes from perf_counter, so a stepping wall clock cannot stretch it
#          (A-077). The wall clock in the Linux container was measured to step by hundreds of milliseconds.

import itertools
import time

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from core import decision_spans
from core.config import config

ONE_SECOND_NS = 1_000_000_000


@pytest.mark.parametrize("inside_trace", [True, False])
def test_wall_clock_steps_do_not_change_span_length(monkeypatch: pytest.MonkeyPatch, inside_trace: bool) -> None:
    """Every wall-clock reading jumps a second ahead, yet each span stays as short as the work it wraps."""
    monkeypatch.setattr(config, "decision_stage_spans_enabled", True)
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(decision_spans, "_tracer", provider.get_tracer("test"))
    real_time_ns = time.time_ns
    jumps = itertools.count()
    monkeypatch.setattr(time, "time_ns", lambda: real_time_ns() + next(jumps) * ONE_SECOND_NS)

    if inside_trace:
        with decision_spans.decision_trace():
            with decision_spans.stage(decision_spans.ACTION):
                with decision_spans.stage(decision_spans.FEATURE_LOG_WRITE):
                    pass
    else:
        with decision_spans.stage(decision_spans.ACTION):
            with decision_spans.stage(decision_spans.FEATURE_LOG_WRITE):
                pass

    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        assert 0 <= span.end_time - span.start_time < ONE_SECOND_NS / 2
