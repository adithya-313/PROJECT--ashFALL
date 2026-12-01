# File: core/decision_spans.py
# Purpose: Records how long each stage of one payment decision takes, as OpenTelemetry spans and as a small
#          {stage: milliseconds} dictionary that is stored with the decision's feature row (A-077).
#
# Everything here does nothing unless DECISION_STAGE_SPANS_ENABLED is true.
#
# How to use it:
#   with decision_trace():          one per decision request
#       with stage(FEATURE_COMPUTE):    around each piece of work that already happens
#           ...
#
# A span cannot be changed after it has ended, but we only learn that a request was a duplicate (409) near the
# end of the decision. So inside decision_trace() a finished stage is not ended at once: its end time is noted,
# and all spans are ended together when the decision is over, with duplicate=true added if needed.

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from opentelemetry import trace
from opentelemetry.trace import Span

from core.config import config

REGISTRY_WAIT = "decision.registry_wait"
FEATURE_COMPUTE = "decision.feature_compute"
PAYEE_RISK_READ = "decision.payee_risk_read"
MODEL_SCORING = "decision.model_scoring"
FEATURE_LOG_WRITE = "decision.feature_log_write"
ACTION = "decision.action"

STAGE_NAMES = (REGISTRY_WAIT, FEATURE_COMPUTE, PAYEE_RISK_READ, MODEL_SCORING, FEATURE_LOG_WRITE, ACTION)
# registry_wait runs inside feature_compute, and feature_log_write runs inside action. Adding up only the outer
# stages therefore counts every moment once.
OUTER_STAGE_NAMES = (FEATURE_COMPUTE, PAYEE_RISK_READ, MODEL_SCORING, ACTION)

_tracer = trace.get_tracer(__name__)


class DecisionTrace:
    """The stage times and not-yet-ended spans of one decision."""

    def __init__(self) -> None:
        self.stage_times_ms: dict[str, float] = {}
        self.finished_spans: list[tuple[Span, int]] = []
        self.duplicate = False

    def end_spans(self) -> None:
        """Ends every finished span at the moment its stage finished, marking duplicates."""
        for span, end_time_ns in self.finished_spans:
            if self.duplicate:
                span.set_attribute("duplicate", True)
            span.end(end_time=end_time_ns)
        self.finished_spans = []


_current_trace: ContextVar[DecisionTrace | None] = ContextVar("decision_trace", default=None)


@contextmanager
def decision_trace() -> Iterator[None]:
    """
    Groups the stages of one decision. When the block ends (normally or with an error) their spans are ended.
    Does nothing when stage spans are switched off.
    """
    if not config.decision_stage_spans_enabled:
        yield
        return
    current = DecisionTrace()
    token = _current_trace.set(current)
    try:
        yield
    finally:
        current.end_spans()
        _current_trace.reset(token)


@contextmanager
def stage(name: str) -> Iterator[None]:
    """
    Times the block as one decision stage.

    Input: name, one of STAGE_NAMES; any other name raises ValueError.
    Output: a span with that name, and the elapsed milliseconds kept for stored_stage_times().
    Limit: outside decision_trace() the span ends at once, so it cannot be marked as a duplicate later.
    Does nothing when stage spans are switched off. Errors from the block are not caught.
    """
    if name not in STAGE_NAMES:
        raise ValueError(f"unknown decision stage {name!r}")
    if not config.decision_stage_spans_enabled:
        yield
        return
    current = _current_trace.get()
    span = _tracer.start_span(name)
    started = time.perf_counter()
    try:
        with trace.use_span(span, end_on_exit=False):
            yield
    finally:
        if current is None:
            span.end()
        else:
            current.stage_times_ms[name] = (time.perf_counter() - started) * 1000.0
            current.finished_spans.append((span, time.time_ns()))


def mark_duplicate() -> None:
    """Notes that this decision was refused as a duplicate, so all of its spans get duplicate=true."""
    current = _current_trace.get()
    if current is not None:
        current.duplicate = True


def stored_stage_times() -> dict[str, float] | None:
    """The {stage: ms} of the stages finished so far, or None when spans are off or there is no decision trace."""
    current = _current_trace.get()
    if current is None:
        return None
    return dict(current.stage_times_ms)
