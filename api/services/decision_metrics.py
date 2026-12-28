# File: api/services/decision_metrics.py
# Purpose: Counts the payment decisions by how they were made, and how long each one took (Level 24b).
"""
Two metrics about POST /v1/decisions, for the dashboard "Decisions" and for the load report:

    ashfall_decisions_total{bank, path, reason}
        path is "model" (the normal case), "rules" (the planned way out) or "unscored" (the bank has scoring off).
        reason says why the rules had to answer: "overload", "timeout", "incomplete_request" and so on, or "none".
    ashfall_decision_seconds{bank}
        From the start of the request, the check of its signature included, until its answer is stored. This is the
        time the budget of config/evaluation.yaml speaks of (100 ms for 99 of 100), without the caller's network.

An answer that was only repeated for the same Idempotency-Key is counted too, because it costs time as well.
"""

import time
from typing import Any

import orjson
from prometheus_client import Counter, Histogram

__all__ = ["DECISIONS_TOTAL", "DECISION_SECONDS", "note_decision"]

DECISIONS_TOTAL = Counter(
    "ashfall_decisions_total",
    "Payment decisions by the way they were made, and why the rules answered",
    ["bank", "path", "reason"],
)
DECISION_SECONDS = Histogram(
    "ashfall_decision_seconds",
    "Server time of one payment decision, from the read request to the stored answer",
    ["bank"],
    # The upper edges of the counting groups. They are close together around 0.1 because the budget is 100 ms: the
    # share of decisions within the budget can then be read exactly and not only estimated.
    buckets=(0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.125, 0.15, 0.2, 0.3, 0.5, 1.0, 2.5),
)


def note_decision(bank_id: str, response: Any, started: float) -> None:
    """
    Counts one answered decision.

    In: the bank, the finished response, and time.perf_counter() from the start of the request.
    Example: note_decision("bank_0", response, started) 42 ms after the start adds 1 to the counter of its path and
    0.042 to the times.

    How the decision was made is read from the answer itself, so the metric cannot disagree with what the bank got. A
    bank with scoring off gets no decision_path at all, which is counted as "unscored".
    Refused and failed requests never come here: http_requests_total counts those by their status, and a fast refusal
    must not make the decisions look faster than they are.
    """
    answer = orjson.loads(response.body)
    path = answer.get("decision_path", "unscored")
    DECISIONS_TOTAL.labels(bank=bank_id, path=path, reason=answer.get("fallback_reason", "none")).inc()
    DECISION_SECONDS.labels(bank=bank_id).observe(time.perf_counter() - started)
