# File: tests/unit/test_slow_decisions.py
# Purpose: The search for the slow part of a decision counts every millisecond once and finds the part that differs.

from typing import Any

import pytest

from benchmarks.slow_decisions import read_trace, summarise


def _span(name: str, began_ms: float, ended_ms: float) -> dict[str, Any]:
    return {"name": name, "startTimeUnixNano": str(int(began_ms * 1e6)), "endTimeUnixNano": str(int(ended_ms * 1e6))}


@pytest.mark.parametrize("group", ["batches", "resourceSpans"])
def test_the_parts_of_a_trace_add_up_to_the_whole_request(group: str) -> None:
    """Both names that Tempo gives its outer list are read. The two inner parts are listed but not added."""
    spans = [
        _span("POST /v1/decisions", 1000, 1045), _span("POST /v1/decisions http send", 1044, 1045),
        _span("decision.feature_compute", 1004, 1021), _span("decision.registry_wait", 1005, 1015),
        _span("decision.payee_risk_read", 1022, 1023), _span("decision.model_scoring", 1023, 1030),
        _span("decision.action", 1031, 1038), _span("decision.feature_log_write", 1032, 1034),
    ]
    found = read_trace({group: [{"scopeSpans": [{"spans": spans[:3]}, {"spans": spans[3:]}]}]})
    assert found["total_ms"] == 45.0
    parts = found["parts_ms"]
    assert parts == {
        "before": 4.0, "feature_compute": 17.0, "registry_wait": 10.0, "payee_risk_read": 1.0, "model_scoring": 7.0,
        "action": 7.0, "feature_log_write": 2.0, "between": 2.0, "after": 7.0,
    }
    inner = parts["registry_wait"] + parts["feature_log_write"]
    assert sum(parts.values()) - inner == found["total_ms"]


def test_a_trace_without_a_decision_is_refused() -> None:
    with pytest.raises(ValueError, match="no request"):
        read_trace({"batches": [{"scopeSpans": [{"spans": [_span("GET /health", 0, 1)]}]}]})


def test_the_slow_part_shows_in_the_slowest_and_not_in_the_usual_decisions() -> None:
    """38 usual decisions of 40 ms, and two in which the database took 90 ms longer, 10 seconds apart."""
    def one(second: int, action_ms: float) -> dict[str, Any]:
        parts = {"action": action_ms, "before": 30.0}
        return {"started_ns": second * 10**9, "total_ms": action_ms + 30.0, "parts_ms": parts}

    usual, slow = [one(second, 10.0) for second in range(38)], [one(15, 100.0), one(25, 100.0)]
    found = summarise(usual + slow, started_ns=5 * 10**9)
    assert (found["usual_ms"]["action"], found["slowest_ms"]["action"]) == (10.0, 100.0)
    assert found["usual_ms"]["before"] == found["slowest_ms"]["before"] == 30.0
    assert [one["at_second"] for one in found["slowest"][:2]] == [10.0, 20.0]
