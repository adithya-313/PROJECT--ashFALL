# File: tests/unit/test_console_stage_groups.py
# Purpose: Proves the console's stage bucketing and stage-time summing, without a database.
#
# What this file checks, in plain English:
#   1. Every stage constant that core/decision_spans.py defines has a bucket. A new stage added there without a
#      bucket would otherwise reach the console and disappear from its totals silently.
#   2. A stage name the console does not know is an error, never a stage that is quietly dropped.
#   3. A decision with no stage times answers None for both its list and its measured total: no zeros, no guesses.
#   4. The measured total is the plain sum of the stored stages, and the list is in the order the decision ran.
#
# No Postgres and no app are needed: these are pure functions in api/v1/console_service.py.

import pytest

from api.v1 import console_service
from core import decision_spans

#: The stages the decision path runs, in the order core/decision_spans.py declares them.
EXPECTED_ORDER = [
    decision_spans.REGISTRY_WAIT,
    decision_spans.FEATURE_COMPUTE,
    decision_spans.PAYEE_RISK_READ,
    decision_spans.MODEL_SCORING,
    decision_spans.FEATURE_LOG_WRITE,
    decision_spans.ACTION,
]


def test_every_stage_constant_has_a_group() -> None:
    """Every constant in core/decision_spans.STAGE_NAMES is mapped to one of the two console groups."""
    assert set(console_service.STAGE_GROUPS) == set(decision_spans.STAGE_NAMES)
    assert set(console_service.STAGE_GROUPS.values()) == {
        console_service.WAITING_ON_OTHERS,
        console_service.OWN_CODE,
    }


def test_the_stage_groups_are_the_ones_the_architect_named() -> None:
    """The three stages that wait on another service, and the three run by this code, are in their buckets."""
    waiting = {
        decision_spans.REGISTRY_WAIT,
        decision_spans.PAYEE_RISK_READ,
        decision_spans.MODEL_SCORING,
    }
    own_code = {
        decision_spans.FEATURE_COMPUTE,
        decision_spans.FEATURE_LOG_WRITE,
        decision_spans.ACTION,
    }
    for name in waiting:
        assert console_service.stage_group(name) == console_service.WAITING_ON_OTHERS
    for name in own_code:
        assert console_service.stage_group(name) == console_service.OWN_CODE


def test_an_unknown_stage_name_raises() -> None:
    """A stage name the console does not know fails loudly instead of being dropped from the total."""
    with pytest.raises(ValueError, match="unknown decision stage"):
        console_service.stage_group("decision.not_a_real_stage")


def test_an_unknown_stage_in_stored_times_raises() -> None:
    """A stored stage_times_ms holding an unknown stage is refused while it is read."""
    with pytest.raises(ValueError, match="unknown decision stage"):
        console_service.parse_stage_times('{"decision.not_a_real_stage": 1.5}')


def test_no_stage_times_answers_none_not_zero() -> None:
    """A decision with no stored stage times has neither a list nor a measured total."""
    assert console_service.parse_stage_times(None) is None
    assert console_service.stage_times_list(None) is None
    assert console_service.measured_stage_ms(None) is None


def test_measured_total_is_the_sum_of_the_stored_stages() -> None:
    """measured_stage_ms adds up exactly the stages that were stored, and nothing else."""
    stored = console_service.parse_stage_times(
        '{"decision.feature_compute": 10.0, "decision.model_scoring": 20.5, "decision.action": 4.5}'
    )

    assert stored == {
        decision_spans.FEATURE_COMPUTE: 10.0,
        decision_spans.MODEL_SCORING: 20.5,
        decision_spans.ACTION: 4.5,
    }
    assert console_service.measured_stage_ms(stored) == 35.0


def test_stage_list_is_in_run_order_with_its_group() -> None:
    """The list follows the module's declared run order even though JSONB stored the keys in another order."""
    # JSONB in PostgreSQL sorts keys, so the stored text is deliberately not in run order.
    stored = console_service.parse_stage_times(
        '{"decision.action": 1.0, "decision.registry_wait": 2.0, "decision.feature_compute": 3.0}'
    )

    listed = console_service.stage_times_list(stored)

    assert listed is not None
    assert [stage.name for stage in listed] == [
        decision_spans.REGISTRY_WAIT,
        decision_spans.FEATURE_COMPUTE,
        decision_spans.ACTION,
    ]
    assert [stage.group for stage in listed] == [
        console_service.WAITING_ON_OTHERS,
        console_service.OWN_CODE,
        console_service.OWN_CODE,
    ]
    assert [stage.ms for stage in listed] == [2.0, 3.0, 1.0]


def test_all_six_stages_are_listed_in_declared_order() -> None:
    """When every stage is stored, the list is exactly the module's STAGE_NAMES order."""
    stored = {name: float(index) for index, name in enumerate(reversed(EXPECTED_ORDER))}

    listed = console_service.stage_times_list(stored)

    assert listed is not None
    assert [stage.name for stage in listed] == EXPECTED_ORDER


def test_nearest_rank_returns_a_measured_value() -> None:
    """p50 and p95 pick real measurements; the rank is ceil(percentile * n) counted from one."""
    values = [1.0, 2.0, 3.0, 4.0]

    # p50 of 4 values: ceil(0.5 * 4) = 2 -> the 2nd value.
    assert console_service.nearest_rank(values, 0.50) == 2.0
    # p95 of 4 values: ceil(0.95 * 4) = 4 -> the 4th value.
    assert console_service.nearest_rank(values, 0.95) == 4.0
    # A single value is both percentiles of itself.
    assert console_service.nearest_rank([7.5], 0.50) == 7.5
    assert console_service.nearest_rank([7.5], 0.95) == 7.5
    # No measurements at all is None, never zero.
    assert console_service.nearest_rank([], 0.95) is None


def test_ist_conversion_keeps_the_offset() -> None:
    """A stored UTC time is returned in IST text, with the +05:30 offset spelled out."""
    from datetime import datetime, timezone

    text = console_service.to_ist_iso(datetime(2026, 10, 28, 6, 30, tzinfo=timezone.utc))

    assert text == "2026-10-28T12:00:00+05:30"
