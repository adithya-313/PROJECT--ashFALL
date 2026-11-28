"""
WHAT:
    Unit tests for decisions/rules_fallback.py under amendment A-074.
    Validates rules_action mapping, interbank visibility boundaries,
    strict earlier-than temporal lookups, heuristic multi-rule hold actions,
    and temporal parity with evaluation.payment_oof_risk.latest_prior_score.

WHY:
    Level 19 decision policy mandates deterministic fallback behavior.
    If an external bank account cannot be inspected, the payment must not be falsely held.
    Temporal lookups must strictly exclude concurrent snapshots to prevent data leakage.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from decisions.payee_visibility import (
    REASON_BANK_UNKNOWN,
    REASON_NO_PRIOR_DAY,
    REASON_OTHER_BANK,
)
from decisions.rules_fallback import (
    FALLBACK_NO_PAYEE_VIEW,
    RULES_FALLBACK_ACTIVE,
    payee_rules_decision,
    rules_action,
)
from evaluation.payment_oof_risk import (
    AccountDayScore,
    latest_prior_score,
)


def _dt(hour: int, minute: int = 0) -> datetime:
    """Helper creating a fixed timezone-aware UTC datetime on 2026-11-28."""
    return datetime(2026, 11, 28, hour, minute, tzinfo=timezone.utc)


def test_rules_action_mapping() -> None:
    """
    PURPOSE:
        Tests rules_action maps rule trigger counts to appropriate policy actions.
    """
    assert rules_action(0) == "allow"
    assert rules_action(1) == "warn"
    assert rules_action(2) == "hold"
    assert rules_action(3) == "hold"

    with pytest.raises(ValueError, match="fired_count cannot be negative"):
        rules_action(-1)


def test_payee_bank_unknown_allows() -> None:
    """
    PURPOSE:
        Proves that an unknown payee bank produces an 'allow' action
        with reason code 'fallback_no_payee_view' and cause REASON_BANK_UNKNOWN.
    """
    action, reason, cause = payee_rules_decision(
        payee_account_days=[],
        decision_time=_dt(10),
        payee_bank=None,
        payment_bank="BANK_A",
    )
    assert action == "allow"
    assert reason == FALLBACK_NO_PAYEE_VIEW
    assert cause == REASON_BANK_UNKNOWN


def test_payee_at_another_bank_allows_with_fallback_cause() -> None:
    """
    PURPOSE:
        Proves that a payee at a different bank produces an 'allow' action
        with reason code 'fallback_no_payee_view' and cause REASON_OTHER_BANK.
    """
    decision_time = _dt(14)
    # Even if features would trigger rules, another bank cannot be inspected
    account_days = [
        {"snapshot_time": _dt(10), "largest_credit_paise_24h": 999999999, "account_age_days": 1}
    ]

    action, reason, cause = payee_rules_decision(
        payee_account_days=account_days,
        decision_time=decision_time,
        payee_bank="BANK_B",
        payment_bank="BANK_A",
    )

    assert action == "allow"
    assert reason == FALLBACK_NO_PAYEE_VIEW
    assert cause == REASON_OTHER_BANK


def test_same_bank_no_prior_account_day_allows() -> None:
    """
    PURPOSE:
        Proves that a same-bank payee with no account-day snapshots strictly before
        decision_time produces an 'allow' action with cause REASON_NO_PRIOR_DAY.
    """
    decision_time = _dt(10)
    # Only a later account-day exists
    account_days = [
        {"snapshot_time": _dt(12), "largest_credit_paise_24h": 500000}
    ]

    action, reason, cause = payee_rules_decision(
        payee_account_days=account_days,
        decision_time=decision_time,
        payee_bank="BANK_A",
        payment_bank="BANK_A",
    )

    assert action == "allow"
    assert reason == FALLBACK_NO_PAYEE_VIEW
    assert cause == REASON_NO_PRIOR_DAY


def test_account_day_at_decision_time_is_not_used() -> None:
    """
    PURPOSE:
        Proves that an account-day exactly at decision_time is strictly excluded.
    """
    decision_time = _dt(12, 0)
    # Snapshot at exactly 12:00 must NOT be visible
    account_days = [
        {"snapshot_time": _dt(12, 0), "largest_credit_paise_24h": 50000000}
    ]

    action, reason, cause = payee_rules_decision(
        payee_account_days=account_days,
        decision_time=decision_time,
        payee_bank="BANK_A",
        payment_bank="BANK_A",
    )

    assert action == "allow"
    assert reason == FALLBACK_NO_PAYEE_VIEW
    assert cause == REASON_NO_PRIOR_DAY


def test_visible_payee_row_firing_two_rules_holds() -> None:
    """
    PURPOSE:
        Proves that when a payee has a prior account day triggering >= 2 rules,
        the fallback decision yields 'hold' with 'rules_fallback_active'.
    """
    decision_time = _dt(15)
    # Features configured to trigger Rule 2 (large credit new account)
    # and Rule 3 (many payers one day)
    features: dict[str, Any] = {
        "snapshot_time": _dt(10),
        # Rule 2: largest_credit_paise_24h >= large_credit_amount_paise and account_age_days <= new_account_age_days
        "largest_credit_paise_24h": 50000000,
        "account_age_days": 5,
        # Rule 3: distinct_payers_24h >= payer_count
        "distinct_payers_24h": 50,
        # Other features populated to avoid None un-evaluable where needed
        "pass_through_ratio_24h": 0.1,
        "median_credit_to_debit_seconds_7d": 100000.0,
        "current_balance_paise": 50000000,
        "new_device_login_24h": 0,
        "device_change_count_30d": 0,
    }

    action, reason, cause = payee_rules_decision(
        payee_account_days=[features],
        decision_time=decision_time,
        payee_bank="BANK_A",
        payment_bank="BANK_A",
    )

    assert action == "hold"
    assert reason == RULES_FALLBACK_ACTIVE
    assert cause is None


def test_temporal_parity_with_latest_prior_score(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    PURPOSE:
        Proves parity between payee_rules_decision earlier-day search and
        evaluation.payment_oof_risk.latest_prior_score across 20 account-days
        generated with a fixed seed.
    """
    # 1. Build 20 account-days at varied times with fixed seed 42
    rng = random.Random(42)
    base_dt = datetime(2026, 11, 20, 0, 0, tzinfo=timezone.utc)
    offsets = sorted(rng.sample(range(10, 10000), 20))
    account_days = [
        AccountDayScore(
            snapshot_time=base_dt + timedelta(minutes=m),
            score=float(idx) / 20.0,
        )
        for idx, m in enumerate(offsets)
    ]

    # Spy on evaluate_rules to intercept which feature row was selected
    intercepted_row: dict[str, Any] | None = None

    def spy_evaluate_rules(row: Any, config: Any = None) -> Any:
        nonlocal intercepted_row
        intercepted_row = row
        from types import SimpleNamespace
        return SimpleNamespace(fired=[])

    monkeypatch.setattr("decisions.rules_fallback.evaluate_rules", spy_evaluate_rules)

    # Test cases:
    decision_times = [
        base_dt,  # before all days
        account_days[0].snapshot_time,  # exactly equal to first day
        account_days[0].snapshot_time + timedelta(seconds=30),  # between first and second
        account_days[10].snapshot_time,  # exactly equal to day 10
        account_days[10].snapshot_time + timedelta(minutes=1),  # after day 10
        account_days[-1].snapshot_time,  # exactly equal to last day
        account_days[-1].snapshot_time + timedelta(hours=2),  # after all days
    ]

    for dt in decision_times:
        intercepted_row = None
        action, reason, cause = payee_rules_decision(
            payee_account_days=account_days,
            decision_time=dt,
            payee_bank="BANK_A",
            payment_bank="BANK_A",
        )
        oof_pick = latest_prior_score(scores=account_days, decision_time=dt)

        if oof_pick is None:
            assert intercepted_row is None
            assert action == "allow"
            assert reason == FALLBACK_NO_PAYEE_VIEW
            assert cause == REASON_NO_PRIOR_DAY
        else:
            assert intercepted_row is not None
            assert intercepted_row["snapshot_time"] == oof_pick.snapshot_time
