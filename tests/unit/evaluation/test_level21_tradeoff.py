# File: tests/unit/evaluation/test_level21_tradeoff.py
# Purpose: Unit tests for evaluation/level21_tradeoff.py with hand-made rows and no dataset files.
"""
What these tests check
    evaluation.level21_tradeoff.simulate_policy turns account-day snapshot rows and complaint labels into one
    policy outcome. These tests use the real committed cost policy and evaluation config and prove:

    a) A mule with 2 fraud complaints and p=0.95: least_harm k=1 protects money, freeze_only t=0.9 freezes.
    b) A genuine shop with one complaint gets at most an amount-scoped action, and its lien days appear in
       genuine_restriction_days with the right persona weight (retiree weight 2, default weight 1).
    c) An active action blocks a re-decision the next day and allows one after expiry; no_action does not block.
    d) A dataset manifest whose split is not "test" is refused.
    e) A label arriving exactly at snapshot_time is ignored, so the outcome equals the no-label outcome.
    f) A fraud complaint naming a payment with no disputed amount raises ValueError, never zero.
    g) (f) One mule delayed on five days counts protected money once (max 20,000, not 100,000).
    h) (g) Two mules protected 20,000 and 50,000 count 70,000 together.
    i) (h) A genuine account frozen counts restrictive; a genuine account only warned counts warned, not
       restrictive.

How to run
    py -3.12 -m pytest tests/unit/evaluation/test_level21_tradeoff.py -q -p no:cacheprovider
    py -3.12 -m pytest tests/unit/decisions/test_action_chooser.py -q -p no:cacheprovider
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from decisions.action_config import DecisionCosts, load_decision_costs
from evaluation.level21_tradeoff import (
    FREEZE_ONLY,
    LEAST_HARM,
    LabelRow,
    Policy,
    SnapshotRow,
    load_test_manifest,
    simulate_policy,
)

COSTS: DecisionCosts = load_decision_costs()
DAY_ZERO = datetime(2026, 9, 2, 12, 0, tzinfo=timezone.utc)
ACCOUNT_KEY = ("world-1", "acct-1")


def _roles(role: str) -> Any:
    """Returns a role lookup that gives every account the same truth role."""
    return lambda world_id, account_id, moment: role


def _personas(persona: str) -> Any:
    """Returns a persona lookup that gives every account the same persona name."""
    return lambda world_id, account_id: persona


def _row(
    snapshot_time: datetime,
    probability: float,
    balance_paise: int,
    account_type: str,
) -> SnapshotRow:
    """Builds one snapshot row for the shared test account."""
    return SnapshotRow(
        bank_id="bank-1",
        snapshot_time=snapshot_time,
        mule_probability=probability,
        balance_paise=balance_paise,
        account_type=account_type,
    )


def _fraud_label(label_id: str, arrival_time: datetime, payment_id: str) -> LabelRow:
    """Builds one fraud complaint label naming one payment."""
    return LabelRow(
        label_id=label_id,
        arrival_time=arrival_time,
        source="complaint",
        verdict="fraud",
        payment_ids=(payment_id,),
    )


def test_mule_with_two_complaints_is_protected_and_freeze_baseline_freezes() -> None:
    """
    (a) Mule, person, balance 1,000,000 paise, p=0.95, two complaints of 100,000 paise each.

    With two complaints and p=0.95 the freeze is allowed and cheapest for least_harm k=1 (freeze expected
    harm: 0 fraud + 0.05 * 30 * 50,000 * 1.0 * 1 + 30,000 analyst = 105,000 paise). freeze_only t=0.9
    freezes because complaints 2 >= 2 and p 0.95 >= 0.9.
    """
    rows = {ACCOUNT_KEY: [_row(DAY_ZERO, 0.95, 1_000_000, "person")]}
    labels = {
        ACCOUNT_KEY: [
            _fraud_label("c1", DAY_ZERO - timedelta(days=1), "pay-1"),
            _fraud_label("c2", DAY_ZERO - timedelta(days=1), "pay-2"),
        ]
    }
    disputed = {"c1": 100_000, "c2": 100_000}

    least_harm = simulate_policy(
        rows, labels, disputed, _roles("mule"), _personas("unknown"), COSTS, Policy(LEAST_HARM, 1.0)
    )
    freeze_only = simulate_policy(
        rows, labels, disputed, _roles("mule"), _personas("unknown"), COSTS, Policy(FREEZE_ONLY, 0.9)
    )

    assert least_harm.decisions_by_action == {"full_account_freeze": 1}
    assert least_harm.money_protected_paise == 1_000_000
    assert least_harm.accounts_touched == 1
    assert least_harm.genuine_restriction_days == 0.0
    assert freeze_only.decisions_by_action == {"full_account_freeze": 1}
    assert freeze_only.money_protected_paise == 1_000_000
    assert freeze_only.genuine_restriction_days == 0.0


def test_genuine_shop_one_complaint_is_amount_scoped_and_weighted_by_persona() -> None:
    """
    (b) Genuine shop, balance 1,000,000 paise, p=0.9, one complaint of 500,000 paise.

    The A2 rule limits a shop to amount-scoped actions, and the lien wins: protected 500,000;
    fraud 0.9 * 500,000 = 450,000; genuine 0.1 * 30 * 50,000 * 2 (shop) * (500,000 / 1,000,000) = 150,000;
    total 600,000, below the short delay's 720,400 and the warning's 810,100. The outcome counts
    restriction_days 30 x restricted_share 0.5 x persona weight: 30.0 for a retiree (weight 2), 15.0 for
    an unknown persona (weight 1).
    """
    rows = {ACCOUNT_KEY: [_row(DAY_ZERO, 0.9, 1_000_000, "shop")]}
    labels = {ACCOUNT_KEY: [_fraud_label("c1", DAY_ZERO - timedelta(days=1), "pay-1")]}
    disputed = {"c1": 500_000}

    retiree = simulate_policy(
        rows, labels, disputed, _roles("genuine"), _personas("retiree"), COSTS, Policy(LEAST_HARM, 1.0)
    )
    unknown = simulate_policy(
        rows, labels, disputed, _roles("genuine"), _personas("unknown"), COSTS, Policy(LEAST_HARM, 1.0)
    )

    assert retiree.decisions_by_action == {"lien_on_disputed_amount": 1}
    assert COSTS.actions["lien_on_disputed_amount"].scope == "amount_only"
    assert retiree.genuine_shop_liens == 1
    assert retiree.genuine_restriction_days == pytest.approx(30.0)
    assert unknown.genuine_restriction_days == pytest.approx(15.0)
    assert retiree.money_protected_paise == 0
    assert unknown.money_protected_paise == 0


def test_active_action_blocks_next_day_and_allows_after_expiry() -> None:
    """
    (c) freeze_only t=0.9 with a 30-day freeze: day 0 freezes, day 1 is skipped, and day 31 decides again.

    Without complaints freeze_only chooses no_action every day, so no day is blocked.
    """
    labels = {
        ACCOUNT_KEY: [
            _fraud_label("c1", DAY_ZERO - timedelta(days=1), "pay-1"),
            _fraud_label("c2", DAY_ZERO - timedelta(days=1), "pay-2"),
        ]
    }
    disputed = {"c1": 100_000, "c2": 100_000}
    rows = {
        ACCOUNT_KEY: [
            _row(DAY_ZERO, 0.95, 1_000_000, "person"),
            _row(DAY_ZERO + timedelta(days=1), 0.95, 1_000_000, "person"),
            _row(DAY_ZERO + timedelta(days=31), 0.95, 1_000_000, "person"),
        ]
    }

    blocked = simulate_policy(
        rows, labels, disputed, _roles("mule"), _personas("unknown"), COSTS, Policy(FREEZE_ONLY, 0.9)
    )
    assert blocked.decisions_by_action == {"full_account_freeze": 2}

    rows_without_complaints = {
        ACCOUNT_KEY: [
            _row(DAY_ZERO, 0.95, 1_000_000, "person"),
            _row(DAY_ZERO + timedelta(days=1), 0.95, 1_000_000, "person"),
        ]
    }
    unblocked = simulate_policy(
        rows_without_complaints,
        {},
        {},
        _roles("mule"),
        _personas("unknown"),
        COSTS,
        Policy(FREEZE_ONLY, 0.9),
    )
    assert unblocked.decisions_by_action == {"no_action": 2}


def test_non_test_manifest_split_is_refused(tmp_path: Path) -> None:
    """(d) load_test_manifest reads manifest.json and refuses a split that is not "test"."""
    (tmp_path / "manifest.json").write_text(
        json.dumps({"split": "validation", "worlds": [{"world_id": "validation-0000"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not 'test'"):
        load_test_manifest(tmp_path)

    (tmp_path / "manifest.json").write_text(
        json.dumps({"split": "test", "worlds": [{"world_id": "test-0000"}]}),
        encoding="utf-8",
    )
    manifest = load_test_manifest(tmp_path)
    assert manifest["split"] == "test"


def test_label_arriving_exactly_at_snapshot_time_is_ignored() -> None:
    """
    (e) A fraud complaint whose arrival_time equals snapshot_time is not held at that snapshot.

    Person, balance 1,000,000, p=0.9, one complaint arriving exactly at the snapshot: the complaint is
    ignored, so the choice is the short delay (720,200 paise) and equals the outcome with no labels at all.
    """
    rows = {ACCOUNT_KEY: [_row(DAY_ZERO, 0.9, 1_000_000, "person")]}
    exact_label = {ACCOUNT_KEY: [_fraud_label("c1", DAY_ZERO, "pay-1")]}
    disputed = {"c1": 500_000}

    with_label = simulate_policy(
        rows, exact_label, disputed, _roles("genuine"), _personas("unknown"), COSTS, Policy(LEAST_HARM, 1.0)
    )
    without_label = simulate_policy(
        rows, {}, {}, _roles("genuine"), _personas("unknown"), COSTS, Policy(LEAST_HARM, 1.0)
    )
    earlier_label = simulate_policy(
        rows,
        {ACCOUNT_KEY: [_fraud_label("c1", DAY_ZERO - timedelta(seconds=1), "pay-1")]},
        disputed,
        _roles("genuine"),
        _personas("unknown"),
        COSTS,
        Policy(LEAST_HARM, 1.0),
    )

    assert with_label == without_label
    assert with_label.decisions_by_action == {"short_payment_delay": 1}
    assert earlier_label.decisions_by_action == {"lien_on_disputed_amount": 1}


def test_missing_disputed_payment_raises_instead_of_zero() -> None:
    """(f) A fraud complaint naming a payment with no disputed amount raises ValueError, never counts zero."""
    rows = {ACCOUNT_KEY: [_row(DAY_ZERO, 0.9, 1_000_000, "person")]}
    labels = {ACCOUNT_KEY: [_fraud_label("c1", DAY_ZERO - timedelta(days=1), "missing-payment")]}

    with pytest.raises(ValueError, match="no disputed amount"):
        simulate_policy(rows, labels, {}, _roles("genuine"), _personas("unknown"), COSTS, Policy(LEAST_HARM, 1.0))


def test_one_mule_delayed_five_days_counts_protected_money_once() -> None:
    """
    (f) One mule account, balance 100,000 paise, short_payment_delay (20% protected = 20,000) on five
    consecutive days: money_protected_paise is the maximum single-decision amount, 20,000, not 100,000.
    """
    rows = {ACCOUNT_KEY: [_row(DAY_ZERO + timedelta(days=offset), 0.95, 100_000, "person") for offset in range(5)]}

    outcome = simulate_policy(rows, {}, {}, _roles("mule"), _personas("unknown"), COSTS, Policy(LEAST_HARM, 1.0))

    assert outcome.decisions_by_action == {"short_payment_delay": 5}
    assert outcome.money_protected_paise == 20_000
    assert outcome.illicit_accounts_total == 1
    assert outcome.illicit_accounts_actioned == 1


def test_two_mules_count_their_max_protected_money_together() -> None:
    """(g) Two mule accounts protected 20,000 and 50,000 paise count 70,000 paise together."""
    rows = {
        ("world-1", "acct-1"): [_row(DAY_ZERO, 0.95, 100_000, "person")],
        ("world-1", "acct-2"): [_row(DAY_ZERO, 0.95, 250_000, "person")],
    }

    outcome = simulate_policy(rows, {}, {}, _roles("mule"), _personas("unknown"), COSTS, Policy(LEAST_HARM, 1.0))

    assert outcome.money_protected_paise == 70_000
    assert outcome.illicit_accounts_total == 2
    assert outcome.illicit_accounts_actioned == 2


def test_genuine_accounts_count_restrictive_and_warned_separately() -> None:
    """
    (h) A genuine account frozen counts as restrictive; a genuine shop only warned counts as warned or
    delayed and not restrictive.

    Freeze case: person, p=0.97, balance 5,000,000, three complaints, genuine role -> full_account_freeze.
    Warning case: shop, p=0.05, balance 300,000, no complaints, genuine role -> pre_payment_warning.
    """
    freeze_key = ("world-1", "acct-frozen")
    freeze_rows = {freeze_key: [_row(DAY_ZERO, 0.97, 5_000_000, "person")]}
    freeze_labels = {
        freeze_key: [
            _fraud_label("c1", DAY_ZERO - timedelta(days=1), "pay-1"),
            _fraud_label("c2", DAY_ZERO - timedelta(days=1), "pay-2"),
            _fraud_label("c3", DAY_ZERO - timedelta(days=1), "pay-3"),
        ]
    }
    freeze_disputed = {"c1": 100_000, "c2": 150_000, "c3": 50_000}

    frozen = simulate_policy(
        freeze_rows,
        freeze_labels,
        freeze_disputed,
        _roles("genuine"),
        _personas("unknown"),
        COSTS,
        Policy(LEAST_HARM, 1.0),
    )
    assert frozen.decisions_by_action == {"full_account_freeze": 1}
    assert frozen.genuine_accounts_actioned_restrictive == 1
    assert frozen.genuine_accounts_warned_or_delayed == 0

    warn_key = ("world-1", "acct-warned")
    warn_rows = {warn_key: [_row(DAY_ZERO, 0.05, 300_000, "shop")]}
    warned = simulate_policy(warn_rows, {}, {}, _roles("genuine"), _personas("unknown"), COSTS, Policy(LEAST_HARM, 1.0))
    assert warned.decisions_by_action == {"pre_payment_warning": 1}
    assert warned.genuine_accounts_warned_or_delayed == 1
    assert warned.genuine_accounts_actioned_restrictive == 0
