"""
File: tests/unit/test_payee_risk_store.py
Purpose: Unit tests for Redis payee-risk store and model switch resolution under A-075.
"""

import json
import math
from datetime import datetime, timezone

import fakeredis
import pytest

from decisions.payee_visibility import REASON_NO_PRIOR_DAY
from features.payee_risk_store import (
    make_payee_risk_key,
    read_payee_risk,
    resolve_payee_risk_account_model,
    write_payee_risk,
)


def test_missing_key_returns_nan_and_reason():
    """Verifies that reading a nonexistent account returns NaN and REASON_NO_PRIOR_DAY, never 0."""
    client = fakeredis.FakeRedis()
    dec_time = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)

    score, rules_fired, reason = read_payee_risk(
        client,
        run_id="run_001",
        bank_id="bank_0",
        account_id="acc_missing",
        decision_time=dec_time,
    )

    assert math.isnan(score)
    assert score != 0.0
    assert rules_fired is None
    assert reason == REASON_NO_PRIOR_DAY


def test_entry_at_decision_time_is_not_used():
    """Verifies that an entry with snapshot_time exactly equal to decision_time is excluded."""
    client = fakeredis.FakeRedis()
    dec_time = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)

    # Write an entry AT the decision time
    write_payee_risk(
        client,
        run_id="run_001",
        bank_id="bank_0",
        account_id="acc_100",
        snapshot_time=dec_time,
        raw_score=0.75,
        rules_fired=2,
    )

    score, rules_fired, reason = read_payee_risk(
        client,
        run_id="run_001",
        bank_id="bank_0",
        account_id="acc_100",
        decision_time=dec_time,
    )

    assert math.isnan(score)
    assert rules_fired is None
    assert reason == REASON_NO_PRIOR_DAY


def test_three_writes_keep_only_newest_two():
    """Verifies that writing three distinct daily snapshots retains only the newest two."""
    client = fakeredis.FakeRedis()
    day1 = datetime(2026, 11, 26, 18, 30, 0, tzinfo=timezone.utc)
    day2 = datetime(2026, 11, 27, 18, 30, 0, tzinfo=timezone.utc)
    day3 = datetime(2026, 11, 28, 18, 30, 0, tzinfo=timezone.utc)

    # Write day 1, day 2, day 3
    write_payee_risk(client, "run_001", "bank_0", "acc_100", day1, raw_score=0.10, rules_fired=0)
    write_payee_risk(client, "run_001", "bank_0", "acc_100", day2, raw_score=0.20, rules_fired=1)
    write_payee_risk(client, "run_001", "bank_0", "acc_100", day3, raw_score=0.30, rules_fired=2)

    # Reading after day 3 should pick day 3 (0.30, 2)
    after_day3 = datetime(2026, 11, 29, 0, 0, 0, tzinfo=timezone.utc)
    score3, rules3, reason3 = read_payee_risk(client, "run_001", "bank_0", "acc_100", after_day3)
    assert score3 == pytest.approx(0.30)
    assert rules3 == 2
    assert reason3 is None

    # Reading before day 3 but after day 2 should pick day 2 (0.20, 1)
    before_day3 = datetime(2026, 11, 28, 0, 0, 0, tzinfo=timezone.utc)
    score2, rules2, reason2 = read_payee_risk(client, "run_001", "bank_0", "acc_100", before_day3)
    assert score2 == pytest.approx(0.20)
    assert rules2 == 1
    assert reason2 is None

    # Reading before day 2 (where only day 1 would be valid) should find nothing, because day 1 was evicted!
    before_day2 = datetime(2026, 11, 27, 0, 0, 0, tzinfo=timezone.utc)
    score1, rules1, reason1 = read_payee_risk(client, "run_001", "bank_0", "acc_100", before_day2)
    assert math.isnan(score1)
    assert rules1 is None
    assert reason1 == REASON_NO_PRIOR_DAY


def test_same_snapshot_time_written_twice_keeps_one():
    """Verifies that writing the same snapshot_time twice updates/replaces rather than duplicating."""
    client = fakeredis.FakeRedis()
    day1 = datetime(2026, 11, 27, 18, 30, 0, tzinfo=timezone.utc)

    # First write
    write_payee_risk(client, "run_001", "bank_0", "acc_100", day1, raw_score=0.15, rules_fired=1)
    # Second write for same snapshot_time with updated score
    write_payee_risk(client, "run_001", "bank_0", "acc_100", day1, raw_score=0.45, rules_fired=3)

    query_time = datetime(2026, 11, 28, 0, 0, 0, tzinfo=timezone.utc)
    score, rules, reason = read_payee_risk(client, "run_001", "bank_0", "acc_100", query_time)
    assert score == pytest.approx(0.45)
    assert rules == 3
    assert reason is None


def test_keys_of_bank_b_are_never_read_for_bank_a():
    """Verifies strict bank isolation: bank_1 cannot see bank_0 keys."""
    client = fakeredis.FakeRedis()
    snap_time = datetime(2026, 11, 27, 18, 30, 0, tzinfo=timezone.utc)

    write_payee_risk(client, "run_001", "bank_0", "acc_shared", snap_time, raw_score=0.88, rules_fired=3)

    query_time = datetime(2026, 11, 28, 0, 0, 0, tzinfo=timezone.utc)
    # Bank 0 sees the score
    score_b0, _, _ = read_payee_risk(client, "run_001", "bank_0", "acc_shared", query_time)
    assert score_b0 == pytest.approx(0.88)

    # Bank 1 does not see bank 0's score
    score_b1, rules_b1, reason_b1 = read_payee_risk(client, "run_001", "bank_1", "acc_shared", query_time)
    assert math.isnan(score_b1)
    assert rules_b1 is None
    assert reason_b1 == REASON_NO_PRIOR_DAY


def test_malformed_entry_raises_naming_the_key():
    """Verifies a stored entry that is not a dict with snapshot_time raises ValueError naming the key."""
    client = fakeredis.FakeRedis()
    run_id = "run_001"
    bank_id = "bank_0"
    account_id = "acc_malformed"
    dec_time = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)
    key = make_payee_risk_key(run_id, bank_id, account_id)

    # A dict without snapshot_time is not a readable account-day entry.
    client.set(key, json.dumps([{"raw_score": 0.5, "rules_fired": 1}]))
    with pytest.raises(ValueError, match="Malformed payee-risk entry") as excinfo:
        read_payee_risk(client, run_id, bank_id, account_id, dec_time)
    assert key in str(excinfo.value)

    # So is an entry that is not a dict at all.
    client.set(key, json.dumps(["not-a-dict"]))
    with pytest.raises(ValueError, match="Malformed payee-risk entry") as excinfo:
        read_payee_risk(client, run_id, bank_id, account_id, dec_time)
    assert key in str(excinfo.value)


def test_resolve_payee_risk_account_model():
    """Verifies resolve_payee_risk_account_model accepts run_a, refuses run_b, and rejects invalid models."""
    assert resolve_payee_risk_account_model("run_a") == "run_a"
    assert resolve_payee_risk_account_model("RUN_A") == "run_a"

    with pytest.raises(ValueError, match="Run B is not served"):
        resolve_payee_risk_account_model("run_b")

    with pytest.raises(ValueError, match="Unknown payee_risk_account_model"):
        resolve_payee_risk_account_model("run_c")

    with pytest.raises(ValueError, match="payee_risk_account_model must be a string"):
        resolve_payee_risk_account_model(123)  # type: ignore
