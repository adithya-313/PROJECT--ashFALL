# File: tests/unit/test_live_risk_store.py
# Purpose: Level 23c: live scores are kept apart from the day-close scores, and only the right one is ever read.
"""Unit tests for features/live_risk_store.py, on fakeredis."""

import math
from datetime import datetime, timedelta
from typing import Any

import fakeredis
import pytest

from features.account_summaries import IST
from features.live_risk_store import (
    live_risk_key,
    newest_live_moment,
    read_live_risk,
    read_newest_risk,
    write_live_risk,
)
from features.payee_risk_store import AccountRisk, make_payee_risk_key, read_payee_risk, write_payee_risk

RUN = "66db9aa439b092ee"
BANK = "bank_0"
ACCOUNT = "acc_1"
NOON = datetime(2026, 9, 5, 12, 0, tzinfo=IST)
MIDNIGHT = datetime(2026, 9, 5, 0, 0, tzinfo=IST)
HOUR = timedelta(hours=1)


@pytest.fixture
def client() -> Any:
    return fakeredis.FakeRedis()


def write(client: Any, moment: datetime, score: float, account: str = ACCOUNT) -> None:
    write_live_risk(client, RUN, BANK, account, AccountRisk(moment, score, 1), kept_scores=3)


def test_the_newest_score_strictly_before_the_moment_is_read(client: Any) -> None:
    for hours, score in ((0, 0.1), (1, 0.2), (2, 0.3)):
        write(client, NOON + hours * HOUR, score)

    assert read_live_risk(client, RUN, BANK, ACCOUNT, NOON) is None, "a score of the same moment was used"
    assert read_live_risk(client, RUN, BANK, ACCOUNT, NOON + timedelta(microseconds=1)) == AccountRisk(NOON, 0.1, 1)
    assert read_live_risk(client, RUN, BANK, ACCOUNT, NOON + 2 * HOUR) == AccountRisk(NOON + HOUR, 0.2, 1)
    assert newest_live_moment(client, RUN, BANK, ACCOUNT) == NOON + 2 * HOUR


def test_the_same_moment_is_replaced_and_the_oldest_scores_are_forgotten(client: Any) -> None:
    write(client, NOON, 0.1)
    write(client, NOON, 0.9)
    assert client.zcard(live_risk_key(RUN, BANK, ACCOUNT)) == 1
    assert read_live_risk(client, RUN, BANK, ACCOUNT, NOON + HOUR) == AccountRisk(NOON, 0.9, 1)

    for hours in (1, 2, 3):
        write(client, NOON + hours * HOUR, 0.5)
    assert client.zcard(live_risk_key(RUN, BANK, ACCOUNT)) == 3
    assert read_live_risk(client, RUN, BANK, ACCOUNT, NOON + HOUR) is None


def test_runs_banks_and_accounts_do_not_share_scores(client: Any) -> None:
    write(client, NOON, 0.4)
    later = NOON + HOUR
    assert read_live_risk(client, "0000000000000000", BANK, ACCOUNT, later) is None
    assert read_live_risk(client, RUN, "bank_1", ACCOUNT, later) is None
    assert read_live_risk(client, RUN, BANK, "acc_2", later) is None


def test_payment_decisions_never_see_a_live_score(client: Any) -> None:
    """The day-close key stays as it was, and its reader finds nothing new (A-079 b, c)."""
    write_payee_risk(client, RUN, BANK, ACCOUNT, MIDNIGHT - 24 * HOUR, 0.2, 0)
    write_payee_risk(client, RUN, BANK, ACCOUNT, MIDNIGHT, 0.3, 0)
    stored = client.get(make_payee_risk_key(RUN, BANK, ACCOUNT))
    for hours in range(5):
        write(client, NOON + hours * HOUR, 0.99)

    assert client.get(make_payee_risk_key(RUN, BANK, ACCOUNT)) == stored
    assert read_payee_risk(client, RUN, BANK, ACCOUNT, NOON + 9 * HOUR) == (0.3, 0, None)
    assert math.isnan(read_payee_risk(client, RUN, BANK, "acc_2", NOON)[0])


def test_the_newer_of_the_two_stores_wins_and_the_switch_decides(client: Any) -> None:
    def newest(before: datetime, live: bool) -> AccountRisk | None:
        return read_newest_risk(client, RUN, BANK, ACCOUNT, before, live_scores=live)

    assert newest(NOON, True) is None
    write(client, NOON, 0.9)
    later = NOON + HOUR
    assert newest(later, False) is None, "the switch is off, yet a live score was read"
    assert newest(later, True) == AccountRisk(NOON, 0.9, 1)

    write_payee_risk(client, RUN, BANK, ACCOUNT, MIDNIGHT, 0.2, 0)
    assert newest(later, False) == AccountRisk(MIDNIGHT, 0.2, 0)
    assert newest(later, True) == AccountRisk(NOON, 0.9, 1)
    next_midnight = MIDNIGHT + 24 * HOUR
    write_payee_risk(client, RUN, BANK, ACCOUNT, next_midnight, 0.4, 0)
    assert newest(next_midnight + HOUR, True) == AccountRisk(next_midnight, 0.4, 0)


@pytest.mark.parametrize("score", [math.nan, -0.1, 1.1])
def test_a_score_outside_0_to_1_is_refused(client: Any, score: float) -> None:
    with pytest.raises(ValueError, match="raw_score"):
        write(client, NOON, score)


def test_a_moment_without_a_timezone_and_an_empty_id_are_refused(client: Any) -> None:
    with pytest.raises(ValueError, match="timezone"):
        write(client, datetime(2026, 9, 5), 0.5)
    with pytest.raises(ValueError, match="account_id"):
        write(client, NOON, 0.5, account="")
