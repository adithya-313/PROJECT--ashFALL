# File: tests/unit/test_account_risk_history.py
# Purpose: The history of an account's scores is complete, in order, and says where each score came from (Level 24u).

from datetime import datetime, timedelta, timezone

import fakeredis
import pytest
import redis

from features import account_risk_history
from features.account_risk_history import read_risk_history
from features.live_risk_store import write_live_risk
from features.payee_risk_store import AccountRisk, write_payee_risk

RUN, BANK, ACCOUNT = "66db9aa439b092ee", "bank_0", "acc_1"
MIDNIGHT = datetime(2026, 9, 5, 0, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
HOUR = timedelta(hours=1)


@pytest.fixture
def store() -> fakeredis.FakeRedis:
    """Two closed days and three live scores of one account, and a live score of its neighbour."""
    client = fakeredis.FakeRedis()
    write_payee_risk(client, RUN, BANK, ACCOUNT, MIDNIGHT - 24 * HOUR, 0.1, 0)
    write_payee_risk(client, RUN, BANK, ACCOUNT, MIDNIGHT, 0.2, 1)
    for hours, score in ((0, 0.25), (3, 0.6), (9, 0.9)):
        write_live_risk(client, RUN, BANK, ACCOUNT, AccountRisk(MIDNIGHT + hours * HOUR, score, 2), kept_scores=20)
    write_live_risk(client, RUN, BANK, "acc_2", AccountRisk(MIDNIGHT + HOUR, 0.99, 2), kept_scores=20)
    return client


def test_both_stores_are_read_completely_and_in_order(store: fakeredis.FakeRedis) -> None:
    history = read_risk_history(store, RUN, BANK, ACCOUNT)
    assert [(score.source, score.raw_score) for score in history] == [
        ("day_close", 0.1), ("day_close", 0.2), ("live", 0.25), ("live", 0.6), ("live", 0.9),
    ]
    assert history[-1].moment == MIDNIGHT + 9 * HOUR


@pytest.mark.parametrize(("run", "bank", "account"), [
    ("ffffffffffffffff", BANK, ACCOUNT), (RUN, "bank_1", ACCOUNT), (RUN, BANK, "acc_3"),
])
def test_another_run_bank_or_account_sees_nothing(
    store: fakeredis.FakeRedis, run: str, bank: str, account: str
) -> None:
    assert read_risk_history(store, run, bank, account) == []


def test_a_store_that_never_ends_cannot_keep_the_page_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    same = AccountRisk(MIDNIGHT, 0.5, 0, source="live")
    monkeypatch.setattr(account_risk_history, "read_live_risk", lambda *_: same)
    monkeypatch.setattr(account_risk_history, "read_day_close_risk", lambda *_: None)
    assert len(read_risk_history(None, RUN, BANK, ACCOUNT)) == account_risk_history.MOST_SCORES_PER_STORE


def test_a_store_without_an_answer_is_an_error_and_not_an_empty_history() -> None:
    server = fakeredis.FakeServer()
    server.connected = False
    with pytest.raises(redis.RedisError):
        read_risk_history(fakeredis.FakeRedis(server=server), RUN, BANK, ACCOUNT)
