# File: tests/integration/test_console_account_risk.py
# Purpose: The account page gives the stored scores of the account, and tells "never scored" from "cannot say".
"""
The real console app on a real Postgres schema. Redis is a fakeredis client, which behaves like the real one and can
be switched off, to see what the page says then.
"""

from collections.abc import Iterator
from datetime import timedelta
from typing import Any

import fakeredis
import pytest

from features.live_risk_store import write_live_risk
from features.payee_risk_store import AccountRisk, write_payee_risk
from tests.integration.test_console_endpoints import NEWEST, console_app, env, get, insert_transaction

pytestmark = pytest.mark.anyio

__all__ = ["env"]  # the fixture is shared, so it has to be importable from here

OLD_RUN, RUN = "aaaaaaaaaaaaaaaa", "66db9aa439b092ee"
HOUR = timedelta(hours=1)


@pytest.fixture
def server() -> Iterator[fakeredis.FakeServer]:
    """The Redis of the console during one test."""
    server = fakeredis.FakeServer()
    saved = getattr(console_app.state, "redis_client", None)
    console_app.state.redis_client = fakeredis.FakeRedis(server=server)
    yield server
    console_app.state.redis_client = saved


async def account_risk(env: dict[str, Any], account: str) -> dict[str, Any]:
    """The part of the account page that this file is about."""
    response = await get(env, f"/v1/console/bank_0/accounts/{account}")
    assert response.status_code == 200, response.text
    found: dict[str, Any] = response.json()["account_risk"]
    return found


async def test_the_scores_are_those_of_the_accounts_newest_run(
    env: dict[str, Any], server: fakeredis.FakeServer
) -> None:
    """The same account id lived in an older world too. Its scores there belong to somebody else."""
    client = fakeredis.FakeRedis(server=server)
    await insert_transaction(env["connection"], "bank_0", f"{OLD_RUN}-1", "acc_1", "credit", NEWEST - 48 * HOUR)
    await insert_transaction(env["connection"], "bank_0", f"{RUN}-1", "acc_1", "credit", NEWEST)
    write_live_risk(client, OLD_RUN, "bank_0", "acc_1", AccountRisk(NEWEST - 47 * HOUR, 0.99, 3), kept_scores=20)
    write_payee_risk(client, RUN, "bank_0", "acc_1", NEWEST - 12 * HOUR, 0.125, 0)
    write_live_risk(client, RUN, "bank_0", "acc_1", AccountRisk(NEWEST + HOUR, 0.75, 2), kept_scores=20)

    risk = await account_risk(env, "acc_1")
    assert risk["state"] == "scored"
    assert [(point["source"], point["raw_score"], point["rules_fired"]) for point in risk["points"]] == [
        ("day_close", 0.125, 0), ("live", 0.75, 2),
    ]
    assert all(point["moment"].endswith("+05:30") for point in risk["points"])


async def test_an_account_that_was_never_scored_says_none(env: dict[str, Any], server: fakeredis.FakeServer) -> None:
    await insert_transaction(env["connection"], "bank_0", f"{RUN}-1", "acc_1", "credit", NEWEST)
    await insert_transaction(env["connection"], "bank_0", "a-payment-without-a-run", "acc_2", "credit", NEWEST)
    assert await account_risk(env, "acc_1") == {"state": "none", "points": []}
    assert await account_risk(env, "acc_2") == {"state": "none", "points": []}


async def test_a_store_without_an_answer_is_not_the_same_as_no_score(
    env: dict[str, Any], server: fakeredis.FakeServer
) -> None:
    """The payments of the page come from Postgres and are still shown."""
    await insert_transaction(env["connection"], "bank_0", f"{RUN}-1", "acc_1", "credit", NEWEST)
    server.connected = False
    assert await account_risk(env, "acc_1") == {"state": "unavailable", "points": []}


async def test_the_ops_page_answers_with_and_without_a_report(env: dict[str, Any], monkeypatch: Any) -> None:
    from api.v1 import console_ops

    monkeypatch.setattr(console_ops, "REPORT_PATH", console_ops.REPO_ROOT / "nothing.json")
    response = await get(env, "/v1/console/ops")
    assert (response.status_code, response.json()) == (200, {"report": None})
    missing = await get(env, "/v1/console/ops/charts/decisions_alone")
    assert (missing.status_code, missing.json()["error"]["code"]) == (404, "chart_not_found")
