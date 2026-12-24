# File: tests/integration/test_complaint_traces.py
# Purpose: Level 23d: a complaint starts the same trace over HTTP and in-process, and only when it was asked for.
"""
The HTTP route and InProcessBankClient call one function, store_complaint. These tests run both ways into two separate
databases that hold the same payments, and compare what is left behind.
"""

from datetime import timedelta
from typing import Any

import asyncpg
import fakeredis
import orjson
import pytest

import api.v1.bank_service as bank_service
from api.v1.bank_service import InProcessBankClient
from core.config import config
from decisions.money_trace import TracePolicy
from evaluation.ledger_in_memory import LedgerBook
from showcase.level_23_banks import RUN, START, THEFT, Banks, ref
from tests.integration.test_bank_endpoints import EndpointEnv, complaint_payload, post_json
from tests.integration.test_bank_service import env, secondary_schema  # noqa: F401 (fixtures)

pytestmark = pytest.mark.anyio

POLICY = TracePolicy("fifo", 10, 50, 1)
#: What differs between two runs of the same thing: row numbers and the clock of the database.
NOT_COMPARED = {"id", "created_at"}


def the_complaint() -> dict[str, Any]:
    """Sita tells bank_0, an hour after the theft, that she was tricked."""
    return complaint_payload(
        "cmp_both_ways", complainant_account="sita", reported_account="mule-1", payment_ids=[THEFT],
        received_at=(START + timedelta(minutes=60)).isoformat(),
    )


async def two_banks(owner: asyncpg.Connection, pool: asyncpg.Pool) -> Banks:
    """The money goes from Sita at bank_0 to a mule at bank_1, who passes half of it on to a second mule there."""
    banks = Banks(owner, pool, fakeredis.FakeRedis(), POLICY)
    home = LedgerBook(START, {"sita": 9_000_000}, bank="bank_0")
    home.pay_away(0, THEFT, "sita", 5_000_000, "bank_1")
    away = LedgerBook(START, {"mule-1": 0, "mule-2": 0}, bank="bank_1")
    away.pay_in(0, THEFT, "mule-1", 5_000_000, "bank_0")
    away.pay(10, ref("a"), "mule-1", "mule-2", 2_500_000)
    await banks.load(home, {"sita": 0.0})
    await banks.load(away, {"mule-1": 0.9, "mule-2": 0.9})
    return banks


async def left_behind(banks: Banks) -> dict[str, list[dict[str, Any]]]:
    """Everything a complaint can lead to, without row numbers and database times."""
    tables = ("bank_complaints", "traces", "trace_holds", "decisions", "actions", "analyst_cases")
    return {
        table: [
            {name: value for name, value in row.items() if name not in NOT_COMPARED}
            for row in await banks.rows(f"SELECT * FROM {table} ORDER BY id")
        ]
        for table in tables
    }


async def test_a_complaint_leads_to_the_same_trace_over_http_and_in_process(
    env: EndpointEnv, secondary_schema: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    from api.main import app

    over_http = await two_banks(env.connection, app.state.db_pool)
    in_process = await two_banks(*secondary_schema)

    monkeypatch.setattr(config, "money_tracer_enabled", True)
    response = await post_json(env, "bank_0", "/v1/complaints", the_complaint(), "idem_complaint_00001")
    assert response.status_code == 201
    # From here on the environment says "off", so the second trace can only come from the client's own option.
    monkeypatch.setattr(config, "money_tracer_enabled", False)
    client = InProcessBankClient(secondary_schema[1], "bank_0", env.clock, trace_complaints=True)
    outcome = await client.post("/v1/complaints", orjson.dumps(the_complaint()), "idem_complaint_00001")
    assert (outcome.status, outcome.body) == (201, response.json())

    assert await over_http.settle() == await in_process.settle()
    first, second = await left_behind(over_http), await left_behind(in_process)
    assert first == second
    # There was something to compare: both banks traced, and both mules are under a lien.
    assert [trace["status"] for trace in first["traces"]] == ["complete", "complete"]
    assert sorted(action["account_id"] for action in first["actions"]) == ["mule-1", "mule-2"]


async def test_the_environment_switch_does_not_reach_the_in_process_client(
    env: EndpointEnv, secondary_schema: Any, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """MONEY_TRACER_ENABLED was left on. A replay or a dataset build must not notice (A-080)."""
    connection, pool = secondary_schema
    monkeypatch.setattr(config, "money_tracer_enabled", True)
    client = InProcessBankClient(pool, "bank_0", env.clock)
    outcome = await client.post("/v1/complaints", orjson.dumps(the_complaint()), "idem_complaint_00001")
    assert outcome.status == 201
    assert await connection.fetchval("SELECT count(*) FROM bank_complaints") == 1
    assert await connection.fetchval("SELECT count(*) FROM traces") == 0


@pytest.mark.parametrize("over_http", [True, False], ids=["http", "in-process"])
async def test_a_complaint_whose_trace_fails_is_not_stored(
    env: EndpointEnv, monkeypatch: pytest.MonkeyPatch, over_http: bool  # noqa: F811
) -> None:
    """Both are one transaction: the bank is told that it failed, and its retry stores the complaint with its trace."""
    from api.main import app

    real_request_trace = bank_service.request_trace
    monkeypatch.setattr(config, "money_tracer_enabled", True)
    client = InProcessBankClient(app.state.db_pool, "bank_0", env.clock, trace_complaints=True)

    async def send() -> Any:
        if over_http:
            return await post_json(env, "bank_0", "/v1/complaints", the_complaint(), "idem_complaint_00001")
        return await client.post("/v1/complaints", orjson.dumps(the_complaint()), "idem_complaint_00001")

    async def broken(*_: Any) -> int:
        raise RuntimeError("the trace could not be written")

    monkeypatch.setattr(bank_service, "request_trace", broken)
    with pytest.raises(RuntimeError, match="could not be written"):
        await send()
    assert await env.connection.fetchval("SELECT count(*) FROM bank_complaints") == 0

    monkeypatch.setattr(bank_service, "request_trace", real_request_trace)
    await send()
    [trace] = await env.connection.fetch("SELECT run_id, complaint_id FROM traces")
    assert (trace["run_id"], trace["complaint_id"]) == (RUN, "cmp_both_ways")
    assert await env.connection.fetchval("SELECT count(*) FROM bank_complaints") == 1
