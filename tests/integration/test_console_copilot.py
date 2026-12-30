# File: tests/integration/test_console_copilot.py
# Purpose: The copilot panel gets exactly what is stored, never a text that failed its check, and newer scores apart.

from collections.abc import AsyncIterator
from datetime import timedelta
from typing import Any

import asyncpg
import fakeredis
import httpx
import pytest

from api.main import app, include_console_routes
from decisions.case_copilot import explain_case, explain_new_cases
from decisions.trace_store import bank_session
from features.live_risk_store import write_live_risk
from features.payee_risk_store import AccountRisk
from showcase.level_23_banks import RUN, START, Banks
from tests.integration.conftest import get_test_database_url
from tests.integration.test_case_copilot import cases_with_reasons, copilot, dutiful, stored
from tests.integration.test_trace_actions import banks as banks

# ruff: noqa: F811  (pytest finds the imported fixture "banks" by the name of the argument)
pytestmark = pytest.mark.anyio


@pytest.fixture
async def console(banks: Banks, isolated_schema: Any) -> AsyncIterator[httpx.AsyncClient]:
    """The real console app on the banks' own schema and Redis."""
    if not any(getattr(route, "path", "").endswith("/explanation") for route in app.routes):
        include_console_routes(app)
    saved = {name: getattr(app.state, name, None) for name in ("db_pool", "redis_client")}
    async with asyncpg.create_pool(
        get_test_database_url(), min_size=1, max_size=2, server_settings={"search_path": isolated_schema[1]}
    ) as pool:
        app.state.db_pool, app.state.redis_client = pool, banks.redis
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://console") as client:
            yield client
    for name, value in saved.items():
        setattr(app.state, name, value)


async def read(console: httpx.AsyncClient, case_id: int, bank: str = "bank_1") -> dict[str, Any]:
    """What the panel gets for a case."""
    response = await console.get(f"/v1/console/{bank}/cases/{case_id}/explanation")
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


async def test_the_panel_gets_the_stored_text_with_every_check(banks: Banks, console: httpx.AsyncClient) -> None:
    case_id = (await cases_with_reasons(banks))["mule-1"]
    await explain_new_cases(bank_session(banks.pool, "bank_1"), "bank_1", copilot())
    row, body = await stored(banks, case_id), await read(console, case_id)
    assert (body["state"], body["reasons"]) == ("checked", "verified")
    assert (body["sentences"], body["cautions"]) == (row["sentences"], row["cautions"])
    assert [(claim["fact"], claim["shown"], claim["verified"]) for claim in body["claims"]] == [
        (claim["fact"], claim["shown"], claim["verified"]) for claim in row["claims"]
    ]
    [decision] = await banks.rows(
        f"SELECT d.mule_probability, d.risk_source FROM decisions d JOIN analyst_cases c ON c.decision_id = d.id "
        f"WHERE c.id = {case_id}"
    )
    assert (body["score"]["probability"], body["score"]["source"]) == tuple(decision.values())
    assert body["score"]["raw_score"] == 0.9
    assert body["since_then"] == {"state": "none", "points": []}
    assert body["prompt"] == "analyst_copilot v2"


async def test_newer_scores_stand_apart_and_change_nothing_else(banks: Banks, console: httpx.AsyncClient) -> None:
    case_id = (await cases_with_reasons(banks))["mule-1"]
    await explain_new_cases(bank_session(banks.pool, "bank_1"), "bank_1", copilot())
    before = await read(console, case_id)
    write_live_risk(
        banks.redis, RUN, "bank_1", "mule-1", AccountRisk(START + timedelta(days=2), 0.1234, 0), kept_scores=5
    )
    after = await read(console, case_id)
    assert [(point["source"], point["raw_score"]) for point in after["since_then"]["points"]] == [("live", 0.1234)]
    assert {**after, "since_then": None} == {**before, "since_then": None}


async def test_a_text_that_failed_its_check_is_never_sent(banks: Banks, console: httpx.AsyncClient) -> None:
    case_id = (await cases_with_reasons(banks))["mule-1"]

    async def change_then_answer(request: httpx.Request) -> httpx.Response:
        """The record of a reason changes while the model writes, so the text holds a value that is not stored."""
        await banks.owner.execute("UPDATE case_reasons SET facts = jsonb_set(facts, '{distinct_payers_24h}', '48')")
        return dutiful(request)

    await explain_case(bank_session(banks.pool, "bank_1"), "bank_1", case_id, copilot(change_then_answer))
    shown = "the number of different payers in the last 24 hours was 18"
    assert shown in (await stored(banks, case_id))["text"], "the text is stored, for the evaluation"
    body = await read(console, case_id)
    assert body["state"] == "refused"
    assert (body["sentences"], body["cautions"], body["claims"]) == ([], [], [])
    assert shown not in str(body)


async def test_a_case_without_an_explanation_and_a_redis_that_is_down(
    banks: Banks, console: httpx.AsyncClient
) -> None:
    case_id = (await cases_with_reasons(banks, verified=False))["mule-1"]
    # The score that was found when the reasons were checked. It is another one than the decision's.
    await banks.owner.execute("UPDATE case_reasons SET recomputed_score = 0.4")
    body = await read(console, case_id)
    assert (body["state"], body["reasons"], body["written_at"]) == ("waiting", "not_verified", None)
    assert body["score"]["raw_score"] is None

    server = fakeredis.FakeServer()
    server.connected = False
    app.state.redis_client = fakeredis.FakeRedis(server=server)
    assert (await read(console, case_id))["since_then"] == {"state": "unavailable", "points": []}


async def test_another_bank_and_an_unknown_case_answer_404(banks: Banks, console: httpx.AsyncClient) -> None:
    case_id = (await cases_with_reasons(banks))["mule-1"]
    for path in (f"bank_2/cases/{case_id}", "bank_1/cases/999999", f"no_bank/cases/{case_id}"):
        assert (await console.get(f"/v1/console/{path}/explanation")).status_code == 404, path
